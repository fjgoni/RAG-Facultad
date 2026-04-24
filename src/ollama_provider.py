"""
OllamaProvider: detecta modelos locales y ejecuta prompts via Ollama.
Usa el CLI `ollama` y el endpoint HTTP local (localhost:11434).
"""

import json
import subprocess
from typing import Generator, List, Optional

import requests


class OllamaProvider:
    """Interaccion con Ollama (modelos LLM locales)."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    # ------------------------------------------------------------------
    # Deteccion de modelos
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """Verifica si Ollama esta corriendo."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[dict]:
        """
        Devuelve lista de modelos instalados.
        Cada item: {name, size, modified_at, ...}
        """
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", [])
            return [
                {
                    "name": m.get("name", ""),
                    "size": m.get("size", 0),
                    "modified_at": m.get("modified_at", ""),
                }
                for m in models
            ]
        except Exception:
            # fallback: intentar con CLI
            return self._list_models_cli()

    def _list_models_cli(self) -> List[dict]:
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode != 0:
                return []
            lines = result.stdout.strip().split("\n")
            if len(lines) < 2:
                return []
            models = []
            for line in lines[1:]:  # skip header
                parts = line.split()
                if parts:
                    models.append({"name": parts[0], "size": "", "modified_at": ""})
            return models
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Generar respuesta
    # ------------------------------------------------------------------
    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        timeout: int = 120,
    ) -> str:
        """
        Genera una respuesta completa (no streaming).
        Usa la API HTTP de Ollama (/api/generate).
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")

    def generate_stream(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        timeout: int = 120,
    ) -> Generator[str, None, None]:
        """
        Genera respuesta con streaming (yield de tokens parciales).
        Usa la API HTTP de Ollama (/api/generate) con stream=True.
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        with requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
