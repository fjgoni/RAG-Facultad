"""
EmbeddingProvider: abstraccion para generar embeddings.
- LocalEmbeddingProvider: sentence-transformers (GPU/CPU).
  Modelo recomendado: BAAI/bge-m3 (dim=1024, multilingual, state-of-the-art).
  - fp16 para reducir VRAM a la mitad sin perder calidad.
  - normalize_embeddings=True: los vectores salen L2-normalizados, el dot product
    equivale a cosine similarity directamente (sin necesidad de normalizar en db.py).
  - Prefijo de query: bge-m3 espera "Represent this sentence for searching relevant
    passages: " SOLO en la query, no en los documentos.
- RemoteEmbeddingProvider: cualquier API compatible (configurable con url + api_key).
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


# Prefijo que bge-m3 (y familia e5) esperan en la query para retrieval.
# Los documentos/chunks NO llevan prefijo.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingProvider(ABC):
    """Interfaz base para proveedores de embeddings."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[np.ndarray]:
        """Genera un embedding (numpy float32) por cada texto."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """
        Genera el embedding de una query de busqueda.
        Puede aplicar prefijos especiales segun el modelo.
        """
        ...

    @abstractmethod
    def dimension(self) -> int:
        """Dimension del vector de embedding."""
        ...


class LocalEmbeddingProvider(EmbeddingProvider):
    """
    Usa sentence-transformers localmente con soporte para bge-m3.

    Modelo recomendado: BAAI/bge-m3
    - dim=1024, multilingual (100+ idiomas incluido espanol)
    - fp16=True: reduce VRAM de ~2GB a ~1GB sin perdida de calidad
    - normalize_embeddings=True: vectores L2-normalizados, dot product == cosine
    - batch_size=32 recomendado para bge-m3 en RTX 3090

    Para modelos legacy (all-MiniLM-L6-v2 etc): usar query_prefix=None.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 32,
        fp16: bool = True,
        normalize_embeddings: bool = True,
        query_prefix: str | None = BGE_QUERY_PREFIX,
    ):
        from sentence_transformers import SentenceTransformer
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model_kwargs = {}
        if fp16 and device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

        self.model = SentenceTransformer(
            model_name,
            device=device,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.query_prefix = query_prefix
        self._device = device
        self._dim: int = self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------
    def embed(self, texts: List[str]) -> List[np.ndarray]:
        """
        Embeds documentos/chunks (SIN prefijo de query).
        Usar para ingestión de PDFs.
        """
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        return [vec.astype(np.float32) for vec in embeddings]

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embeds una query de busqueda (CON prefijo si el modelo lo requiere).
        Usar en QAService.retrieve() para el vector de busqueda.
        """
        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        result = self.model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        return result[0].astype(np.float32)

    def dimension(self) -> int:
        return self._dim


class RemoteEmbeddingProvider(EmbeddingProvider):
    """
    Llama a una API remota para generar embeddings.
    Espera un endpoint POST que acepte {"input": [...]} y devuelva
    {"data": [{"embedding": [float, ...]}, ...]}.
    Compatible con el formato de OpenAI /v1/embeddings.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str | None = None,
        model_name: str = "text-embedding-3-small",
        batch_size: int = 32,
        timeout: int = 60,
    ):
        import requests as _req  # noqa: F401 – validar que exista

        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.batch_size = batch_size
        self.timeout = timeout
        self._dim: int | None = None

    # ------------------------------------------------------------------
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _post(self, texts: List[str]) -> List[List[float]]:
        import requests

        payload = {"input": texts, "model": self.model_name}
        resp = requests.post(
            self.api_url,
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]

    # ------------------------------------------------------------------
    def embed(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []
        all_vecs: List[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            raw = self._post(batch)
            all_vecs.extend([np.array(v, dtype=np.float32) for v in raw])
        if self._dim is None and all_vecs:
            self._dim = len(all_vecs[0])
        return all_vecs

    def embed_query(self, query: str) -> np.ndarray:
        """Para APIs remotas no hay prefijo especial."""
        return self.embed([query])[0]

    def dimension(self) -> int:
        if self._dim is None:
            vecs = self.embed(["hello"])
            self._dim = len(vecs[0])
        return self._dim
