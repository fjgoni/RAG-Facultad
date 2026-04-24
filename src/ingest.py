"""
PDFIngestor: extrae texto de PDFs, chunkea y vectoriza.
- Limpieza de artefactos tipicos de PDFs exportados (paginas, URLs, timestamps).
- Modos de chunking: paragraph, chars, tokens.
- Configurable via ChunkingConfig.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
import numpy as np

from src.db import VectorStoreSQLite
from src.embedder import EmbeddingProvider


@dataclass
class ChunkingConfig:
    """Configuracion de chunking (ver CHUNKING.md)."""

    mode: str = "paragraph"  # paragraph | chars | tokens
    max_chunk_chars: int = 3500
    split_chunk_chars: int = 1200
    overlap_chars: int = 200
    max_chunk_tokens: int = 800
    overlap_tokens: int = 150
    min_chunk_chars: int = 30  # descartar chunks muy cortos


# ----------------------------------------------------------------------
# Limpieza de texto
# ----------------------------------------------------------------------

# Patrones tipicos de artefactos en PDFs exportados desde plataformas web
_PATTERNS_REMOVE = [
    # lineas tipo "7/82", "10/82"
    re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$", re.MULTILINE),
    # URLs repetidas de la plataforma
    re.compile(r"https?://\S+", re.MULTILINE),
    # timestamps tipo "4/12/26, 9:08 AM"
    re.compile(
        r"\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?",
        re.MULTILINE,
    ),
    # headers repetidos del tipo "Unidad X - Material de lectura - Obligatorio | VJ"
    re.compile(
        r"^.*Material de lectura.*$", re.MULTILINE | re.IGNORECASE
    ),
]


def _clean_text(raw: str) -> str:
    """Limpia artefactos comunes del texto extraido de PDF."""
    text = raw
    for pat in _PATTERNS_REMOVE:
        text = pat.sub("", text)
    # normalizar espacios multiples y saltos de linea excesivos
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------


def _split_at_sentence(text: str, max_chars: int) -> int:
    """Busca el ultimo punto/? /! antes de max_chars para cortar en frontera de oracion."""
    segment = text[:max_chars]
    for sep in [". ", "? ", "! ", ".\n", "?\n", "!\n"]:
        idx = segment.rfind(sep)
        if idx > max_chars * 0.3:  # al menos 30% del chunk
            return idx + len(sep)
    return max_chars


def _chunk_paragraph_mode(
    pages_text: List[dict], cfg: ChunkingConfig
) -> List[dict]:
    """
    Modo paragraph: cada parrafo es un chunk.
    Si un parrafo es muy largo se subdivide con overlap.
    pages_text: [{page: int, text: str}]
    """
    chunks: List[dict] = []
    idx = 0
    for pdata in pages_text:
        page = pdata["page"]
        paragraphs = pdata["text"].split("\n\n")
        for para in paragraphs:
            para = para.strip()
            if len(para) < cfg.min_chunk_chars:
                continue
            if len(para) <= cfg.max_chunk_chars:
                chunks.append(
                    {"chunk_index": idx, "text": para, "page": page}
                )
                idx += 1
            else:
                # subdividir parrafo largo
                start = 0
                while start < len(para):
                    end = min(start + cfg.split_chunk_chars, len(para))
                    if end < len(para):
                        end = _split_at_sentence(
                            para[start:], cfg.split_chunk_chars
                        )
                        end += start
                    segment = para[start:end].strip()
                    if len(segment) >= cfg.min_chunk_chars:
                        chunks.append(
                            {"chunk_index": idx, "text": segment, "page": page}
                        )
                        idx += 1
                    start = end - cfg.overlap_chars
                    if start < 0:
                        start = 0
                    if end >= len(para):
                        break
    return chunks


def _chunk_chars_mode(
    pages_text: List[dict], cfg: ChunkingConfig
) -> List[dict]:
    """Modo chars: acumula texto hasta split_chunk_chars con overlap."""
    full_text = "\n\n".join(p["text"] for p in pages_text)
    chunks: List[dict] = []
    idx = 0
    start = 0
    while start < len(full_text):
        end = min(start + cfg.split_chunk_chars, len(full_text))
        if end < len(full_text):
            end = _split_at_sentence(
                full_text[start:], cfg.split_chunk_chars
            )
            end += start
        segment = full_text[start:end].strip()
        if len(segment) >= cfg.min_chunk_chars:
            chunks.append({"chunk_index": idx, "text": segment, "page": 0})
            idx += 1
        start = end - cfg.overlap_chars
        if start < 0:
            start = 0
        if end >= len(full_text):
            break
    return chunks


# ------------------------------------------------------------------
# Ingestor principal
# ------------------------------------------------------------------


class PDFIngestor:
    """Extrae texto de PDFs, chunkea y almacena embeddings."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        db: VectorStoreSQLite,
        chunking_config: ChunkingConfig | None = None,
    ):
        self.embedder = embedding_provider
        self.db = db
        self.cfg = chunking_config or ChunkingConfig()

    def extract_text(self, pdf_path: str) -> List[dict]:
        """Extrae texto limpio por pagina. Retorna [{page, text}]."""
        doc = fitz.open(pdf_path)
        pages: List[dict] = []
        for i, page in enumerate(doc):
            raw = page.get_text()
            clean = _clean_text(raw)
            if clean:
                pages.append({"page": i + 1, "text": clean})
        doc.close()
        return pages

    def chunk(self, pages_text: List[dict]) -> List[dict]:
        """Aplica chunking segun el modo configurado."""
        if self.cfg.mode == "paragraph":
            return _chunk_paragraph_mode(pages_text, self.cfg)
        elif self.cfg.mode == "chars":
            return _chunk_chars_mode(pages_text, self.cfg)
        else:
            # tokens mode: fallback a chars por ahora
            return _chunk_chars_mode(pages_text, self.cfg)

    def ingest_pdf(
        self,
        subject_slug: str,
        unit: int,
        pdf_path: str,
        progress_callback=None,
        source_name: str | None = None,
    ) -> dict:
        """
        Pipeline completo: extraer -> chunkear -> embeder -> guardar en DB.
        Devuelve stats: {n_chunks, source}.
        progress_callback(step: str, current: int, total: int) si se provee.
        source_name: nombre a guardar en la DB (usar el nombre original del archivo,
                     no el path del tempfile).
        """
        source = source_name if source_name else Path(pdf_path).name

        # 1) extraer texto
        if progress_callback:
            progress_callback("Extrayendo texto...", 0, 3)
        pages_text = self.extract_text(pdf_path)

        # 2) chunkear
        if progress_callback:
            progress_callback("Chunkeando texto...", 1, 3)
        chunks = self.chunk(pages_text)

        if not chunks:
            return {"n_chunks": 0, "source": source}

        # 3) generar embeddings
        if progress_callback:
            progress_callback("Generando embeddings...", 2, 3)
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed(texts)

        # preparar para insercion
        for c, emb in zip(chunks, embeddings):
            c["embedding"] = emb
            c["source"] = source

        # 4) insertar en DB
        self.db.ingest_chunks(subject_slug, unit, chunks)

        if progress_callback:
            progress_callback("Listo!", 3, 3)

        return {"n_chunks": len(chunks), "source": source}
