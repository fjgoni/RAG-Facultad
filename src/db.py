"""
VectorStoreSQLite: almacena chunks + embeddings en SQLite.
- Una tabla global `materias` con metadata de cada materia.
- Una tabla `subject_<slug>` por materia con chunks y embeddings (JSON).
- Busqueda por similitud coseno calculada en Python (numpy).
"""

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

import numpy as np


def _slugify(name: str) -> str:
    """Convierte un nombre a un slug seguro para nombre de tabla SQL."""
    slug = name.lower().strip()
    slug = re.sub(r"[áàäâ]", "a", slug)
    slug = re.sub(r"[éèëê]", "e", slug)
    slug = re.sub(r"[íìïî]", "i", slug)
    slug = re.sub(r"[óòöô]", "o", slug)
    slug = re.sub(r"[úùüû]", "u", slug)
    slug = re.sub(r"[ñ]", "n", slug)
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug


@dataclass
class ChunkRow:
    id: int = 0
    unit: int = 0
    chunk_index: int = 0
    text: str = ""
    embedding: np.ndarray = field(default_factory=lambda: np.array([]))
    source: str = ""
    page: int = 0
    extra: dict = field(default_factory=dict)
    created_at: str = ""
    score: float = 0.0  # usado en resultados de query


class VectorStoreSQLite:
    """Maneja la base de datos SQLite con una tabla por materia."""

    def __init__(self, db_path: str = "study_vectors.db"):
        self.db_path = Path(db_path)
        self._init_db()

    # ------------------------------------------------------------------
    # Inicializacion
    # ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS materias (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    slug        TEXT UNIQUE NOT NULL,
                    nombre      TEXT NOT NULL,
                    descripcion TEXT DEFAULT '',
                    creado      TEXT NOT NULL
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Materias
    # ------------------------------------------------------------------
    def create_subject(self, nombre: str, descripcion: str = "") -> str:
        """Crea una materia y su tabla de chunks. Devuelve el slug."""
        slug = _slugify(nombre)
        now = datetime.now().isoformat()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO materias (slug, nombre, descripcion, creado) VALUES (?, ?, ?, ?)",
                (slug, nombre, descripcion, now),
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS subject_{slug} (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    unit        INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text        TEXT NOT NULL,
                    embedding   TEXT NOT NULL,
                    source      TEXT DEFAULT '',
                    page        INTEGER DEFAULT 0,
                    extra       TEXT DEFAULT '{{}}',
                    created_at  TEXT NOT NULL
                )
                """
            )
            conn.commit()
        return slug

    def list_subjects(self) -> List[dict]:
        """Devuelve lista de materias [{slug, nombre, descripcion}]."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT slug, nombre, descripcion FROM materias ORDER BY nombre"
            ).fetchall()
        return [
            {"slug": r[0], "nombre": r[1], "descripcion": r[2]} for r in rows
        ]

    def delete_subject(self, slug: str):
        """Elimina una materia y su tabla de chunks."""
        with self._conn() as conn:
            conn.execute("DELETE FROM materias WHERE slug = ?", (slug,))
            conn.execute(f"DROP TABLE IF EXISTS subject_{slug}")
            conn.commit()

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------
    def ingest_chunks(
        self,
        slug: str,
        unit: int,
        chunks: List[dict],
    ):
        """
        Inserta chunks en la tabla de la materia.
        Cada chunk: {chunk_index, text, embedding (np.ndarray), source, page}
        """
        now = datetime.now().isoformat()
        table = f"subject_{slug}"
        with self._conn() as conn:
            for c in chunks:
                emb_json = json.dumps(c["embedding"].tolist())
                extra_json = json.dumps(c.get("extra", {}))
                conn.execute(
                    f"""
                    INSERT INTO {table}
                        (unit, chunk_index, text, embedding, source, page, extra, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        unit,
                        c["chunk_index"],
                        c["text"],
                        emb_json,
                        c.get("source", ""),
                        c.get("page", 0),
                        extra_json,
                        now,
                    ),
                )
            conn.commit()

    def list_units(self, slug: str) -> List[int]:
        """Devuelve las unidades indexadas para una materia."""
        table = f"subject_{slug}"
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT unit FROM {table} ORDER BY unit"
            ).fetchall()
        return [r[0] for r in rows]

    def count_chunks(self, slug: str, unit: Optional[int] = None) -> int:
        table = f"subject_{slug}"
        with self._conn() as conn:
            if unit is not None:
                row = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE unit = ?", (unit,)
                ).fetchone()
            else:
                row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return row[0] if row else 0

    def get_sources(self, slug: str, unit: Optional[int] = None) -> List[str]:
        """Devuelve los nombres de source (PDFs) indexados."""
        table = f"subject_{slug}"
        with self._conn() as conn:
            if unit is not None:
                rows = conn.execute(
                    f"SELECT DISTINCT source FROM {table} WHERE unit = ?",
                    (unit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT DISTINCT source FROM {table}"
                ).fetchall()
        return [r[0] for r in rows]

    # ------------------------------------------------------------------
    # Query por similitud
    # ------------------------------------------------------------------
    def query(
        self,
        slug: str,
        query_embedding: np.ndarray,
        unit: Optional[int] = None,
        top_k: int = 5,
    ) -> List[ChunkRow]:
        """
        Recupera los top_k chunks mas similares al query_embedding.
        Si unit != None, filtra por esa unidad.
        """
        table = f"subject_{slug}"
        with self._conn() as conn:
            if unit is not None:
                rows = conn.execute(
                    f"SELECT id, unit, chunk_index, text, embedding, source, page, extra, created_at FROM {table} WHERE unit = ?",
                    (unit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT id, unit, chunk_index, text, embedding, source, page, extra, created_at FROM {table}"
                ).fetchall()

        if not rows:
            return []

        # cargar embeddings y calcular similitud
        ids, units, idxs, texts, embs_json, sources, pages, extras, dates = zip(*rows)
        emb_matrix = np.array(
            [json.loads(e) for e in embs_json], dtype=np.float32
        )

        # cosine similarity vectorizado
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-10
        emb_normed = emb_matrix / norms
        scores = emb_normed @ query_norm

        # top-k
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: List[ChunkRow] = []
        for idx in top_indices:
            results.append(
                ChunkRow(
                    id=ids[idx],
                    unit=units[idx],
                    chunk_index=idxs[idx],
                    text=texts[idx],
                    embedding=emb_matrix[idx],
                    source=sources[idx],
                    page=pages[idx],
                    extra=json.loads(extras[idx]) if extras[idx] else {},
                    created_at=dates[idx],
                    score=float(scores[idx]),
                )
            )
        return results
