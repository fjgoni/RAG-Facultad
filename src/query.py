"""
QAService: recupera contexto relevante y genera respuesta con LLM.

Pipeline con reranking (2 etapas):
  1. embed_query (con prefijo BGE) -> cosine similarity -> top retrieval_k candidatos
  2. CrossEncoderReranker -> reordena -> top_k finales de alta precision
  3. Construir prompt con contexto -> llamar Ollama
"""

from dataclasses import dataclass
from typing import Generator, List, Optional

from src.db import ChunkRow, VectorStoreSQLite
from src.embedder import EmbeddingProvider
from src.ollama_provider import OllamaProvider
from src.reranker import CrossEncoderReranker


SYSTEM_PROMPT = """Sos un asistente de estudio universitario. Tu trabajo es responder preguntas
basandote en el contexto proporcionado (fragmentos del material de la materia).

Reglas estrictas:
- Responde SIEMPRE en espanol.
- Usa el contexto como fuente principal. Si la informacion esta ahi, aunque sea de forma
  implicita o parcial, USALA para responder. No digas que no encontraste informacion si
  el contexto es relevante para la pregunta.
- Si la pregunta es de opcion multiple, lee el contexto con atencion e indica cual opcion
  es correcta segun el material, explicando por que.
- Si el contexto tiene informacion relacionada pero no responde exactamente la pregunta,
  igual comparte lo que dice el material sobre el tema.
- Solo deci "No encontre informacion sobre eso en el material" si el contexto es
  completamente irrelevante o vacio para la pregunta.
- Cita la fuente (nombre del PDF y pagina) cuando sea util.
- Podes usar bullet points, listas o parrafos segun convenga.
- No inventes informacion que no este en el contexto."""


def _build_prompt(question: str, chunks: List[ChunkRow]) -> str:
    """Construye el prompt con contexto recuperado."""
    context_parts = []
    for i, c in enumerate(chunks, 1):
        header = f"[Fragmento {i} | Fuente: {c.source} | Pagina: {c.page} | Unidad: {c.unit}]"
        context_parts.append(f"{header}\n{c.text}")

    context_block = "\n\n---\n\n".join(context_parts)

    prompt = f"""CONTEXTO (fragmentos del material de estudio):

{context_block}

---

PREGUNTA DEL ESTUDIANTE:
{question}

RESPUESTA:"""
    return prompt


@dataclass
class QAResult:
    answer: str
    chunks_used: List[ChunkRow]
    model: str
    prompt: str
    reranked: bool = False


class QAService:
    """
    Servicio de preguntas y respuestas con RAG.

    Flujo con reranker:
      retrieve_k=20 -> cosine similarity -> CrossEncoder rerank -> top_k=5
    Flujo sin reranker:
      retrieve_k=top_k -> cosine similarity -> top_k
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        db: VectorStoreSQLite,
        ollama: OllamaProvider,
        reranker: Optional[CrossEncoderReranker] = None,
        retrieval_k: int = 20,
    ):
        self.embedder = embedding_provider
        self.db = db
        self.ollama = ollama
        self.reranker = reranker
        # retrieval_k: cuantos candidatos recuperar ANTES del reranking.
        # Si no hay reranker, se usa top_k directamente.
        self.retrieval_k = retrieval_k

    def retrieve(
        self,
        subject_slug: str,
        question: str,
        unit: Optional[int] = None,
        top_k: int = 5,
    ) -> List[ChunkRow]:
        """
        Recupera los chunks mas relevantes para la pregunta.

        Si hay reranker:
          - Recupera retrieval_k candidatos por cosine similarity
          - Reranquea con cross-encoder
          - Devuelve top_k finales
        Si no hay reranker:
          - Recupera y devuelve top_k directamente
        """
        # Usar embed_query para aplicar el prefijo correcto del modelo
        q_emb = self.embedder.embed_query(question)

        if self.reranker is not None:
            # etapa 1: recuperar mas candidatos
            candidates = self.db.query(
                subject_slug, q_emb, unit=unit, top_k=self.retrieval_k
            )
            if not candidates:
                return []

            # etapa 2: reranking con cross-encoder
            texts = [c.text for c in candidates]
            ranked_with_scores = self.reranker.rerank_with_scores(
                question, texts, top_k=top_k
            )

            # reconstruir lista con scores del reranker
            results = []
            for idx, score in ranked_with_scores:
                chunk = candidates[idx]
                chunk.score = score  # sobreescribir con score del reranker
                results.append(chunk)
            return results
        else:
            return self.db.query(subject_slug, q_emb, unit=unit, top_k=top_k)

    def answer(
        self,
        subject_slug: str,
        question: str,
        model: str,
        unit: Optional[int] = None,
        top_k: int = 5,
        temperature: float = 0.3,
    ) -> QAResult:
        """Pipeline completo: retrieve (+ rerank) -> prompt -> LLM -> respuesta."""
        chunks = self.retrieve(subject_slug, question, unit=unit, top_k=top_k)

        if not chunks:
            return QAResult(
                answer="No hay contenido vectorizado para esta materia/unidad. Primero subi algun PDF.",
                chunks_used=[],
                model=model,
                prompt="",
                reranked=False,
            )

        prompt = _build_prompt(question, chunks)
        response = self.ollama.generate(
            model=model,
            prompt=prompt,
            system=SYSTEM_PROMPT,
            temperature=temperature,
        )

        return QAResult(
            answer=response,
            chunks_used=chunks,
            model=model,
            prompt=prompt,
            reranked=self.reranker is not None,
        )

    def answer_stream(
        self,
        subject_slug: str,
        question: str,
        model: str,
        unit: Optional[int] = None,
        top_k: int = 5,
        temperature: float = 0.3,
    ) -> tuple[List[ChunkRow], Generator[str, None, None]]:
        """
        Pipeline con streaming: retrieve (+ rerank) -> prompt -> LLM stream.
        Devuelve (chunks_usados, generador_de_tokens).
        """
        chunks = self.retrieve(subject_slug, question, unit=unit, top_k=top_k)

        if not chunks:

            def _empty():
                yield "No hay contenido vectorizado para esta materia/unidad. Primero subi algun PDF."

            return [], _empty()

        prompt = _build_prompt(question, chunks)
        stream = self.ollama.generate_stream(
            model=model,
            prompt=prompt,
            system=SYSTEM_PROMPT,
            temperature=temperature,
        )
        return chunks, stream
