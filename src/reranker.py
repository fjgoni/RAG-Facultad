"""
CrossEncoderReranker: reranking de 2da etapa para mejorar precision del RAG.

Flujo:
  1. Retrieval rapido: cosine similarity -> top-N candidatos (ej. N=20)
  2. Reranking: cross-encoder evalua cada par (query, chunk) -> reordena
  3. Devolver top-k finales (ej. k=5) con mayor precision

Modelo recomendado: BAAI/bge-reranker-v2-m3
- Multilingual (100+ idiomas, incluido espanol)
- ~1.1GB VRAM en fp16
- Mucho mejor que cosine similarity para entender relevancia contextual
"""

from typing import List

import numpy as np


class CrossEncoderReranker:
    """
    Reranker basado en cross-encoder.
    Toma una query y una lista de textos, devuelve los indices ordenados
    de mayor a menor relevancia.

    Uso:
        reranker = CrossEncoderReranker()
        ranked = reranker.rerank(query, texts, top_k=5)
        # ranked es una lista de indices en orden de relevancia
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        fp16: bool = True,
        batch_size: int = 32,
    ):
        from sentence_transformers import CrossEncoder
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model_kwargs = {}
        if fp16 and device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

        self.model = CrossEncoder(
            model_name,
            device=device,
            automodel_args=model_kwargs if model_kwargs else {},
        )
        self.batch_size = batch_size
        self._device = device

    def rerank(
        self,
        query: str,
        texts: List[str],
        top_k: int | None = None,
    ) -> List[int]:
        """
        Reordena textos por relevancia a la query.

        Args:
            query: pregunta del usuario
            texts: lista de textos candidatos (chunks)
            top_k: si se especifica, devuelve solo los top_k indices

        Returns:
            Lista de indices de `texts` ordenados de mayor a menor score.
        """
        if not texts:
            return []

        pairs = [[query, t] for t in texts]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scores = np.array(scores)

        sorted_indices = np.argsort(scores)[::-1].tolist()

        if top_k is not None:
            sorted_indices = sorted_indices[:top_k]

        return sorted_indices

    def rerank_with_scores(
        self,
        query: str,
        texts: List[str],
        top_k: int | None = None,
    ) -> List[tuple[int, float]]:
        """
        Igual que rerank() pero devuelve (indice, score) para cada resultado.
        Util para mostrar el score de reranking en la UI.
        """
        if not texts:
            return []

        pairs = [[query, t] for t in texts]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scores = np.array(scores)

        sorted_indices = np.argsort(scores)[::-1]
        if top_k is not None:
            sorted_indices = sorted_indices[:top_k]

        return [(int(i), float(scores[i])) for i in sorted_indices]
