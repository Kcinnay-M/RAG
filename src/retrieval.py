import heapq
from typing import Dict, List, Optional, Tuple

from src.chunking import DocumentChunk
from src.indexing import BM25Indexer
from src.semantic import SemanticIndexer

VALID_MODES = ("lexical", "semantic", "hybrid")
ChunkKey = Tuple[str, int, int]


class Retriever:
    """
    Selects the top-k most relevant chunks using lexical (BM25),
    semantic (embedding cosine similarity), or linear hybrid scoring.
    """

    def __init__(
        self,
        lexical_indexer: Optional[BM25Indexer] = None,
        semantic_indexer: Optional[SemanticIndexer] = None,
    ) -> None:
        """Initialize the retriever with lexical and/or semantic indexers."""
        self.lexical_indexer = lexical_indexer
        self.semantic_indexer = semantic_indexer

    def _select_top_k(
        self,
        scored: List[Tuple[DocumentChunk, float]],
        top_k: int,
    ) -> List[DocumentChunk]:
        """Return the top_k chunks sorted by descending score."""
        if top_k <= 0 or not scored:
            return []
        top_items = heapq.nlargest(top_k, scored, key=lambda item: item[1])
        return [chunk for chunk, _ in top_items]

    def _hybrid_scores(
        self,
        query: str,
        alpha: float,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Combine max-normalized lexical and semantic scores linearly."""
        if self.lexical_indexer is None:
            raise ValueError("Lexical indexer is not loaded.")
        if self.semantic_indexer is None:
            raise ValueError("Semantic indexer is not loaded.")

        lex_scores = self.lexical_indexer.get_scores(query)
        sem_scores = self.semantic_indexer.get_scores(query)

        chunks_by_key: Dict[ChunkKey, DocumentChunk] = {}
        combined: Dict[ChunkKey, float] = {}

        if lex_scores and alpha > 0.0:
            max_lex = max(score for _, score in lex_scores)
            if max_lex > 0.0:
                scale_lex = alpha / max_lex
                for chunk, score in lex_scores:
                    key: ChunkKey = (
                        chunk.file_path,
                        chunk.first_character_index,
                        chunk.last_character_index,
                    )
                    chunks_by_key[key] = chunk
                    combined[key] = score * scale_lex

        sem_weight = 1.0 - alpha
        if sem_scores and sem_weight > 0.0:
            max_sem = max(score for _, score in sem_scores)
            if max_sem > 0.0:
                scale_sem = sem_weight / max_sem
                for chunk, score in sem_scores:
                    key = (
                        chunk.file_path,
                        chunk.first_character_index,
                        chunk.last_character_index,
                    )
                    if key not in chunks_by_key:
                        chunks_by_key[key] = chunk
                    combined[key] = (
                        combined.get(key, 0.0) + score * scale_sem
                    )

        return [(chunks_by_key[key], score) for key, score in combined.items()]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "lexical",
        alpha: float = 0.7,
    ) -> List[DocumentChunk]:
        """
        Search the configured index in 'lexical', 'semantic', or 'hybrid'
        mode and return at most top_k chunks.
        """
        if mode not in VALID_MODES:
            raise ValueError(
                f"Unsupported mode '{mode}'. "
                f"Expected one of: {', '.join(VALID_MODES)}."
            )

        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not (0.0 <= float(alpha) <= 1.0)
        ):
            raise ValueError("alpha must be a float between 0.0 and 1.0.")

        if top_k <= 0 or not isinstance(query, str) or not query.strip():
            return []

        if mode == "lexical":
            if self.lexical_indexer is None:
                raise ValueError("Lexical indexer is not loaded.")
            return self._select_top_k(
                self.lexical_indexer.get_scores(query),
                top_k,
            )

        if mode == "semantic":
            if self.semantic_indexer is None:
                raise ValueError("Semantic indexer is not loaded.")
            return self._select_top_k(
                self.semantic_indexer.get_scores(query),
                top_k,
            )

        return self._select_top_k(
            self._hybrid_scores(query, float(alpha)),
            top_k,
        )
