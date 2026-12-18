import heapq
from typing import List
from src.indexing import BM25Indexer
from src.chunking import DocumentChunk


class Retriever:
    """
    Orchestrates the retrieval process.
    Interacts with the underlying indexers to fetch raw scores,
    ranks the results, and returns the strictly most relevant top_k chunks.
    """

    def __init__(self, lexical_indexer: BM25Indexer) -> None:
        """Initialize the retriever with a lexical indexer."""
        self.lexical_indexer = lexical_indexer

    def search(self, query: str, top_k: int = 5) -> List[DocumentChunk]:
        """
        Executes a search against the configured indexers,
        ranks by relevance, and returns at most top_k chunks.
        """
        if top_k <= 0 or not isinstance(query, str) or not query.strip():
            return []

        raw_scores = self.lexical_indexer.get_scores(query)
        top_results = heapq.nlargest(top_k, raw_scores, key=lambda x: x[1])

        return [chunk for chunk, _ in top_results]
