import re
import json
import math
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter
from src.chunking import DocumentChunk


C_CUDA_EXTS = {".cu", ".cuh", ".cpp", ".h", ".hpp", ".inl"}
ALLOWED_EXTS = {".py", ".md", ".txt"} | C_CUDA_EXTS


class CodeTokenizer:
    """
    A specialized tokenizer for source code and technical documentation.
    It extracts raw words, but also breaks down CamelCase and snake_case
    identifiers while keeping the original combined token for exact matches.
    """
    def __init__(self) -> None:
        self.basic_split_pattern = re.compile(r'[\W]+')
        self.camel_case_pattern = re.compile(
            r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')

    def tokenize(self, text: str) -> List[str]:
        """
        Split text into lowercase tokens, expanding snake_case and CamelCase.
        """
        tokens: List[str] = []

        raw_words = self.basic_split_pattern.split(text)

        for word in raw_words:
            if not word:
                continue

            tokens.append(word.lower())

            if '_' in word:
                sub_words = word.split('_')
                for sw in sub_words:
                    if sw:
                        tokens.append(sw.lower())

            elif not word.isupper() and not word.islower():
                camel_parts = self.camel_case_pattern.split(word)
                if len(camel_parts) > 1:
                    for part in camel_parts:
                        if part:
                            tokens.append(part.lower())

        return tokens


class BM25Indexer:
    """
    Lexical BM25 indexer storing per-chunk term frequencies, document
    frequencies, and length statistics for fast scoring and JSON persistence.
    """

    def __init__(self, tokenizer: CodeTokenizer) -> None:
        self.tokenizer = tokenizer

        self.chunks: List[DocumentChunk] = []
        self.total_chunks: int = 0
        self.avgdl: float = 0.0

        self.doc_freqs: Dict[str, int] = Counter()

        self.chunk_term_freqs: List[Dict[str, int]] = []
        self.chunk_lengths: List[int] = []

    def _compute_common_root(
            self, chunks: List[DocumentChunk]
    ) -> Optional[Path]:
        """
        Find the deepest common parent directory across all chunks.
        """
        if not chunks:
            return None
        try:
            parents = [str(Path(c.file_path).parent) for c in chunks]
            return Path(os.path.commonpath(parents))
        except ValueError:
            return None

    def _tokenize_file_path(self, file_path: str,
                            common_root: Optional[Path]) -> List[str]:
        """
        Extract semantic tokens from a chunk's relative file path.
        """
        path = Path(file_path)
        if common_root is not None:
            try:
                path = path.relative_to(common_root)
            except ValueError:
                pass
        clean_path = str(path.with_suffix(''))
        return self.tokenizer.tokenize(clean_path)

    def build_index(self, chunks: List[DocumentChunk],
                    path_weight: int = 3) -> None:
        """
        Processes all chunks to precalculate Term Frequencies, Document
        Frequencies and the average chunk length required for BM25 scoring.
        Skips chunks whose content produces zero tokens after tokenization.
        """
        self.chunks = []
        self.doc_freqs = Counter()
        self.chunk_term_freqs = []
        self.chunk_lengths = []

        common_root = (
            self._compute_common_root(chunks) if path_weight > 0 else None
        )
        total_length = 0

        for chunk in chunks:
            content_tokens = self.tokenizer.tokenize(chunk.content)
            if not content_tokens:
                continue

            if path_weight > 0:
                path_tokens = self._tokenize_file_path(
                    chunk.file_path, common_root
                )
                tokens = content_tokens + (path_tokens * path_weight)
            else:
                tokens = content_tokens

            length = len(tokens)
            self.chunks.append(chunk)
            self.chunk_lengths.append(length)
            total_length += length

            term_freqs = Counter(tokens)
            self.chunk_term_freqs.append(dict(term_freqs))

            for unique_token in term_freqs.keys():
                self.doc_freqs[unique_token] += 1

        self.total_chunks = len(self.chunks)
        self.avgdl = (
            total_length / self.total_chunks
            if self.total_chunks > 0
            else 0.0
        )

    def update_index(
        self,
        kept_indices: List[int],
        new_chunks: List[DocumentChunk],
        common_root: Optional[Path] = None,
        path_weight: int = 3,
    ) -> List[DocumentChunk]:
        """
        Incrementally update the BM25 index by keeping chunks at kept_indices,
        tokenizing only new_chunks, and recomputing global doc_freqs and avgdl.
        Returns the list of newly accepted (non-empty) chunks.
        """
        if any(idx < 0 or idx >= len(self.chunks) for idx in kept_indices):
            raise IndexError("kept_indices contains an out-of-range index.")

        kept_chunks = [self.chunks[i] for i in kept_indices]
        kept_term_freqs = [self.chunk_term_freqs[i] for i in kept_indices]
        kept_lengths = [self.chunk_lengths[i] for i in kept_indices]

        effective_root = common_root
        if effective_root is None and path_weight > 0:
            effective_root = self._compute_common_root(
                kept_chunks + new_chunks
            )

        accepted_new_chunks: List[DocumentChunk] = []
        new_term_freqs: List[Dict[str, int]] = []
        new_lengths: List[int] = []

        for chunk in new_chunks:
            content_tokens = self.tokenizer.tokenize(chunk.content)
            if not content_tokens:
                continue

            if path_weight > 0:
                path_tokens = self._tokenize_file_path(
                    chunk.file_path, effective_root
                )
                tokens = content_tokens + (path_tokens * path_weight)
            else:
                tokens = content_tokens

            accepted_new_chunks.append(chunk)
            new_lengths.append(len(tokens))
            new_term_freqs.append(dict(Counter(tokens)))

        self.chunks = kept_chunks + accepted_new_chunks
        self.chunk_term_freqs = kept_term_freqs + new_term_freqs
        self.chunk_lengths = kept_lengths + new_lengths

        new_doc_freqs: Dict[str, int] = Counter()
        for term_freqs in self.chunk_term_freqs:
            for unique_token in term_freqs.keys():
                new_doc_freqs[unique_token] += 1

        self.doc_freqs = new_doc_freqs
        self.total_chunks = len(self.chunks)
        total_length = sum(self.chunk_lengths)
        self.avgdl = (
            total_length / self.total_chunks
            if self.total_chunks > 0
            else 0.0
        )

        return accepted_new_chunks

    def _score_single_chunk(
        self, chunk_idx: int, query_idfs: Dict[str, float],
        k1: float, b: float,
    ) -> float:
        """Apply the BM25 formula to a specific chunk."""
        score = 0.0
        chunk_len = self.chunk_lengths[chunk_idx]
        term_freqs = self.chunk_term_freqs[chunk_idx]

        for token, idf in query_idfs.items():
            tf = term_freqs.get(token, 0)
            if tf > 0:
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (chunk_len / self.avgdl))
                score += idf * (numerator / denominator)

        return score

    def get_scores(
        self, query: str, k1: float = 1.5, b: float = 0.75
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Calculates the score for each chunk given a specific query.
        Returns an unsorted list. Sorting is the responsibility of Retriever.
        """
        if self.total_chunks == 0 or self.avgdl == 0.0:
            return []

        query_idfs = self._compute_query_idfs(query)
        if not query_idfs:
            return []

        chunk_scores: List[Tuple[DocumentChunk, float]] = []

        for i in range(self.total_chunks):
            score = self._score_single_chunk(i, query_idfs, k1, b)
            if score > 0:
                chunk_scores.append((self.chunks[i], score))

        return chunk_scores

    def _compute_query_idfs(self, query: str) -> Dict[str, float]:
        """Tokenize the query and precalculate the IDF for each useful term."""
        query_tokens = self.tokenizer.tokenize(query)
        query_idfs: Dict[str, float] = {}

        for token in query_tokens:
            if token not in query_idfs:
                n_q = self.doc_freqs.get(token, 0)
                if n_q > 0:
                    idf = math.log(((self.total_chunks - n_q + 0.5
                                     ) / (n_q + 0.5)) + 1.0)
                    query_idfs[token] = idf

        return query_idfs

    def save(self, file_path: str) -> None:
        """Serializes the entire index in JSON format."""
        serialized_chunks = [chunk.model_dump() for chunk in self.chunks]

        data = {
            "chunks": serialized_chunks,
            "total_chunks": self.total_chunks,
            "avgdl": self.avgdl,
            "doc_freqs": dict(self.doc_freqs),
            "chunk_term_freqs": self.chunk_term_freqs,
            "chunk_lengths": self.chunk_lengths
        }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def load(self, file_path: str) -> None:
        """Reloads the index into memory from a JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.chunks = [DocumentChunk(**c) for c in data["chunks"]]
        self.total_chunks = data["total_chunks"]
        self.avgdl = data["avgdl"]

        self.doc_freqs = Counter(data["doc_freqs"])

        self.chunk_term_freqs = data["chunk_term_freqs"]
        self.chunk_lengths = data["chunk_lengths"]
