import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn.functional as F
from tqdm import tqdm  # type: ignore[import-untyped]
from transformers import (AutoModel, AutoTokenizer,
                          PreTrainedModel, PreTrainedTokenizerBase)

from src.chunking import DocumentChunk


class SemanticIndexer:
    """
    Dense semantic indexer using a local Hugging Face bi-encoder on CPU
    and L2-normalized NumPy cosine similarity search.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 256,
        batch_size: int = 64,
        max_threads: int = 8,
    ) -> None:
        """Initialize the semantic indexer configuration."""
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.max_threads = max_threads

        self._tokenizer: Optional[PreTrainedTokenizerBase] = None
        self._model: Optional[PreTrainedModel] = None

        self.chunks: List[DocumentChunk] = []
        self.embeddings: Optional[NDArray[np.float32]] = None

    def _load_model(self) -> Tuple[PreTrainedTokenizerBase, PreTrainedModel]:
        """Lazily load tokenizer and encoder weights onto CPU."""
        if self._tokenizer is None or self._model is None:
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(min(self.max_threads, cpu_count))

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name)
            model.to("cpu")
            model.eval()

            self._tokenizer = tokenizer
            self._model = model

        return self._tokenizer, self._model

    def _compute_common_root(
        self,
        chunks: List[DocumentChunk],
    ) -> Optional[Path]:
        """Find the deepest common parent directory across all chunks."""
        if not chunks:
            return None
        try:
            parents = [str(Path(c.file_path).parent) for c in chunks]
            return Path(os.path.commonpath(parents))
        except ValueError:
            return None

    def _format_chunk_text(
        self,
        chunk: DocumentChunk,
        common_root: Optional[Path],
    ) -> str:
        """Prepend relative file path context without mutating chunk data."""
        path = Path(chunk.file_path)
        if common_root is not None:
            try:
                path = path.relative_to(common_root)
            except ValueError:
                pass
        return f"{path.as_posix()}\n{chunk.content}"

    def _encode_batch(
        self,
        batch_texts: List[str],
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel,
    ) -> NDArray[np.float32]:
        """Encode a single batch with masked mean pooling and L2 norm."""
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        outputs = model(**encoded)
        token_embeddings = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()

        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts
        normalized = F.normalize(pooled, p=2, dim=1)

        return np.asarray(normalized.cpu().numpy(), dtype=np.float32)

    def encode_texts(
        self,
        texts: List[str],
        show_progress: bool = False,
    ) -> NDArray[np.float32]:
        """
        Encode texts into L2-normalized float32 embeddings while sorting
        batches by length to minimize padding overhead on CPU.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        tokenizer, model = self._load_model()
        hidden_size = int(model.config.hidden_size)
        embeddings: NDArray[np.float32] = np.empty(
            (len(texts), hidden_size),
            dtype=np.float32,
        )

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        batch_starts = list(range(0, len(order), self.batch_size))
        iterator: Any = (
            tqdm(batch_starts, desc="Encoding embeddings")
            if show_progress
            else batch_starts
        )

        with torch.no_grad():
            for start in iterator:
                batch_idx = order[start:start + self.batch_size]
                batch_texts = [texts[i] for i in batch_idx]
                embeddings[batch_idx] = self._encode_batch(
                    batch_texts,
                    tokenizer,
                    model,
                )

        return embeddings

    def build_index(
        self,
        chunks: List[DocumentChunk],
        show_progress: bool = True,
    ) -> None:
        """Compute and store L2-normalized embeddings for all chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.embeddings = None
            return

        common_root = self._compute_common_root(self.chunks)
        formatted_texts = [
            self._format_chunk_text(chunk, common_root)
            for chunk in self.chunks
        ]
        self.embeddings = self.encode_texts(
            formatted_texts,
            show_progress=show_progress,
        )

    def update_index(
        self,
        kept_indices: List[int],
        new_chunks: List[DocumentChunk],
        common_root: Optional[Path] = None,
        show_progress: bool = True,
    ) -> None:
        """
        Incrementally update stored embeddings by keeping rows at kept_indices
        and encoding only new_chunks.
        """
        if any(idx < 0 or idx >= len(self.chunks) for idx in kept_indices):
            raise IndexError("kept_indices contains an out-of-range index.")

        kept_chunks = [self.chunks[i] for i in kept_indices]
        kept_embeddings: Optional[NDArray[np.float32]] = None

        if kept_indices:
            if self.embeddings is None:
                raise ValueError(
                    "Cannot retain embeddings from an empty semantic index."
                )
            kept_embeddings = np.asarray(
                self.embeddings[kept_indices],
                dtype=np.float32,
            )

        new_embeddings: Optional[NDArray[np.float32]] = None
        if new_chunks:
            effective_root = (
                common_root
                if common_root is not None
                else self._compute_common_root(kept_chunks + new_chunks)
            )
            formatted_texts = [
                self._format_chunk_text(chunk, effective_root)
                for chunk in new_chunks
            ]
            new_embeddings = self.encode_texts(
                formatted_texts,
                show_progress=show_progress,
            )

        self.chunks = kept_chunks + list(new_chunks)
        if kept_embeddings is not None and new_embeddings is not None:
            self.embeddings = np.asarray(
                np.vstack([kept_embeddings, new_embeddings]),
                dtype=np.float32,
            )
        elif kept_embeddings is not None:
            self.embeddings = kept_embeddings
        elif new_embeddings is not None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = None

    def get_scores(
        self,
        query: str,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Compute cosine similarity between the query and all chunks."""
        if (
            self.embeddings is None
            or self.embeddings.size == 0
            or not self.chunks
            or not query.strip()
        ):
            return []

        query_matrix = self.encode_texts([query], show_progress=False)
        if query_matrix.size == 0:
            return []

        query_vec = query_matrix[0]
        similarities = self.embeddings @ query_vec

        scored: List[Tuple[DocumentChunk, float]] = []
        for idx, raw_score in enumerate(similarities.tolist()):
            score = float(raw_score)
            if score > 0.0:
                scored.append((self.chunks[idx], score))

        return scored

    def save(self, file_path: str) -> None:
        """Persist the embedding matrix in binary NumPy .npy format."""
        if self.embeddings is None:
            empty = np.empty((0, 0), dtype=np.float32)
            np.save(file_path, empty)
            return
        np.save(file_path, self.embeddings)

    def load(
        self,
        file_path: str,
        chunks: List[DocumentChunk],
        mmap: bool = False,
    ) -> None:
        """Load the embedding matrix and verify 1-to-1 chunk alignment."""
        if mmap:
            loaded = np.load(file_path, mmap_mode="r")
        else:
            loaded = np.load(file_path)
        if not isinstance(loaded, np.ndarray):
            raise ValueError(f"Invalid embedding payload in {file_path}.")

        if loaded.size == 0:
            if chunks:
                raise ValueError(
                    f"Chunk count ({len(chunks)}) does not match empty "
                    "embedding matrix."
                )
            self.chunks = []
            self.embeddings = None
            return

        if loaded.ndim != 2 or loaded.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding rows "
                f"({loaded.shape[0]})."
            )

        self.chunks = chunks
        self.embeddings = loaded
