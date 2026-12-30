from pathlib import Path
from typing import List

from tqdm import tqdm  # type: ignore[import-untyped]

from src.chunking import PythonChunker, MarkdownChunker, DocumentChunk
from src.indexing import CodeTokenizer, BM25Indexer, C_CUDA_EXTS
from src.semantic import SemanticIndexer
from src.retrieval import Retriever, VALID_MODES


def chunk_files(
    file_paths: List[Path],
    max_chunk_size: int,
    desc: str = "Chunking files",
) -> List[DocumentChunk]:
    """Chunk a list of files using format-specific chunkers."""
    python_chunker = PythonChunker(max_chunk_size=max_chunk_size)
    markdown_chunker = MarkdownChunker(max_chunk_size=max_chunk_size)
    c_cuda_chunker = MarkdownChunker(
        max_chunk_size=max_chunk_size,
        separators=['\n\n', '\n'],
    )

    all_chunks: List[DocumentChunk] = []
    for file_path in tqdm(file_paths, desc=desc):
        try:
            str_path = str(file_path)
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            suffix = file_path.suffix.lower()
            if suffix == '.py':
                chunks = python_chunker.chunk(content, str_path)
            elif suffix in C_CUDA_EXTS:
                chunks = c_cuda_chunker.chunk(content, str_path)
            else:
                chunks = markdown_chunker.chunk(content, str_path)

            all_chunks.extend(chunks)
        except Exception as e:
            print(f"[ERROR] Failed to process {file_path}: {e}")

    return all_chunks


def embeddings_path(index_path: str) -> Path:
    """Return the embeddings.npy path next to index.json."""
    return Path(index_path).with_name("embeddings.npy")


def build_retriever(
    index_path: str,
    mode: str,
) -> Retriever:
    """Load the lexical index and, when requested, semantic vectors."""
    if mode not in VALID_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Expected one of: {', '.join(VALID_MODES)}."
        )

    tokenizer = CodeTokenizer()
    bm25_indexer = BM25Indexer(tokenizer=tokenizer)
    bm25_indexer.load(index_path)

    if mode == "lexical":
        return Retriever(lexical_indexer=bm25_indexer)

    emb_path = embeddings_path(index_path)
    if not emb_path.exists():
        raise FileNotFoundError(
            f"Semantic index not found at {emb_path}. "
            "Run `index --semantic` first."
        )

    semantic_indexer = SemanticIndexer()
    semantic_indexer.load(str(emb_path), bm25_indexer.chunks)
    return Retriever(
        lexical_indexer=bm25_indexer,
        semantic_indexer=semantic_indexer,
    )


def is_valid_alpha(alpha: float) -> bool:
    """Check that alpha is a numeric weight within [0.0, 1.0]."""
    return (
        isinstance(alpha, (int, float))
        and not isinstance(alpha, bool)
        and 0.0 <= float(alpha) <= 1.0
    )
