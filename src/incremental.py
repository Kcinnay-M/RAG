from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel

from src.chunking import DocumentChunk
from src.indexing import ALLOWED_EXTS, BM25Indexer, CodeTokenizer
from src.semantic import SemanticIndexer

ChunkFilesFn = Callable[[List[Path], int, str], List[DocumentChunk]]


class IndexManifest(BaseModel):
    """Persisted snapshot of the last full or incremental index build."""

    data_dir: str
    max_chunk_size: int
    semantic: bool
    common_root: Optional[str] = None
    files: Dict[str, str]


@dataclass(frozen=True)
class FileDiff:
    """File-level changes detected between two scans of the corpus."""

    added: List[str]
    modified: List[str]
    deleted: List[str]

    @property
    def has_changes(self) -> bool:
        """Return True if at least one file was added, modified, or deleted."""
        return bool(self.added or self.modified or self.deleted)


def compute_file_hash(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file's raw bytes."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def scan_and_hash_files(data_dir: str) -> Dict[str, str]:
    """Scan eligible corpus files and map each path string to its SHA-256."""
    raw_path = Path(data_dir)
    if not raw_path.is_dir():
        raise FileNotFoundError(
            f"Target directory '{data_dir}' does not exist."
        )

    files = sorted(
        f for f in raw_path.rglob("*")
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTS
    )

    file_hashes: Dict[str, str] = {}
    for file_path in files:
        try:
            file_hashes[str(file_path)] = compute_file_hash(file_path)
        except OSError as e:
            print(f"[ERROR] Failed to hash {file_path}: {e}")

    return file_hashes


def compute_file_diff(
    old_files: Dict[str, str],
    current_files: Dict[str, str],
) -> FileDiff:
    """Compare previous and current file hashes to list corpus changes."""
    old_keys = set(old_files.keys())
    current_keys = set(current_files.keys())

    added = sorted(current_keys - old_keys)
    deleted = sorted(old_keys - current_keys)
    modified = sorted(
        path for path in (old_keys & current_keys)
        if old_files[path] != current_files[path]
    )
    return FileDiff(added=added, modified=modified, deleted=deleted)


def compute_common_root(chunks: List[DocumentChunk]) -> Optional[Path]:
    """Compute the deepest common parent directory across indexed chunks."""
    if not chunks:
        return None
    try:
        parents = [str(Path(c.file_path).parent) for c in chunks]
        return Path(os.path.commonpath(parents))
    except ValueError:
        return None


def save_manifest(manifest: IndexManifest, file_path: Path) -> None:
    """Serialize an IndexManifest to JSON on disk."""
    file_path.write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )


def load_manifest(file_path: Path) -> IndexManifest:
    """Load and validate an IndexManifest from disk."""
    return IndexManifest.model_validate_json(
        file_path.read_text(encoding="utf-8")
    )


def save_initial_manifest(
    file_paths: List[Path],
    chunks: List[DocumentChunk],
    data_dir: str,
    max_chunk_size: int,
    semantic: bool,
    save_dir: Path,
) -> Path:
    """Hash ingested files and persist manifest.json after a full build."""
    file_hashes: Dict[str, str] = {}
    for file_path in sorted(file_paths):
        try:
            file_hashes[str(file_path)] = compute_file_hash(file_path)
        except OSError as e:
            print(f"[ERROR] Failed to hash {file_path}: {e}")

    common_root = compute_common_root(chunks)
    manifest = IndexManifest(
        data_dir=data_dir,
        max_chunk_size=max_chunk_size,
        semantic=semantic,
        common_root=str(common_root) if common_root else None,
        files=file_hashes,
    )
    manifest_file = save_dir / "manifest.json"
    save_manifest(manifest, manifest_file)
    return manifest_file


def run_incremental_update(
    save_dir: str,
    chunk_files_fn: ChunkFilesFn,
) -> None:
    """
    Incrementally update an existing index using the last saved configuration
    in manifest.json (added, modified, and deleted files only).
    """
    processed_path = Path(save_dir)
    manifest_file = processed_path / "manifest.json"
    index_file = processed_path / "index.json"

    if not manifest_file.is_file() or not index_file.is_file():
        print(
            f"Error: Existing index or manifest not found under {save_dir}/. "
            "Please run 'index --incremental' first."
        )
        return

    try:
        manifest = load_manifest(manifest_file)
    except Exception as e:
        print(f"Error loading manifest: {e}")
        return

    try:
        current_files = scan_and_hash_files(manifest.data_dir)
    except Exception as e:
        print(f"Error scanning '{manifest.data_dir}': {e}")
        return

    diff = compute_file_diff(manifest.files, current_files)
    if not diff.has_changes:
        print("Index is already up to date (0 files changed).")
        return

    print(
        f"Detected changes: +{len(diff.added)} added, "
        f"~{len(diff.modified)} modified, -{len(diff.deleted)} deleted."
    )

    emb_path = index_file.with_name("embeddings.npy")
    if manifest.semantic and not emb_path.is_file():
        print(
            f"Error: Semantic index not found at {emb_path}. "
            "Please run 'index --semantic --incremental' first."
        )
        return

    try:
        bm25_indexer = BM25Indexer(tokenizer=CodeTokenizer())
        bm25_indexer.load(str(index_file))
        semantic_indexer: Optional[SemanticIndexer] = None
        if manifest.semantic:
            semantic_indexer = SemanticIndexer()
            semantic_indexer.load(str(emb_path), bm25_indexer.chunks)
    except Exception as e:
        print(f"Error loading existing index: {e}")
        return

    stale_files = set(diff.deleted) | set(diff.modified)
    kept_indices = [
        idx for idx, chunk in enumerate(bm25_indexer.chunks)
        if chunk.file_path not in stale_files
    ]

    files_to_rechunk = [Path(p) for p in (diff.added + diff.modified)]
    new_chunks = (
        chunk_files_fn(
            files_to_rechunk,
            manifest.max_chunk_size,
            "Chunking changed files",
        )
        if files_to_rechunk
        else []
    )

    common_root = (
        Path(manifest.common_root)
        if manifest.common_root is not None
        else None
    )

    try:
        accepted_new_chunks = bm25_indexer.update_index(
            kept_indices=kept_indices,
            new_chunks=new_chunks,
            common_root=common_root,
        )
        if semantic_indexer is not None:
            semantic_indexer.update_index(
                kept_indices=kept_indices,
                new_chunks=accepted_new_chunks,
                common_root=common_root,
            )
    except Exception as e:
        print(f"Error updating index: {e}")
        return

    try:
        bm25_indexer.save(str(index_file))
        if semantic_indexer is not None:
            semantic_indexer.save(str(emb_path))

        final_root = (
            common_root
            if common_root is not None
            else compute_common_root(bm25_indexer.chunks)
        )
        updated_manifest = IndexManifest(
            data_dir=manifest.data_dir,
            max_chunk_size=manifest.max_chunk_size,
            semantic=manifest.semantic,
            common_root=str(final_root) if final_root else None,
            files=current_files,
        )
        save_manifest(updated_manifest, manifest_file)
    except Exception as e:
        print(f"Error saving updated index: {e}")
        return

    print(
        f"Incremental update complete! Retained {len(kept_indices)} chunks, "
        f"indexed {len(accepted_new_chunks)} new chunks "
        f"(total: {bm25_indexer.total_chunks})."
    )
