*This project has been created as part of the 42 curriculum by yamorett.*

# RAG against the machine

Will you answer my questions?

## Description
This project implements a Retrieval-Augmented Generation (RAG) pipeline designed to answer technical questions about the vLLM codebase (`vllm-0.10.1`). It ingests Python source code, C++/CUDA kernels, and Markdown/text documentation, builds a persistent lexical BM25 index (mandatory default), optionally supports dense semantic embeddings (`sentence-transformers/all-MiniLM-L6-v2`, Bonus 1), hybrid lexical-semantic retrieval (Bonus 2), and SHA-256 incremental index updates (Bonus 3), retrieves the most relevant source locations (`file_path` and 1D character offsets), and generates context-grounded answers locally on CPU using `Qwen/Qwen3-0.6B`.

## System Architecture
The pipeline is organized into decoupled stages connected through strict Pydantic v2 data contracts (`src/datamodels.py`) and orchestrated via a Python Fire CLI (`src/__main__.py`, `src/CLIpipeline.py`):

1. **Ingestion & Chunking (`src/chunking.py`)**: Scans `data/raw/` for `.py`, `.md`, `.txt`, and C++/CUDA (`.cu`, `.cuh`, `.cpp`, `.h`, `.hpp`, `.inl`) files, parses them into length-bounded `DocumentChunk` objects with exact absolute character offsets, and preserves verbatim corpus-relative file paths.
2. **Lexical Tokenization & Indexing (`src/indexing.py`)**: Tokenizes chunks with a code-aware tokenizer (`CodeTokenizer`), enriches BM25 statistics with relative file-path tokens without altering stored chunk text or offsets, and persists a forward BM25 index (`chunks`, `doc_freqs`, `chunk_term_freqs`, `chunk_lengths`, `avgdl`) as JSON under `data/processed/index.json`.
3. **Dense Semantic Indexing — Bonus 1 (`src/semantic.py`)**: Optional `SemanticIndexer` module activated only when `--semantic` or a semantic/hybrid retrieval mode is requested. Lazily loads `sentence-transformers/all-MiniLM-L6-v2` on CPU (FP32), encodes chunks aligned 1-to-1 with `BM25Indexer.chunks`, and persists L2-normalized vectors in `data/processed/embeddings.npy` (no metadata duplication).
4. **Incremental Indexing — Bonus 3 (`src/incremental.py`)**: Opt-in incremental update workflow activated via `index --incremental` (which persists a Pydantic `IndexManifest` with SHA-256 file hashes and build parameters under `data/processed/manifest.json`). Subsequent `update_index` runs detect added, modified, and deleted files, retain unchanged BM25 term-frequency entries and NumPy embedding rows via index slicing, re-chunk/re-encode only changed files, and recompute global `doc_freqs` and `avgdl` for exact mathematical equivalence with a full rebuild.
5. **Retrieval — Mandatory + Bonus 2 (`src/retrieval.py`)**: `Retriever` supports three modes — `"lexical"` (default mandatory BM25), `"semantic"` (cosine similarity over dense vectors), and `"hybrid"` (max-normalized linear combination of BM25 and cosine scores controlled by `--alpha`) — selecting the top-k candidates via `heapq.nlargest` and exporting `StudentSearchResults` containing `MinimalSource` spans.
6. **Augmentation & Generation (`src/generation.py`)**: Re-hydrates exact source slices from disk using stored character offsets, assembles a bounded context prompt (`PromptBuilder`, capped at 5 chunks / 8,000 characters), and runs local CPU inference with `Qwen/Qwen3-0.6B` (`LLMEngine`) to produce `StudentSearchResultsAndAnswer`.
7. **Local Evaluation (`src/evaluation.py`)**: Independently validates context-length compliance and computes macro-averaged `Recall@k` (strict 1D character-span `IoU > 0.05`) against answered reference datasets for rapid offline iteration.

## Instructions

### Prerequisites
- Python 3.10 or later
- [`uv`](https://docs.astral.sh/uv/) package manager
- Sufficient disk space for the vLLM corpus (`data/raw/vllm-0.10.1`), `Qwen/Qwen3-0.6B` weights (~1.5 GB), and optionally `all-MiniLM-L6-v2` weights (~90 MB)

### Installation
```bash
uv sync
```
Or using the Makefile:
```bash
make install
```

### Makefile Targets
- **Environment & Quality**: `make install`, `make run`, `make debug`, `make clean`, `make fclean`, `make lint`, `make lint-strict`, `make test`.
- **Mandatory Pipeline (BM25 lexical default)**: `make index`, `make search`, `make answer`, `make search-datasets`, `make evaluate`, `make moulinette`, `make pipeline`.
- **Bonus 1 (Semantic search)**: `make index-semantic`, `make search-semantic`, `make answer-semantic`, `make search-datasets-semantic`, `make evaluate-semantic`, `make pipeline-semantic`.
- **Bonus 2 (Hybrid search, `ALPHA ?= 0.7`)**: `make search-hybrid`, `make answer-hybrid`, `make search-datasets-hybrid`, `make evaluate-hybrid`, `make pipeline-hybrid`.
- **Bonus 3 (Incremental indexing)**: `make index-incremental`, `make index-semantic-incremental`, `make update-index`.

## Chunking Strategy
To preserve semantic boundaries while strictly respecting the 2000-character `max_context_length` ceiling enforced by the evaluator, the pipeline applies format-specific strategies while maintaining the invariant `file_text[first_character_index:last_character_index] == chunk.content`:

* **Python Code (`PythonChunker`)**: Parses files via Python's `ast` module, isolating top-level `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` nodes while grouping intermediate module-level code (imports, constants). A cumulative line-to-character offset map translates 1-indexed AST coordinates into exact 1D character offsets, with automatic fallback to line-aware splitting on `SyntaxError`.
* **Markdown / Text (`MarkdownChunker`)**: Applies a recursive **split-and-merge** strategy across hierarchical separators (`\n# `, `\n## `, `\n### `, `\n\n`, `\n`). Separators remain attached to the following block so headings stay with their body text, and adjacent small blocks are greedily merged up to `max_chunk_size` to avoid micro-fragmentation.
* **C++ / CUDA Sources**: Reuses `MarkdownChunker` with code-neutral separators (`\n\n`, `\n`) so kernel and header files are segmented along logical blocks without false Markdown-header matches.
* **Size Enforcement, Overlap & Empty-Chunk Filtering**: Any unit exceeding `--max_chunk_size` (default `2000`) is split on the nearest preceding newline with a bounded sliding overlap (`min(chunk_overlap, max_chunk_size // 2)`, default `200`). Whitespace-only segments are discarded during chunking, and chunks producing zero lexical tokens are skipped during indexing so they do not skew `avgdl` or IDF.

## Retrieval Method

### Lexical Retrieval (Mandatory Default — Okapi BM25)
* **Code-Aware Tokenization (`CodeTokenizer`)**: Splits text on non-word boundaries (`\W+`), retains the full lowercase identifier for exact matches (high IDF), and additionally expands `snake_case` and `CamelCase` identifiers into lowercase sub-tokens so natural-language queries match source symbols and vice versa.
* **Relative File-Path Enrichment (`path_weight = 3`)**: At indexing time, `BM25Indexer` strips the corpus common root and file extension, tokenizes the relative path with `CodeTokenizer`, and appends those tokens `path_weight` times to the chunk's BM25 token stream. This restores architectural context (module/model name) to isolated AST functions without mutating `chunk.content` or character offsets.
* **BM25 Scoring**: Term frequencies (`chunk_term_freqs`), document frequencies (`doc_freqs`), and lengths (`chunk_lengths`, `avgdl`) are precomputed and stored in `data/processed/index.json`. At query time, `BM25Indexer` computes Lucene-style non-negative IDF (`log(((N - n_q + 0.5) / (n_q + 0.5)) + 1.0)`) for query terms and scores each chunk linearly using `k1 = 1.5` and `b = 0.75`. `Retriever` extracts the top-k chunks in O(N log k) with `heapq.nlargest`.

### Dense Semantic Indexing (Bonus 1 — `SemanticIndexer`)
* **Bi-Encoder on CPU**: Uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, native `max_length=256`) in PyTorch FP32 with `torch.set_num_threads(min(8, cpu_count))` to avoid OpenMP thread contention.
* **Context Enrichment & Batch Optimization**: Prepends the POSIX relative path (`f"{rel_path}\n{chunk.content}"`) strictly during encoding so the path sits at the start of the 256-token window without mutating stored offsets. Chunks are temporarily sorted by character length before forming batches of `64` to minimize padding waste, encoded via attention-masked **Mean Pooling** + **L2 normalization**, and written back to their original row index.
* **Aligned Binary Storage**: Saved as a raw `(N, 384)` `float32` NumPy matrix (`data/processed/embeddings.npy`, ~33 MiB), aligned 1-to-1 with `BM25Indexer.chunks`. `load()` enforces exact row-count equality against `index.json` (with `mmap_mode="r"` support), and query scoring reduces to a single BLAS dot product (`embeddings @ query_vec`).

### Hybrid Retrieval (Bonus 2 — Max-Normalized Linear Fusion)
* **Formula**: Combines all positive scores from both engines on a shared `[0, 1]` scale by dividing each engine's scores by its per-query maximum:
  $$\text{Score}(d) = \alpha \cdot \frac{\text{BM25}(d)}{\max \text{BM25}} + (1 - \alpha) \cdot \frac{\text{Cosine}(d)}{\max \text{Cosine}}$$
* **Default Balance (`alpha = 0.7`)**: Preserves BM25's high-confidence signal on exact code identifiers and CLI flags while leveraging semantic embeddings to resolve paraphrased conceptual queries and break ties. Chunks are merged by their logical key `(file_path, first_character_index, last_character_index)`.

## Example Usage

### 1. Index the codebase (Mandatory BM25 vs. Bonus Semantic)
```bash
# Mandatory BM25 lexical index only (~18 s)
uv run python -m src index --max_chunk_size 2000

# Mandatory BM25 + Bonus 1 semantic embeddings (~3 min 45 s)
uv run python -m src index --max_chunk_size 2000 --semantic
```
```bash
# Bonus 3: Build with incremental manifest, then apply incremental updates
uv run python -m src index --max_chunk_size 2000 --semantic --incremental
uv run python -m src update_index
```

### 2. Single-query search (Lexical, Semantic, or Hybrid)
```bash
# Default mandatory lexical mode
uv run python -m src search "How to configure the OpenAI server?" --k 5

# Bonus 1: Pure semantic search
uv run python -m src search "How does vLLM manage KV cache memory fragmentation?" --k 5 --mode semantic

# Bonus 2: Hybrid lexical + semantic search
uv run python -m src search "How does vLLM manage KV cache memory fragmentation?" --k 5 --mode hybrid --alpha 0.7
```

### 3. Batch dataset search
```bash
# Mandatory lexical mode
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# Bonus 2: Hybrid mode
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results_hybrid/UnansweredQuestions \
  --mode hybrid --alpha 0.7
```

### 4. Local Recall@k evaluation (and official moulinette check)
```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

### 5. Single-query answer generation
```bash
uv run python -m src answer "How do you run the OpenAI compatible server in vLLM?" --k 3
uv run python -m src answer "How does vLLM manage KV cache memory fragmentation?" --k 3 --mode hybrid --alpha 0.7
```

### 6. Batch dataset answer generation
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Performance Analysis

### Runtime Benchmarks (CPU-only)
| Stage | Measured Time | Target Threshold |
| :--- | :--- | :--- |
| Mandatory BM25 indexing (`2,185` files, `22,459` chunks, `max_chunk_size=2000`) | `18.3 s` | <= 300 s (5 min) |
| Full indexing with Bonus 1 (`--semantic`, BM25 + `all-MiniLM-L6-v2` FP32, `33 MiB`) | `~224 s` (`~3m 44s`) | <= 300 s (5 min) |
| Batch retrieval — Lexical (`199` questions across docs + code, 2 cold loads) | `9.5 s` (~32 q/s) | <= 90 s (200 q.) |
| Batch retrieval — Semantic (`199` questions, 2 cold model + index loads) | `~20 s` (~10 q/s) | <= 90 s (200 q.) |
| Batch retrieval — Hybrid (`199` questions, 2 cold model + index loads) | `~24 s` (~8 q/s) | <= 90 s (200 q.) |
| Single-query answer generation (`Qwen/Qwen3-0.6B`, CPU, `k=3`, `enable_thinking=False`) | `16.9 s` (warm cache) | N/A (CPU-bound) |
| Incremental update — 0 files changed (`make update-index`, incl. Python/PyTorch startup) | `5.6 s` (`~40 ms` scan/SHA-256) | << 300 s |
| Incremental update — +1 file added (`22,459` kept, `1` chunk encoded) | `5.0 s` | << 300 s |
| Incremental update — -1 file deleted (`22,459` kept, no model weights loaded) | `3.8 s` | << 300 s |

### Official Retrieval Quality — Mandatory BM25 (`./moulinette`, `IoU > 0.05`, `max_context_length = 2000`)
Configuration: `max_chunk_size=2000`, `chunk_overlap=200`, `path_weight=3`, `k1=1.5`, `b=0.75`.

| Dataset | Valid | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Target Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_docs_public.json` (100 q.) | `True` | `63.0%` | `80.0%` | **`83.0%`** | `85.0%` | >= 80% |
| `dataset_code_public.json` (99 q.) | `True` | `59.6%` | `76.8%` | **`83.8%`** | `89.9%` | >= 50% |

### Bonus 1 & 2 Evaluation — Lexical vs. Semantic vs. Hybrid
**Embedding Model Selection (Pure Semantic, `22,459` chunks with relative path prefix):**

| Embedding Model | Encode Time | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` |
| :--- | :---: | :---: | :---: |
| `minishlab/potion-retrieval-32M` (static Model2Vec) | `1.2 s` | `30.0 / 39.0 / 40.0 / 50.0%` | `18.2 / 24.2 / 32.3 / 41.4%` |
| **`sentence-transformers/all-MiniLM-L6-v2` (PyTorch FP32, `thr=8`)** | **`204.1 s`** | **`31.0 / 50.0 / 63.0 / 69.0%`** | **`26.3 / 33.3 / 43.4 / 49.5%`** |

*Takeaway*: Static token-averaging embeddings (`potion-retrieval-32M`) are ultra-fast but suffer severe dilution on technical 2,000-character chunks (even shrinking chunks to `800` chars without merging plateaued at `53.0%` docs `@5` / `37.4%` code `@5`). Switching to a contextual Transformer (`all-MiniLM-L6-v2`) delivers +23 pts on docs `@5` and +11.1 pts on code `@5` while staying under the 5-minute indexing ceiling on CPU with zero extra dependencies beyond `numpy`.

**Hybrid Fusion Strategy Benchmark (199 public questions, same `22,459` chunks):**

| Method | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` | Fusion Overhead |
| :--- | :---: | :---: | :---: |
| BM25 only (mandatory ref) | `63.0 / 80.0 / 83.0 / 85.0%` | `59.6 / 76.8 / 83.8 / 89.9%` | `0.33 s` |
| Semantic only (Bonus 1) | `31.0 / 50.0 / 63.0 / 69.0%` | `26.3 / 33.3 / 43.4 / 49.5%` | `0.40 s` |
| `Linear ALL` ($\alpha = 0.50$) | `63.0 / 82.0 / 85.0 / 89.0%` | `53.5 / 75.8 / 86.9 / 87.9%` | `0.59 s` |
| `Linear ALL` ($\alpha = 0.60$) | `65.0 / 80.0 / 84.0 / 88.0%` | `58.6 / 79.8 / 86.9 / 87.9%` | `0.59 s` |
| **`Linear ALL` ($\alpha = 0.70$, default)** | **`65.0 / 80.0 / 86.0 / 89.0%`** | **`61.6 / 81.8 / 87.9 / 87.9%`** | **`0.59 s`** |
| `Linear ALL` ($\alpha = 0.80$) | `65.0 / 81.0 / 83.0 / 90.0%` | `62.6 / 79.8 / 87.9 / 87.9%` | `0.59 s` |
| `Linear ALL` ($\alpha = 0.85$) | `67.0 / 80.0 / 84.0 / 90.0%` | `61.6 / 79.8 / 86.9 / 88.9%` | `0.59 s` |
| `Linear Top-100 Min-Max` ($\alpha = 0.70$) | `66.0 / 82.0 / 85.0 / 90.0%` | `54.5 / 79.8 / 84.8 / 87.9%` | `0.25 s` |
| `Linear Top-100 Min-Max` ($\alpha = 0.80$) | `66.0 / 82.0 / 85.0 / 89.0%` | `59.6 / 77.8 / 86.9 / 88.9%` | `0.25 s` |
| `RRF` ($k=60$, $\alpha = 0.50$) | `55.0 / 70.0 / 73.0 / 83.0%` | `39.4 / 61.6 / 70.7 / 80.8%` | `0.25 s` |
| `RRF` ($k=60$, $\alpha = 0.70$) | `56.0 / 72.0 / 80.0 / 85.0%` | `43.4 / 70.7 / 79.8 / 85.9%` | `0.25 s` |
| `RRF` ($k=60$, $\alpha = 0.80$) | `60.0 / 74.0 / 81.0 / 88.0%` | `51.5 / 74.7 / 80.8 / 85.9%` | `0.25 s` |

*Fusion analysis*:
* **Why `Linear ALL` outperforms `RRF`**: On technical code queries, BM25 often has a decisive confidence gap on exact identifiers or flags. Rank-only fusion (`RRF`) discards score magnitudes and allows lower-precision semantic hits to displace strong lexical matches (-6 to -10 pts at `@5`).
* **Why full-corpus max-normalization beats Top-100 Min-Max**: Stretching the narrow top-100 cosine band to `[0, 1]` amplifies semantic noise and introduces a sharp cutoff at rank 100. Dividing all positive scores by each engine's query maximum eliminates the `top_n` hyperparameter while adding only ~3 ms/query.
* **Net hybrid gain (`alpha = 0.70`)**: Improves docs by **+2.0 pts `@1`**, **+3.0 pts `@5`** (`83.0%` → `86.0%`), and **+4.0 pts `@10`** (`85.0%` → `89.0%`), and improves code by **+2.0 pts `@1`**, **+5.0 pts `@3`** (`76.8%` → `81.8%`), and **+4.1 pts `@5`** (`83.8%` → `87.9%`).

### Effect of `max_chunk_size` on Recall@k, Index Size, and Latency (Mandatory BM25)
Measured in-memory across all 199 public questions (`chunk_overlap=200`, `path_weight=3`, `k1=1.5`, `b=0.75`):

| `max_chunk_size` | Chunks | Build Time | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` | 199q Search |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `500` | `80,841` | `5.6 s` | `62.0 / 73.0 / 80.0 / 87.0%` | `56.6 / 72.7 / 80.8 / 91.9%` | `25.7 s` |
| `1000` | `36,445` | `3.9 s` | `65.0 / 79.0 / 82.0 / 87.0%` | `59.6 / 76.8 / 79.8 / 89.9%` | `13.1 s` |
| `1500` | `26,657` | `3.5 s` | `68.0 / 82.0 / 83.0 / 86.0%` | `57.6 / 74.7 / 84.8 / 91.9%` | `10.3 s` |
| **`2000`** | **`22,459`** | **`3.3 s`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** | **`8.9 s`** |

*Trade-off analysis*: Smaller chunks (`500`–`1000`) slightly improve `@10` (recovering short reference spans penalized by the `IoU > 0.05` threshold) but fragment surrounding context and scale query latency (and semantic encoding time) linearly with chunk count. Keeping the default `2000` minimizes index size and latency, keeps CPU semantic indexing under 5 minutes, and preserves complete functions and documentation sections for generation.

**Impact on Semantic & Hybrid Retrieval (`all-MiniLM-L6-v2`, `alpha = 0.70`)**:
Because `all-MiniLM-L6-v2` truncates inputs at `256` tokens, smaller chunks (`1000`–`1500` chars) reduce truncation loss and markedly lift pure semantic recall on code (+12.2 pts at `@5` and +18.2 pts at `@10` between `2000` and `1000`). However, in hybrid mode BM25 already covers the full chunk without truncation: `max_chunk_size = 2000` retains the highest hybrid `Recall@5` on both datasets (`86.0%` docs, `87.9%` code) while keeping full CPU semantic indexing safely under the 5-minute threshold (`204.1 s` encoding vs. `255.8 s` at `1500` and `358.3 s` at `1000`, which exceeds the 300 s budget).

| `max_chunk_size` | Chunks | Semantic Encode | Semantic (`docs @5` / `code @5`) | Hybrid (`docs @1/@5/@10`) | Hybrid (`code @1/@5/@10`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1000` | `36,445` | `358.3 s` *(> 5 min)* | `64.0% / 55.6%` | `70.0 / 85.0 / 89.0%` | `61.6 / 86.9 / 92.9%` |
| `1500` | `26,657` | `255.8 s` | `65.0% / 50.5%` | `68.0 / 84.0 / 90.0%` | `58.6 / 86.9 / 92.9%` |
| **`2000`** | **`22,459`** | **`204.1 s`** | **`63.0% / 43.4%`** | **`65.0 / 86.0 / 89.0%`** | **`61.6 / 87.9 / 87.9%`** |

### Hyperparameter Ablation (OFAT around the Default BM25 Configuration)

**Relative Path Weight (`path_weight`)** — Restoring module/file context to isolated chunks yields the largest single improvement, especially on Python code (+21.2 pts at `@1` and +13.1 pts at `@5` between `0` and `3`), before plateauing at `5` due to BM25 TF saturation:

| `path_weight` | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` |
| :---: | :---: | :---: |
| `0` | `60.0 / 76.0 / 80.0 / 85.0%` | `38.4 / 62.6 / 70.7 / 79.8%` |
| `1` | `62.0 / 79.0 / 84.0 / 85.0%` | `51.5 / 71.7 / 78.8 / 84.8%` |
| **`3`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** |
| `5` | `63.0 / 80.0 / 83.0 / 86.0%` | `59.6 / 77.8 / 84.8 / 89.9%` |

**BM25 Saturation (`k1`), Length Normalization (`b`), and `chunk_overlap`**:
| Parameter | Value | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` |
| :--- | :---: | :---: | :---: |
| `b` | `0.0` | `53.0 / 70.0 / 77.0 / 79.0%` | `56.6 / 79.8 / 84.8 / 89.9%` |
| `b` | `0.3` | `55.0 / 76.0 / 79.0 / 82.0%` | `56.6 / 78.8 / 86.9 / 89.9%` |
| `b` | **`0.75`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** |
| `b` | `1.0` | `65.0 / 80.0 / 84.0 / 86.0%` | `57.6 / 72.7 / 78.8 / 87.9%` |
| `k1` | `0.5` | `63.0 / 77.0 / 80.0 / 84.0%` | `55.6 / 78.8 / 82.8 / 90.9%` |
| `k1` | **`1.5`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** |
| `k1` | `2.0` | `66.0 / 80.0 / 83.0 / 87.0%` | `58.6 / 74.7 / 81.8 / 88.9%` |
| `chunk_overlap` | `0` | `63.0 / 80.0 / 83.0 / 85.0%` | `55.6 / 76.8 / 83.8 / 88.9%` |
| `chunk_overlap` | **`200`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** |
| `chunk_overlap` | `400` | `63.0 / 80.0 / 83.0 / 85.0%` | `58.6 / 79.8 / 84.8 / 90.9%` |

## Design Decisions
* **Strict Mandatory / Bonus Isolation**: Every CLI command defaults to the mandatory pipeline (`--semantic=False`, `--mode lexical`). `SemanticIndexer` lives in its own module (`src/semantic.py`) with lazy model loading so mandatory runs never touch PyTorch embedding weights or `embeddings.npy`.
* **1-to-1 Aligned Binary Storage (`embeddings.npy`)**: Passing `BM25Indexer.chunks` (already filtered of zero-token chunks) to `SemanticIndexer.build_index` guarantees row `i` matches `chunks[i]`, avoiding metadata duplication and enabling fast `np.load(..., mmap_mode="r")` with strict row-count integrity checks on load.
* **Pydantic-First Data Contracts**: All inter-stage JSON payloads (`RagDataset`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) are validated and serialized via Pydantic (`model_validate_json`, `model_dump(mode="json")`), preventing untyped dictionary bugs and malformed JSON crashes.
* **Pointer-Based Search Output & On-the-Fly Re-hydration**: `search_dataset` stores only `(file_path, first_character_index, last_character_index)` via `MinimalSource`, and `answer_dataset` reads exact character slices from disk on demand. This keeps search outputs compact and cleanly decouples retrieval iteration from slow CPU generation.
* **Forward BM25 Index with Uniform Field Weighting**: Storing per-chunk term-frequency dictionaries keeps indexing (`18.3 s`) and search (`9.5 s` for 199 queries) simple, transparent, and well within performance bounds without premature complexity. Applying a uniform `path_weight = 3` across all file types avoids asymmetric score bias between `.py` and `.md` chunks inside the shared index.
* **CPU-Only PyTorch & Bounded Context Generation**: `Qwen/Qwen3-0.6B` and `all-MiniLM-L6-v2` run in native `torch.float32` on `"cpu"` (no `accelerate` or `fastembed
* **Manifest-Locked Incremental Updates (Bonus 3)**: `index --incremental` records `data_dir`, `max_chunk_size`, `semantic`, `common_root`, and SHA-256 hashes in `manifest.json`. `update_index` intentionally accepts no configuration flags and reuses the recorded settings, eliminating mixed-chunk-size corruption or `index.json` / `embeddings.npy` desynchronization. Full rebuilds without `--semantic` or `--incremental` automatically remove stale `embeddings.npy` or `manifest.json` artifacts, and `manifest.json` is written last so interrupted updates remain recoverable.