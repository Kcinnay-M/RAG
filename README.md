*This project has been created as part of the 42 curriculum by yamorett.*

# RAG against the machine

Will you answer my questions?

## Description
This project implements a Retrieval-Augmented Generation (RAG) pipeline designed to answer technical questions about the vLLM codebase (`vllm-0.10.1`). It ingests Python source code, C++/CUDA kernels, and Markdown/text documentation, builds a persistent lexical BM25 index, retrieves the most relevant source locations (`file_path` and 1D character offsets), and generates context-grounded answers locally on CPU using `Qwen/Qwen3-0.6B`.

## System Architecture
The pipeline is organized into decoupled stages connected through strict Pydantic v2 data contracts (`src/datamodels.py`) and orchestrated via a Python Fire CLI (`src/__main__.py`, `src/CLIpipeline.py`):

1. **Ingestion & Chunking (`src/chunking.py`)**: Scans `data/raw/` for `.py`, `.md`, `.txt`, and C++/CUDA (`.cu`, `.cuh`, `.cpp`, `.h`, `.hpp`, `.inl`) files, parses them into length-bounded `DocumentChunk` objects with exact absolute character offsets, and preserves verbatim corpus-relative file paths.
2. **Tokenization & Indexing (`src/indexing.py`)**: Tokenizes chunks with a code-aware tokenizer (`CodeTokenizer`), enriches BM25 statistics with relative file-path tokens without altering stored chunk text or offsets, and persists a forward BM25 index (`chunks`, `doc_freqs`, `chunk_term_freqs`, `chunk_lengths`, `avgdl`) as JSON under `data/processed/index.json`.
3. **Retrieval (`src/retrieval.py`)**: Loads the persisted index into `Retriever`, computes BM25 scores on the fly across indexed chunks, selects the top-k candidates via `heapq.nlargest`, and exports `StudentSearchResults` containing `MinimalSource` spans.
4. **Augmentation & Generation (`src/generation.py`)**: Re-hydrates exact source slices from disk using stored character offsets, assembles a bounded context prompt (`PromptBuilder`, capped at 5 chunks / 8,000 characters), and runs local CPU inference with `Qwen/Qwen3-0.6B` (`LLMEngine`) to produce `StudentSearchResultsAndAnswer`.
5. **Local Evaluation (`src/evaluation.py`)**: Independently validates context-length compliance and computes macro-averaged `Recall@k` (strict 1D character-span `IoU > 0.05`) against answered reference datasets for rapid offline iteration.

## Instructions

### Prerequisites
- Python 3.10 or later
- [`uv`](https://docs.astral.sh/uv/) package manager
- Sufficient disk space for the vLLM corpus (`data/raw/vllm-0.10.1`) and `Qwen/Qwen3-0.6B` weights (~1.5 GB)

### Installation
```bash
uv sync
```
Or using the Makefile:
```bash
make install
```

### Makefile Targets
- `make install`: Synchronizes the virtual environment and dependencies via `uv sync`.
- `make run`: Executes the main CLI entrypoint (`uv run python -m src`).
- `make debug`: Launches the module under Python's `pdb` debugger.
- `make clean`: Removes Python temporary caches (`__pycache__`, `.mypy_cache`, `*.pyc`).
- `make fclean`: Runs `clean` and removes `.venv` and `data/output` (while preserving `uv.lock`).
- `make lint`: Runs `flake8` and `mypy` with the project's mandatory flags.
- `make lint-strict`: Runs `flake8` and `mypy --strict`.
- `make test`: Runs the unit test suite via `unittest`.
- Pipeline shortcuts: `make index`, `make search`, `make answer`, `make search-datasets`, `make evaluate`, `make moulinette`, and `make pipeline`.

## Chunking Strategy
To preserve semantic boundaries while strictly respecting the 2000-character `max_context_length` ceiling enforced by the evaluator, the pipeline applies format-specific strategies while maintaining the invariant `file_text[first_character_index:last_character_index] == chunk.content`:

* **Python Code (`PythonChunker`)**: Parses files via Python's `ast` module, isolating top-level `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` nodes while grouping intermediate module-level code (imports, constants). A cumulative line-to-character offset map translates 1-indexed AST coordinates into exact 1D character offsets, with automatic fallback to line-aware splitting on `SyntaxError`.
* **Markdown / Text (`MarkdownChunker`)**: Applies a recursive **split-and-merge** strategy across hierarchical separators (`\n# `, `\n## `, `\n### `, `\n\n`, `\n`). Separators remain attached to the following block so headings stay with their body text, and adjacent small blocks are greedily merged up to `max_chunk_size` to avoid micro-fragmentation.
* **C++ / CUDA Sources**: Reuses `MarkdownChunker` with code-neutral separators (`\n\n`, `\n`) so kernel and header files are segmented along logical blocks without false Markdown-header matches.
* **Size Enforcement, Overlap & Empty-Chunk Filtering**: Any unit exceeding `--max_chunk_size` (default `2000`) is split on the nearest preceding newline with a bounded sliding overlap (`min(chunk_overlap, max_chunk_size // 2)`, default `200`). Whitespace-only segments are discarded during chunking, and chunks producing zero lexical tokens are skipped during indexing so they do not skew `avgdl` or IDF.

## Retrieval Method
Retrieval relies on an **Okapi BM25** lexical ranking engine paired with a code-aware tokenizer and structural path enrichment:

* **Code-Aware Tokenization (`CodeTokenizer`)**: Splits text on non-word boundaries (`\W+`), retains the full lowercase identifier for exact matches (high IDF), and additionally expands `snake_case` and `CamelCase` identifiers into lowercase sub-tokens so natural-language queries match source symbols and vice versa.
* **Relative File-Path Enrichment (`path_weight = 3`)**: At indexing time, `BM25Indexer` strips the corpus common root and file extension, tokenizes the relative path with `CodeTokenizer`, and appends those tokens `path_weight` times to the chunk's BM25 token stream. This restores architectural context (module/model name) to isolated AST functions without mutating `chunk.content` or character offsets.
* **BM25 Scoring**: Term frequencies (`chunk_term_freqs`), document frequencies (`doc_freqs`), and lengths (`chunk_lengths`, `avgdl`) are precomputed and stored in `data/processed/index.json`. At query time, `BM25Indexer` computes Lucene-style non-negative IDF (`log(((N - n_q + 0.5) / (n_q + 0.5)) + 1.0)`) for query terms and scores each chunk linearly using `k1 = 1.5` and `b = 0.75`. `Retriever` extracts the top-k chunks in O(N log k) with `heapq.nlargest`.

## Example Usage

### 1. Index the codebase
```bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Single-query search
```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

### 3. Batch dataset search
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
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
| Full corpus indexing (`2,185` files, `22,459` chunks, `max_chunk_size=2000`) | `18.3 s` | <= 300 s (5 min) |
| Batch retrieval (`199` questions across docs + code, including 2 cold index loads) | `9.5 s` (~32 q/s) | <= 90 s (200 q.) |
| Single-query answer generation (`Qwen/Qwen3-0.6B`, CPU, `k=3`, `enable_thinking=False`) | `16.9 s` (warm cache) | N/A (CPU-bound) |

### Official Retrieval Quality (`./moulinette`, `IoU > 0.05`, `max_context_length = 2000`)
Configuration: `max_chunk_size=2000`, `chunk_overlap=200`, `path_weight=3`, `k1=1.5`, `b=0.75`.

| Dataset | Valid | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Target Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset_docs_public.json` (100 q.) | `True` | `63.0%` | `80.0%` | **`83.0%`** | `85.0%` | >= 80% |
| `dataset_code_public.json` (99 q.) | `True` | `59.6%` | `76.8%` | **`83.8%`** | `89.9%` | >= 50% |

### Effect of `max_chunk_size` on Recall@k, Index Size, and Latency
Measured in-memory across all 199 public questions (`chunk_overlap=200`, `path_weight=3`, `k1=1.5`, `b=0.75`):

| `max_chunk_size` | Chunks | Build Time | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` | 199q Search |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `500` | `80,841` | `5.6 s` | `62.0 / 73.0 / 80.0 / 87.0%` | `56.6 / 72.7 / 80.8 / 91.9%` | `25.7 s` |
| `1000` | `36,445` | `3.9 s` | `65.0 / 79.0 / 82.0 / 87.0%` | `59.6 / 76.8 / 79.8 / 89.9%` | `13.1 s` |
| `1500` | `26,657` | `3.5 s` | `68.0 / 82.0 / 83.0 / 86.0%` | `57.6 / 74.7 / 84.8 / 91.9%` | `10.3 s` |
| **`2000`** | **`22,459`** | **`3.3 s`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** | **`8.9 s`** |

*Trade-off analysis*: Smaller chunks (`500`–`1000`) slightly improve `@10` (recovering short reference spans penalized by the `IoU > 0.05` threshold) but fragment surrounding context and scale query latency linearly with chunk count. `1500` and `2000` achieve the best top-5 balance; keeping the default `2000` minimizes index size and latency while preserving complete functions and documentation sections for generation.

### Hyperparameter Ablation (OFAT around the Default Configuration)

**Relative Path Weight (`path_weight`)** — Restoring module/file context to isolated chunks yields the largest single improvement, especially on Python code (+21.2 pts at `@1` and +13.1 pts at `@5` between `0` and `3`), before plateauing at `5` due to BM25 TF saturation:

| `path_weight` | Docs `@1 / @3 / @5 / @10` | Code `@1 / @3 / @5 / @10` |
| :---: | :---: | :---: |
| `0` | `60.0 / 76.0 / 80.0 / 85.0%` | `38.4 / 62.6 / 70.7 / 79.8%` |
| `1` | `62.0 / 79.0 / 84.0 / 85.0%` | `51.5 / 71.7 / 78.8 / 84.8%` |
| **`3`** | **`63.0 / 80.0 / 83.0 / 85.0%`** | **`59.6 / 76.8 / 83.8 / 89.9%`** |
| `5` | `63.0 / 80.0 / 83.0 / 86.0%` | `59.6 / 77.8 / 84.8 / 89.9%` |

**BM25 Saturation (`k1`), Length Normalization (`b`), and `chunk_overlap`**:
* **`b` (`0.0` → `1.0`)**: Reveals a clear docs-vs-code trade-off. Docs steadily gain from stronger length normalization (`@5`: `77.0%` at `b=0.0` → `84.0%` at `b=1.0`), whereas code peaks at `b=0.3` (`@5`: `86.9%`) and degrades sharply at `b=1.0` (`@5`: `78.8%`) when long classes/functions are over-penalized. `b=0.75` sits at the Pareto knee (`83.0%` docs `@5`, `59.6%` peak code `@1`, `83.8%` code `@5`).
* **`k1` (`0.5` → `2.0`)**: `k1=0.5` saturates too early and weakens path weighting (`80.0%` docs `@5`, `55.6%` code `@1`); `k1=2.0` slightly boosts docs `@1` (`66.0%`) at the expense of code `@5` (`81.8%`). `k1=1.5` remains the most balanced setting.
* **`chunk_overlap` (`0` / `200` / `400`)**: Leaves docs strictly unchanged (`63.0 / 80.0 / 83.0 / 85.0%`) because hierarchical Markdown split-and-merge rarely falls back to `_enforce_size_limit`, while improving code `@1` by +4.0 pts (`55.6%` → `59.6%`) when large Python classes/functions exceed 2,000 characters.

## Design Decisions
* **Pydantic-First Data Contracts**: All inter-stage JSON payloads (`RagDataset`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) are validated and serialized via Pydantic (`model_validate_json`, `model_dump(mode="json")`), preventing untyped dictionary bugs and malformed JSON crashes.
* **Pointer-Based Search Output & On-the-Fly Re-hydration**: `search_dataset` stores only `(file_path, first_character_index, last_character_index)` via `MinimalSource`, and `answer_dataset` reads exact character slices from disk on demand. This keeps search outputs compact and cleanly decouples retrieval iteration from slow CPU generation.
* **Forward BM25 Index with Uniform Field Weighting**: Storing per-chunk term-frequency dictionaries keeps indexing (`18.3 s`) and search (`9.5 s` for 199 queries) simple, transparent, and well within performance bounds without premature complexity. Applying a uniform `path_weight = 3` across all file types avoids asymmetric score bias between `.py` and `.md` chunks inside the shared index.
* **CPU-Only PyTorch & Bounded Context Generation**: `Qwen/Qwen3-0.6B` is loaded in `torch.float32` and placed explicitly on `"cpu"` (no `accelerate` dependency). `PromptBuilder` owns the single grounding system prompt and caps context to 5 chunks / 8,000 characters, while `LLMEngine` defaults to `enable_thinking=False` to keep CPU latency practical (~17 s vs >3 min with verbose Chain-of-Thought).
* **Defensive CLI Design**: Every command normalizes Fire-coerced inputs (`str(query)`), rejects invalid integer bounds (`k < 0`, `max_chunk_size <= 0`, booleans), validates paths before running heavy loops, and catches I/O, JSON, and model errors gracefully without unhandled tracebacks.

## Challenges Faced
* **Markdown Micro-Fragmentation & Empty Chunks**: Naive recursive splitting initially produced fragmented heading-only chunks and ~21.7% empty or zero-token chunks that artificially depressed `avgdl` and distorted IDF scores. Solved by introducing greedy sibling merging in `MarkdownChunker._recursive_split` and dual empty/zero-token filtering in `chunking.py` and `indexing.py`.
* **Lost Module Context in AST-Split Python Files**: Isolating individual top-level functions with `PythonChunker` stripped away module/model context (e.g., `llama`, `paged_attention`, `scheduler`), capping initial code `Recall@1` at `38.4%`. Injecting relative file-path tokens into BM25 (`path_weight=3`) without modifying `chunk.content` lifted code `Recall@1` to `59.6%` and `Recall@5` to `83.8%`.
* **Offset Invariant & Overlap Edge Cases**: Recursive fallback into `_enforce_size_limit` initially mixed local substring indices with absolute file offsets, and small `--max_chunk_size` values could collide with a fixed `200`-character overlap. Fixed via an explicit `base_offset` parameter and clamping `chunk_overlap <= max_chunk_size // 2`.
* **Controlling `Qwen/Qwen3-0.6B` on CPU**:
  * Raw text prompting caused echoing and repetition loops; switching to `tokenizer.apply_chat_template(...)` with explicit `<|im_end|>` stop tokens and removing `repetition_penalty=1.2` fixed coherence.
  * Default `<think>...</think>` Chain-of-Thought generation consumed up to 3–4 minutes per query on CPU and could truncate mid-thought. Passing `enable_thinking=False` (with `<think>` fallback stripping) reduced single-query latency to `16.9 s` while producing cleaner, grounded answers.
* **Strict Static Typing (`mypy --strict`) with ML Libraries**: Third-party libraries (`fire`, `tqdm`, `torch`, `transformers`) expose incomplete stubs or heavily overloaded signatures. Confining targeted `# type: ignore[...]` comments strictly to external library calls kept all 9 modules passing `flake8` and `mypy --strict` cleanly.

## Resources

### References
* Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
* [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/) & [`Qwen/Qwen3-0.6B` Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
* [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/)
* [Python `ast` Module Documentation](https://docs.python.org/3/library/ast.html)
* [Python Fire Documentation](https://github.com/google/python-fire)
* [`uv` Documentation](https://docs.astral.sh/uv/)

### AI Usage Disclosure
AI tools (Gemini) were used as an interactive engineering, code-review, and debugging collaborator during development, specifically for:
* **Architecture & Conceptual Discussions**: Reviewing RAG pipeline design, BM25 scoring mechanics (IDF variants, `k1`/`b` behavior, path weighting), AST-based and split-and-merge chunking trade-offs, and Pydantic data contracts.
* **Code Audit & Troubleshooting**: Identifying offset/overlap edge cases in `chunking.py`, hardening CLI defensive checks against Python Fire coercions, resolving `mypy --strict` third-party typing issues, and tuning `Qwen/Qwen3-0.6B` CPU inference (`apply_chat_template`, stop tokens, `enable_thinking`, and context budgeting).
* **Benchmarking & Documentation**: Designing the OFAT hyperparameter ablation protocol, analyzing failure cases on the public datasets, and structuring/editing sections of this `README.md`.
