from pathlib import Path
import json
from typing import List, Optional

from tqdm import tqdm  # type: ignore[import-untyped]

from src.pipeline_helpers import (chunk_files, embeddings_path,
                                  is_valid_alpha, build_retriever)
from src.chunking import DocumentChunk
from src.indexing import CodeTokenizer, BM25Indexer, ALLOWED_EXTS
from src.incremental import run_incremental_update, save_initial_manifest
from src.semantic import SemanticIndexer
from src.generation import PromptBuilder, LLMEngine
from src.evaluation import evaluate_search_results, validate_context_lengths
from src.datamodels import (MinimalSource, MinimalSearchResults,
                            StudentSearchResults, RagDataset,
                            MinimalAnswer, StudentSearchResultsAndAnswer)


class RAGPipelineCLI:
    """
    Command-Line Interface for the RAG pipeline.
    """

    def index(
        self,
        max_chunk_size: int = 2000,
        data_dir: str = "data/raw",
        save_dir: str = "data/processed",
        semantic: bool = False,
        incremental: bool = False,
    ) -> None:
        """
        Ingest the raw codebase and build the searchable BM25 index.
        """
        if (
            not isinstance(max_chunk_size, int)
            or isinstance(max_chunk_size, bool)
            or max_chunk_size <= 0
        ):
            print("Error: --max_chunk_size must be a positive integer.")
            return

        raw_path = Path(data_dir)
        processed_path = Path(save_dir)

        if not raw_path.is_dir():
            print(f"Error: Target directory '{data_dir}' does not exist.")
            return

        files_to_process = [
            f for f in raw_path.rglob('*')
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTS
        ]

        print(f"Found {len(files_to_process)} files to ingest in {data_dir}/")

        all_chunks = chunk_files(files_to_process, max_chunk_size)
        print(f"\nGenerated {len(all_chunks)} chunks. Building BM25 index...")

        tokenizer = CodeTokenizer()
        indexer = BM25Indexer(tokenizer=tokenizer)
        indexer.build_index(all_chunks)

        try:
            processed_path.mkdir(parents=True, exist_ok=True)
            save_file = processed_path / "index.json"
            indexer.save(str(save_file))
            emb_path = embeddings_path(str(save_file))
            if semantic:
                semantic_indexer = SemanticIndexer()
                semantic_indexer.build_index(indexer.chunks)
                semantic_indexer.save(str(emb_path))
                print(f"Semantic index saved to {emb_path}")
            elif emb_path.exists():
                emb_path.unlink()

            manifest_path = processed_path / "manifest.json"
            if incremental:
                saved_manifest = save_initial_manifest(
                    file_paths=files_to_process,
                    chunks=indexer.chunks,
                    data_dir=data_dir,
                    max_chunk_size=max_chunk_size,
                    semantic=semantic,
                    save_dir=processed_path,
                )
                print(f"Incremental manifest saved to {saved_manifest}")
            elif manifest_path.exists():
                manifest_path.unlink()
        except Exception as e:
            print(f"Error saving index: {e}")
            return

        print(
            f"Ingestion complete! Indexed {indexer.total_chunks} "
            f"chunks under {save_dir}/"
        )

    def update_index(
        self,
        save_dir: str = "data/processed",
    ) -> None:
        """
        Incrementally update an existing index using the last saved config
        in manifest.json (added, modified, and deleted files only).
        """
        run_incremental_update(
            save_dir=save_dir,
            chunk_files_fn=chunk_files,
        )

    def search(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed/index.json",
        mode: str = "lexical",
        alpha: float = 0.7,
    ) -> None:
        """
        Return the top-k sources for a single query and print them.
        """
        query_str = str(query) if query is not None else ""
        if not query_str.strip():
            print("Error: Query cannot be empty.")
            return

        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            print("Error: --k must be a non-negative integer.")
            return

        if k == 0:
            print("No relevant sources found.")
            return

        if not is_valid_alpha(alpha):
            print("Error: --alpha must be a number between 0.0 and 1.0.")
            return

        if not Path(index_path).is_file():
            print(
                f"Error: Index file not found at {index_path}. "
                "Please run 'index' first."
            )
            return

        try:
            retriever = build_retriever(index_path, mode)
        except Exception as e:
            print(f"Error initializing search components: {e}")
            return

        top_chunks = retriever.search(query=query_str, top_k=k,
                                      mode=mode, alpha=float(alpha))

        if not top_chunks:
            print("No relevant sources found.")
            return

        for chunk in top_chunks:
            print(
                f"{chunk.file_path} [{chunk.first_character_index}"
                f":{chunk.last_character_index}]"
            )

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "",
        index_path: str = "data/processed/index.json",
        mode: str = "lexical",
        alpha: float = 0.7,
    ) -> None:
        """
        Run search over a whole dataset and write a StudentSearchResults JSON.
        """
        if not save_directory:
            print("Error: --save_directory is strictly required.")
            return

        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            print("Error: --k must be a non-negative integer.")
            return

        if not is_valid_alpha(alpha):
            print("Error: --alpha must be a number between 0.0 and 1.0.")
            return

        dataset_file = Path(dataset_path)

        if not dataset_file.is_file():
            print(f"Error: Dataset file not found at {dataset_path}")
            return
        if not Path(index_path).is_file():
            print(
                f"Error: Index file not found at {index_path}. "
                "Run 'index' first."
            )
            return

        try:
            retriever = build_retriever(index_path, mode)
        except Exception as e:
            print(f"Error initializing search components: {e}")
            return

        try:
            with open(dataset_file, 'r', encoding='utf-8') as f:
                json_content = f.read()
            dataset = RagDataset.model_validate_json(json_content)
            questions = dataset.rag_questions
        except Exception as e:
            print(f"Error parsing dataset JSON: {e}")
            return

        print(f"Loaded {len(questions)} questions. Starting batch search...")
        all_results: List[MinimalSearchResults] = []

        for q_data in tqdm(questions, desc="Searching dataset"):
            question_id = q_data.question_id
            question_text = q_data.question

            if (
                not isinstance(question_text, str)
                or not question_text.strip()
                or k <= 0
            ):
                top_chunks: List[DocumentChunk] = []
            else:
                top_chunks = retriever.search(query=question_text, top_k=k,
                                              mode=mode, alpha=float(alpha))

            sources: List[MinimalSource] = [
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
                for chunk in top_chunks
            ]

            all_results.append(
                MinimalSearchResults(
                    question_id=question_id,
                    question=question_text,
                    retrieved_sources=sources,
                )
            )

        final_output = StudentSearchResults(
            search_results=all_results,
            k=k,
        )

        try:
            out_dir = Path(save_directory)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / dataset_file.name
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(final_output.model_dump(mode='json'), f, indent=2)
            print(f"Saved student_search_results to {out_file}")
        except Exception as e:
            print(f"Error saving output file: {e}")

    def answer(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed/index.json",
        mode: str = "lexical",
        alpha: float = 0.7,
    ) -> None:
        """
        Answer a single query using the retrieved context and print it.
        """
        query_str = str(query) if query is not None else ""
        if not query_str.strip():
            print("Error: Query cannot be empty.")
            return

        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            print("Error: --k must be a non-negative integer.")
            return

        if k == 0:
            print(
                "I cannot answer based on the provided context. "
                "(No sources requested)"
            )
            return

        if not is_valid_alpha(alpha):
            print("Error: --alpha must be a number between 0.0 and 1.0.")
            return

        if not Path(index_path).is_file():
            print(
                f"Error: Index file not found at {index_path}. "
                "Run 'index' first."
            )
            return

        # 1. Retrieval stage
        try:
            retriever = build_retriever(index_path, mode)
        except Exception as e:
            print(f"Error initializing search components: {e}")
            return

        top_chunks = retriever.search(query=query_str, top_k=k,
                                      mode=mode, alpha=float(alpha))

        if not top_chunks:
            print(
                "I cannot answer based on the provided context. "
                "(No sources found)"
            )
            return

        # 2. Generation stage
        print("Initializing LLMEngine and PromptBuilder...")
        try:
            llm_engine = LLMEngine(model_name="Qwen/Qwen3-0.6B")
            prompt_builder = PromptBuilder()
            prompt = prompt_builder.build_prompt(query_str, top_chunks)
            answer_text = llm_engine.generate_answer(
                prompt,
                system_prompt=prompt_builder.system_prompt,
            )
        except Exception as e:
            print(f"Error during answer generation: {e}")
            return

        # 3. Terminal display
        print("\n" + "=" * 50)
        print(f"QUESTION: {query_str}")
        print("=" * 50)
        print("RETRIEVED SOURCES:")
        for chunk in top_chunks:
            print(
                f"- {chunk.file_path} [{chunk.first_character_index}:"
                f"{chunk.last_character_index}]"
            )
        print("\n" + "-" * 50)
        print(f"ANSWER (Qwen3-0.6B):\n{answer_text}")
        print("-" * 50 + "\n")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "",
    ) -> None:
        """
        Generate answers for a dataset using previously retrieved sources.
        """
        if not save_directory:
            print("Error: --save_directory is strictly required.")
            return

        results_file = Path(student_search_results_path)

        if not results_file.is_file():
            print(
                f"Error: Search results file not found at "
                f"{student_search_results_path}"
            )
            return

        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                content = f.read()
            student_results = StudentSearchResults.model_validate_json(content)
        except Exception as e:
            print(f"Error parsing search results: {e}")
            return

        print("Initializing LLMEngine and PromptBuilder...")
        try:
            llm_engine = LLMEngine(model_name="Qwen/Qwen3-0.6B")
            prompt_builder = PromptBuilder()
        except Exception as e:
            print(f"Error initializing LLM: {e}")
            return

        all_answers: List[MinimalAnswer] = []

        for result in tqdm(
            student_results.search_results,
            desc="Generating answers",
        ):
            hydrated_chunks: List[DocumentChunk] = []
            for source in result.retrieved_sources:
                try:
                    with open(
                        source.file_path, 'r', encoding='utf-8'
                    ) as src_file:
                        raw_text = src_file.read()

                    start_idx = source.first_character_index
                    end_idx = source.last_character_index
                    if 0 <= start_idx < end_idx <= len(raw_text):
                        chunk_content = raw_text[start_idx:end_idx]
                        if chunk_content.strip():
                            hydrated_chunks.append(
                                DocumentChunk(
                                    file_path=source.file_path,
                                    content=chunk_content,
                                    first_character_index=start_idx,
                                    last_character_index=end_idx,
                                )
                            )
                except Exception:
                    continue

            if not hydrated_chunks:
                answer_text = "I cannot answer based on the provided context."
            else:
                try:
                    prompt = prompt_builder.build_prompt(
                        result.question,
                        hydrated_chunks,
                    )
                    answer_text = llm_engine.generate_answer(
                        prompt,
                        system_prompt=prompt_builder.system_prompt,
                    )
                except Exception as e:
                    print(
                        f"[ERROR] Generation failed for "
                        f"{result.question_id}: {e}"
                    )
                    answer_text = (
                        "I cannot answer based on the provided context."
                    )

            all_answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer_text,
                )
            )

        final_output = StudentSearchResultsAndAnswer(
            search_results=all_answers,
            k=student_results.k
        )

        try:
            out_dir = Path(save_directory)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / results_file.name
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(final_output.model_dump(mode='json'), f, indent=2)
            print(f"Saved student_search_results_and_answer to {out_file}")
        except Exception as e:
            print(f"Error saving output file: {e}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k: Optional[int] = None,
        max_context_length: int = 2000,
    ) -> None:
        """Evaluate student search results against a ground-truth dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to ground-truth AnsweredQuestions JSON.
            k: Optional cutoff override. If omitted, evaluates standard
                cutoffs up to the k value stored in the results file.
            max_context_length: Maximum allowed character length per source.
        """
        if (
            not isinstance(max_context_length, int)
            or isinstance(max_context_length, bool)
            or max_context_length <= 0
        ):
            print("Error: --max_context_length must be a positive integer.")
            return

        results_file = Path(student_search_results_path)
        dataset_file = Path(dataset_path)

        if not results_file.is_file():
            print(
                f"Error: Search results file not found: "
                f"{student_search_results_path}"
            )
            return

        if not dataset_file.is_file():
            print(f"Error: Dataset file not found: {dataset_path}")
            return

        try:
            with open(results_file, "r", encoding="utf-8") as f:
                student_results = StudentSearchResults.model_validate_json(
                    f.read())
        except Exception as e:
            print(f"Error parsing student search results JSON: {e}")
            return

        try:
            with open(dataset_file, "r", encoding="utf-8") as f:
                dataset = RagDataset.model_validate_json(f.read())
        except Exception as e:
            print(f"Error parsing dataset JSON: {e}")
            return

        violations = validate_context_lengths(
            student_results,
            max_context_length=max_context_length,
        )
        is_valid = violations == 0
        print(f"Student data is valid: {is_valid}")
        if not is_valid:
            print(
                f"Warning: {violations} source(s) exceed "
                f"{max_context_length} characters or have invalid bounds."
            )

        k_values: Optional[List[int]] = None
        if k is not None:
            if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
                print("Error: --k must be a positive integer.")
                return
            k_values = [c for c in (1, 3, 5, 10) if c <= k]
            if k not in k_values:
                k_values.append(k)

        recalls = evaluate_search_results(
            student_results=student_results,
            dataset=dataset,
            k_values=k_values,
        )

        if not recalls:
            print(
                "Error: No AnsweredQuestion entries found in dataset "
                "or k is 0."
            )
            return

        print("Evaluation Results")
        print("=" * 40)
        for cutoff, score in recalls.items():
            print(f"Recall@{cutoff}: {score:.3f} ({score * 100:.1f}%)")
