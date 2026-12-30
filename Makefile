SRC_DIR := src
MAIN_FILE := $(SRC_DIR)/__main__.py


# Overridable pipeline parameters
MAX_CHUNK_SIZE ?= 2000
K ?= 10
QUERY ?= How to configure the OpenAI server?
DOCS_UNANSWERED := data/datasets/UnansweredQuestions/dataset_docs_public.json
CODE_UNANSWERED := data/datasets/UnansweredQuestions/dataset_code_public.json
DOCS_ANSWERED := data/datasets/AnsweredQuestions/dataset_docs_public.json
CODE_ANSWERED := data/datasets/AnsweredQuestions/dataset_code_public.json
SEARCH_OUT := data/output/search_results/UnansweredQuestions
ANSWER_OUT := data/output/search_results_and_answer/UnansweredQuestions
SEARCH_SEMANTIC_OUT := data/output/search_results_semantic/UnansweredQuestions
ALPHA ?= 0.7
SEARCH_HYBRID_OUT := data/output/search_results_hybrid/UnansweredQuestions


all: run

install:
	uv sync

run: install
	uv run python -m src

debug: install
	uv run python -m pdb -m src

lint: install
	uv run flake8 $(SRC_DIR)/
	uv run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs $(SRC_DIR)/

lint-strict: install
	uv run flake8 $(SRC_DIR)/
	uv run mypy --strict $(SRC_DIR)/

test: install
	uv run python -m unittest discover -s tests -t .

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf .venv
	rm -rf data/output

re: fclean all


# ####################### RAG pipeline shortcuts #######################

index: install
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

search: install
	uv run python -m src search "$(QUERY)" --k $(K)

answer: install
	uv run python -m src answer "$(QUERY)" --k $(K)

search-datasets: install
	uv run python -m src search_dataset --dataset_path $(DOCS_UNANSWERED) --k $(K) --save_directory $(SEARCH_OUT)
	uv run python -m src search_dataset --dataset_path $(CODE_UNANSWERED) --k $(K) --save_directory $(SEARCH_OUT)

evaluate: install
	uv run python -m src evaluate --student_search_results_path $(SEARCH_OUT)/dataset_docs_public.json --dataset_path $(DOCS_ANSWERED)
	uv run python -m src evaluate --student_search_results_path $(SEARCH_OUT)/dataset_code_public.json --dataset_path $(CODE_ANSWERED)

moulinette:
	./moulinette evaluate_student_search_results $(SEARCH_OUT)/dataset_docs_public.json $(DOCS_ANSWERED) --k $(K) --max_context_length $(MAX_CHUNK_SIZE)
	./moulinette evaluate_student_search_results $(SEARCH_OUT)/dataset_code_public.json $(CODE_ANSWERED) --k $(K) --max_context_length $(MAX_CHUNK_SIZE)

pipeline: index search-datasets evaluate


# ####################### Bonus 1: Semantic search #######################

index-semantic: install
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --semantic

search-semantic: install
	uv run python -m src search "$(QUERY)" --k $(K) --mode semantic

answer-semantic: install
	uv run python -m src answer "$(QUERY)" --k $(K) --mode semantic

search-datasets-semantic: install
	uv run python -m src search_dataset --dataset_path $(DOCS_UNANSWERED) --k $(K) --save_directory $(SEARCH_SEMANTIC_OUT) --mode semantic
	uv run python -m src search_dataset --dataset_path $(CODE_UNANSWERED) --k $(K) --save_directory $(SEARCH_SEMANTIC_OUT) --mode semantic

evaluate-semantic: install
	uv run python -m src evaluate --student_search_results_path $(SEARCH_SEMANTIC_OUT)/dataset_docs_public.json --dataset_path $(DOCS_ANSWERED)
	uv run python -m src evaluate --student_search_results_path $(SEARCH_SEMANTIC_OUT)/dataset_code_public.json --dataset_path $(CODE_ANSWERED)

pipeline-semantic: index-semantic search-datasets-semantic evaluate-semantic


# ####################### Bonus 2: Hybrid search #######################

search-hybrid: install
	uv run python -m src search "$(QUERY)" --k $(K) --mode hybrid --alpha $(ALPHA)

answer-hybrid: install
	uv run python -m src answer "$(QUERY)" --k $(K) --mode hybrid --alpha $(ALPHA)

search-datasets-hybrid: install
	uv run python -m src search_dataset --dataset_path $(DOCS_UNANSWERED) --k $(K) --save_directory $(SEARCH_HYBRID_OUT) --mode hybrid --alpha $(ALPHA)
	uv run python -m src search_dataset --dataset_path $(CODE_UNANSWERED) --k $(K) --save_directory $(SEARCH_HYBRID_OUT) --mode hybrid --alpha $(ALPHA)

evaluate-hybrid: install
	uv run python -m src evaluate --student_search_results_path $(SEARCH_HYBRID_OUT)/dataset_docs_public.json --dataset_path $(DOCS_ANSWERED)
	uv run python -m src evaluate --student_search_results_path $(SEARCH_HYBRID_OUT)/dataset_code_public.json --dataset_path $(CODE_ANSWERED)

pipeline-hybrid: index-semantic search-datasets-hybrid evaluate-hybrid


# ####################### Bonus 3: Incremental indexing #######################

index-incremental: install
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --incremental

index-semantic-incremental: install
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --semantic --incremental

update-index: install
	uv run python -m src update_index


.PHONY: all install run debug lint lint-strict test clean fclean re \
		index search answer search-datasets evaluate moulinette pipeline \
		index-semantic search-semantic answer-semantic search-datasets-semantic evaluate-semantic pipeline-semantic \
		search-hybrid answer-hybrid search-datasets-hybrid evaluate-hybrid pipeline-hybrid \
		index-incremental index-semantic-incremental update-index