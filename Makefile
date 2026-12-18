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

# --- RAG pipeline shortcuts ---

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

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf .venv
	rm -rf data/output

re: fclean all

.PHONY: all install run debug lint lint-strict test index search answer search-datasets evaluate moulinette pipeline clean fclean re