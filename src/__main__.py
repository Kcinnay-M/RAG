import fire  # type: ignore[import-untyped]
from src.CLIpipeline import RAGPipelineCLI


def main() -> None:
    """Launch the RAG pipeline CLI via Python Fire."""
    fire.Fire(RAGPipelineCLI)


if __name__ == "__main__":
    main()
