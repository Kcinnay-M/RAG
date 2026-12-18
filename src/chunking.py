import ast
import re
from abc import ABC, abstractmethod
from typing import List, Optional
from pydantic import BaseModel


class DocumentChunk(BaseModel):
    """
    Data model representing a chunk of text extracted from a source file.
    Validated by pydantic to ensure strict contract with the Retrieval stage.
    """
    file_path: str
    content: str
    first_character_index: int
    last_character_index: int


class BaseChunker(ABC):
    """
    Abstract base class for all chunking strategies.
    Enforces the maximum chunk size rule required by the context window.
    """
    def __init__(self, max_chunk_size: int = 2000,
                 chunk_overlap: int = 200) -> None:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive integer.")
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = max(
            0, min(chunk_overlap, max_chunk_size // 2)
        )

    @abstractmethod
    def chunk(self, text: str, file_path: str) -> List[DocumentChunk]:
        """
        Parses raw text and
        returns a list of DocumentChunks with absolute indices.
        """
        pass

    def _enforce_size_limit(self, text: str, file_path: str, start: int,
                            end: int, base_offset: int = 0
                            ) -> List[DocumentChunk]:
        """
        Splits text[start:end] into chunks of at most max_chunk_size,
        preferring newline boundaries and applying overlap between chunks.
        Adds base_offset when computing absolute character indices.
        """
        chunks: List[DocumentChunk] = []
        current_start = start

        while current_start < end:
            if end - current_start <= self.max_chunk_size:
                segment = text[current_start:end]
                if segment.strip():
                    chunks.append(DocumentChunk(
                        file_path=file_path,
                        content=segment,
                        first_character_index=base_offset + current_start,
                        last_character_index=base_offset + end
                    ))
                break

            theoretical_end = current_start + self.max_chunk_size
            window = text[current_start:theoretical_end]
            last_newline_idx = window.rfind('\n')

            if last_newline_idx != -1:
                current_end = current_start + last_newline_idx + 1
            else:
                current_end = theoretical_end

            segment = text[current_start:current_end]
            if segment.strip():
                chunks.append(DocumentChunk(
                    file_path=file_path,
                    content=segment,
                    first_character_index=base_offset + current_start,
                    last_character_index=base_offset + current_end
                ))

            chunk_len = current_end - current_start
            if chunk_len <= self.chunk_overlap:
                current_start = current_end
            else:
                current_start += chunk_len - self.chunk_overlap

        return chunks


class PythonChunker(BaseChunker):
    """
    AST-based chunker for Python files. Groups global scope items
    and isolates functions/classes to preserve semantic context.
    """

    def _build_offset_map(self, text: str) -> List[int]:
        """
        Maps line numbers (1-indexed) to absolute character indices.
        offset_map[line_number] gives the absolute start index of that line.
        """
        lines = text.splitlines(keepends=True)
        offset_map = [0, 0]
        current_length = 0

        for line in lines:
            current_length += len(line)
            offset_map.append(current_length)

        return offset_map

    def chunk(self, text: str, file_path: str) -> List[DocumentChunk]:
        """
        Main entry point. Parses the AST and chunks the document.
        Falls back to a hard-split if the AST parser encounters invalid syntax.
        """
        if not text.strip():
            return []

        try:
            tree = ast.parse(text)
        except SyntaxError:
            print(f"SyntaxError in {file_path}."
                  "Falling back to naive chunking.")
            return self._enforce_size_limit(text, file_path, 0, len(text))

        offset_map = self._build_offset_map(text)
        chunks: List[DocumentChunk] = []
        current_index = 0

        rich_node_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

        for node in tree.body:
            if isinstance(node, rich_node_types):
                if node.end_lineno is None or node.end_col_offset is None:
                    continue
                node_start = offset_map[node.lineno] + node.col_offset
                node_end = offset_map[node.end_lineno] + node.end_col_offset
                if current_index < node_start:
                    chunks.extend(self._enforce_size_limit(
                        text, file_path, current_index, node_start))

                chunks.extend(self._enforce_size_limit(
                    text, file_path, node_start, node_end))

                current_index = node_end

        if current_index < len(text):
            chunks.extend(self._enforce_size_limit(
                text, file_path, current_index, len(text)))

        return chunks


class MarkdownChunker(BaseChunker):
    """
    Hierarchical chunker for Markdown text.
    Recursively splits the document using progressively smaller structural
    delimiters to keep related content together under the max_chunk_size limit.
    """

    def __init__(self,
                 max_chunk_size: int = 2000,
                 chunk_overlap: int = 200,
                 separators: Optional[List[str]] = None,
                 ) -> None:
        super().__init__(
            max_chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.separators = (
            separators
            if separators is not None
            else ['\n# ', '\n## ', '\n### ', '\n\n', '\n']
        )

    def chunk(self, text: str, file_path: str) -> List[DocumentChunk]:
        """
        Entry point. Splits the document using the configured separators.
        """
        if not text.strip():
            return []

        return self._recursive_split(text, file_path, 0, self.separators)

    def _append_chunk(self, chunks: List[DocumentChunk], text: str,
                      file_path: str, start_index: int,
                      local_start: int, local_end: int) -> None:
        """Append a DocumentChunk only if the slice contains text."""
        segment = text[local_start:local_end]
        if segment.strip():
            chunks.append(DocumentChunk(
                file_path=file_path,
                content=segment,
                first_character_index=start_index + local_start,
                last_character_index=start_index + local_end,
            ))

    def _recursive_split(self, text: str, file_path: str, start_index: int,
                         separators: List[str]) -> List[DocumentChunk]:
        """
        Recursively divides text based on the current separator.
        Falls back to _enforce_size_limit if all separators are exhausted.
        """
        if len(text) <= self.max_chunk_size:
            if not text.strip():
                return []
            return [DocumentChunk(
                file_path=file_path,
                content=text,
                first_character_index=start_index,
                last_character_index=start_index + len(text)
            )]

        if not separators:
            return self._enforce_size_limit(
                text, file_path, 0, len(text), base_offset=start_index
            )

        current_separator = separators[0]
        next_separators = separators[1:]

        splits = self._find_split_indices(text, current_separator)
        if not splits:
            return self._recursive_split(
                text, file_path, start_index, next_separators
            )

        boundaries = [0] + splits + [len(text)]
        chunks: List[DocumentChunk] = []
        buffer_start: Optional[int] = None
        buffer_end = 0

        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]
            if seg_start >= seg_end:
                continue

            if seg_end - seg_start > self.max_chunk_size:
                if buffer_start is not None:
                    self._append_chunk(
                        chunks, text, file_path, start_index,
                        buffer_start, buffer_end
                    )
                    buffer_start = None
                chunks.extend(self._recursive_split(
                    text[seg_start:seg_end],
                    file_path,
                    start_index + seg_start,
                    next_separators,
                ))
            elif buffer_start is None:
                buffer_start = seg_start
                buffer_end = seg_end
            elif seg_end - buffer_start <= self.max_chunk_size:
                buffer_end = seg_end
            else:
                self._append_chunk(
                    chunks, text, file_path, start_index,
                    buffer_start, buffer_end
                )
                buffer_start = seg_start
                buffer_end = seg_end

        if buffer_start is not None:
            self._append_chunk(
                chunks, text, file_path, start_index,
                buffer_start, buffer_end
            )

        return chunks

    def _find_split_indices(self, text: str, separator: str) -> List[int]:
        """
        Finds the exact character indices where the text should be split,
        ensuring the separator remains attached to the following chunk.
        """
        pattern = re.compile(re.escape(separator))
        offset = 1 if separator.startswith('\n') else 0

        return [match.start() + offset for match in pattern.finditer(text)]
