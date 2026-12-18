from pydantic import BaseModel, Field
from typing import List
import uuid


class MinimalSource(BaseModel):
    """Source file path and 1D character span for a retrieved snippet."""
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Input question without ground-truth sources or reference answer."""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Ground-truth question enriched with expected sources and answer."""
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Collection of answered or unanswered RAG questions."""
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved source locations associated with a single question."""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results extended with the LLM-generated answer."""
    answer: str


class StudentSearchResults(BaseModel):
    """Batch retrieval output serialized by search_dataset."""
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch generation output serialized by answer_dataset."""
    search_results: List[MinimalAnswer]
    k: int
