"""Request and response schemas for the RAG chatbot API."""
from pydantic import BaseModel, Field
from typing import List


class SourceDocument(BaseModel):
    """A source document chunk used in RAG retrieval."""

    doc_id: str
    filename: str
    page: int
    chunk_index: int
    score: float = Field(description="Similarity score (0-1)")
    content: str


class ChatRequest(BaseModel):
    """Request to ask a question about indexed documents."""

    question: str = Field(description="The question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top results to retrieve")


class ChatResponse(BaseModel):
    """Response containing the answer and source documents."""

    answer: str
    sources: List[SourceDocument]
    context_used: int = Field(description="Number of context chunks used")


class DocumentInfo(BaseModel):
    """Metadata about an indexed document."""

    doc_id: str
    filename: str
    chunk_count: int


class UploadResponse(BaseModel):
    """Response after uploading and processing a PDF."""

    doc_id: str
    filename: str
    chunks_created: int
    message: str
