"""Chat and question-answering endpoints."""
from fastapi import APIRouter

from models.schemas import ChatRequest, ChatResponse
from services.rag_service import RAGService

router = APIRouter(prefix="/api/chat", tags=["chat"])

rag_service = RAGService()


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Ask a question about the indexed documents.

    Args:
        request: ChatRequest with question and optional top_k

    Returns:
        ChatResponse with answer and sources
    """
    result = rag_service.answer(request.question, top_k=request.top_k)

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        context_used=result["context_used"],
    )
