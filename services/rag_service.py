"""RAG service for answering questions using retrieved context."""
from openai import OpenAI
from typing import Dict, List, Any
from models.schemas import SourceDocument
from services.vector_store import VectorStore
from config import settings


class RAGService:
    """Service for Retrieval-Augmented Generation with OpenAI."""

    def __init__(self):
        """Initialize OpenAI client and vector store."""
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.vector_store = VectorStore()

    def answer(self, question: str, top_k: int = None) -> Dict[str, Any]:
        """
        Answer a question using retrieved context from indexed documents.

        Args:
            question: The user's question
            top_k: Number of context chunks to retrieve

        Returns:
            Dict with 'answer', 'sources', and 'context_used'
        """
        if top_k is None:
            top_k = settings.top_k_results

        # Retrieve relevant chunks
        retrieved = self.vector_store.query(question, top_k=top_k)

        if not retrieved:
            return {
                "answer": "I don't have any documents indexed to answer your question. Please upload a PDF first.",
                "sources": [],
                "context_used": 0,
            }

        # Build context from retrieved chunks
        context_parts = []
        for i, item in enumerate(retrieved, 1):
            source = f"[Source {i}: {item['filename']} - Page {item['page']}]"
            context_parts.append(f"{source}\n{item['content']}")

        context = "\n\n".join(context_parts)

        # Build system and user prompts
        system_prompt = """You are a helpful assistant that answers questions based solely on the provided document context.
If the answer cannot be found in the context, say so clearly.
Always cite which document and page you're referencing.
Be concise and accurate."""

        user_message = f"""Answer the following question using only the provided context.

Context:
{context}

Question: {question}"""

        # Call OpenAI API
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
            max_tokens=1000,
        )

        answer = response.choices[0].message.content

        # Format sources
        sources = [
            SourceDocument(
                doc_id=item["doc_id"],
                filename=item["filename"],
                page=item["page"],
                chunk_index=item["chunk_index"],
                score=item["score"],
                content=item["content"],
            )
            for item in retrieved
        ]

        return {
            "answer": answer,
            "sources": sources,
            "context_used": len(retrieved),
        }
