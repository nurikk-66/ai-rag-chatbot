"""Vector store service using ChromaDB for document storage and retrieval."""
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any
from config import settings


class VectorStore:
    """Wrapper around ChromaDB for document storage and retrieval."""

    def __init__(self):
        """Initialize ChromaDB client and collection."""
        # Create persistent client
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir
        )

        # Create embedding function using OpenAI
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=settings.openai_api_key,
            model_name="text-embedding-3-small",
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            embedding_function=self.embedding_function,
        )

    def add_documents(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of chunk dicts with 'id', 'content', and metadata

        Returns:
            Number of chunks added
        """
        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["content"] for chunk in chunks]
        metadatas = [
            {
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(self, text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query the vector store for similar documents.

        Args:
            text: Query text
            top_k: Number of top results to return

        Returns:
            List of result dicts with content and metadata
        """
        results = self.collection.query(
            query_texts=[text],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # Convert distances to similarity scores (1 - distance for cosine)
        scores = [1 - d for d in distances]

        retrieved = []
        for doc, metadata, score in zip(documents, metadatas, scores):
            retrieved.append({
                "content": doc,
                "doc_id": metadata["doc_id"],
                "filename": metadata["filename"],
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "score": score,
            })

        return retrieved

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all unique documents in the collection.

        Returns:
            List of document info dicts
        """
        # Get all data from collection
        all_data = self.collection.get(include=["metadatas"])

        if not all_data["metadatas"]:
            return []

        # Group by doc_id to count chunks
        doc_info = {}
        for metadata in all_data["metadatas"]:
            doc_id = metadata["doc_id"]
            if doc_id not in doc_info:
                doc_info[doc_id] = {
                    "doc_id": doc_id,
                    "filename": metadata["filename"],
                    "chunk_count": 0,
                }
            doc_info[doc_id]["chunk_count"] += 1

        return list(doc_info.values())

    def delete_document(self, doc_id: str) -> int:
        """
        Delete all chunks of a document.

        Args:
            doc_id: Document ID to delete

        Returns:
            Number of chunks deleted
        """
        # Get all IDs for this doc_id
        all_data = self.collection.get(
            where={"doc_id": {"$eq": doc_id}},
            include=[],
        )

        if not all_data["ids"]:
            return 0

        count = len(all_data["ids"])
        self.collection.delete(ids=all_data["ids"])
        return count
