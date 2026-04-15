"""Document upload and management endpoints."""
from fastapi import APIRouter, File, UploadFile, HTTPException
from typing import List
from uuid import uuid4
import os
from pathlib import Path

from models.schemas import UploadResponse, DocumentInfo
from services.pdf_processor import extract_text_from_pdf, chunk_document
from services.vector_store import VectorStore

router = APIRouter(prefix="/api/documents", tags=["documents"])

# Create uploads directory if it doesn't exist
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

vector_store = VectorStore()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a PDF document.

    Args:
        file: PDF file to upload

    Returns:
        UploadResponse with document info and chunks created
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    try:
        # Generate unique document ID
        doc_id = str(uuid4())

        # Save uploaded file
        file_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # Extract text from PDF
        pages = extract_text_from_pdf(str(file_path))
        if not pages:
            raise HTTPException(status_code=400, detail="No text content found in PDF")

        # Chunk the document
        chunks = chunk_document(pages, doc_id, file.filename)

        # Add to vector store
        chunks_created = vector_store.add_documents(chunks)

        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            chunks_created=chunks_created,
            message=f"Successfully processed {file.filename} with {chunks_created} chunks",
        )

    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}",
        )


@router.get("", response_model=List[DocumentInfo])
async def list_documents():
    """
    List all indexed documents.

    Returns:
        List of DocumentInfo objects
    """
    docs = vector_store.list_documents()
    return docs


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """
    Delete a document and its chunks from the vector store.

    Args:
        doc_id: The document ID to delete

    Returns:
        Dict with deletion confirmation
    """
    deleted_count = vector_store.delete_document(doc_id)

    if deleted_count == 0:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    # Try to clean up uploaded file
    for file_path in UPLOAD_DIR.glob(f"{doc_id}_*"):
        try:
            file_path.unlink()
        except:
            pass

    return {
        "doc_id": doc_id,
        "chunks_deleted": deleted_count,
        "message": f"Deleted document {doc_id} and {deleted_count} chunks",
    }
