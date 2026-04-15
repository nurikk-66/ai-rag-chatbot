"""PDF processing service for text extraction and chunking."""
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from uuid import uuid4
from config import settings


def extract_text_from_pdf(file_path: str) -> List[dict]:
    """
    Extract text from a PDF file with page information.

    Args:
        file_path: Path to the PDF file

    Returns:
        List of dicts with 'page_num' and 'text' keys
    """
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                pages.append({"page_num": page_num, "text": text})
    return pages


def chunk_document(pages: List[dict], doc_id: str, filename: str) -> List[dict]:
    """
    Split document pages into chunks with metadata.

    Args:
        pages: List of dicts with 'page_num' and 'text' keys
        doc_id: Unique document identifier
        filename: Original filename for metadata

    Returns:
        List of chunk dicts with metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    chunk_index = 0

    for page_info in pages:
        page_num = page_info["page_num"]
        text = page_info["text"]

        page_chunks = splitter.split_text(text)
        for chunk_text in page_chunks:
            chunks.append({
                "id": str(uuid4()),
                "doc_id": doc_id,
                "filename": filename,
                "page": page_num,
                "chunk_index": chunk_index,
                "content": chunk_text,
            })
            chunk_index += 1

    return chunks
