# RAG Chatbot System

A complete Retrieval-Augmented Generation (RAG) chatbot system that allows users to upload PDF documents, automatically chunks and indexes them using ChromaDB with OpenAI embeddings, and answers questions using GPT-4o-mini with retrieved context.

## Features

✅ **PDF Upload & Processing** — Upload PDF files and automatically extract and chunk text  
✅ **Vector Embeddings** — Uses OpenAI's `text-embedding-3-small` for high-quality embeddings  
✅ **Persistent Vector Database** — ChromaDB for efficient similarity search and storage  
✅ **RAG Pipeline** — Retrieves relevant context and uses GPT-4o-mini to answer questions  
✅ **Source Citation** — Shows which documents and pages were used to generate answers  
✅ **Modern Web UI** — Clean, responsive single-page application for uploading and chatting  
✅ **REST API** — Complete FastAPI backend with full API documentation  

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│                    (HTML/CSS/Vanilla JS)                    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                         │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │   /upload        │  │   /chat          │                 │
│  │   /documents     │  │                  │                 │
│  │   /delete        │  │                  │                 │
│  └──────────────────┘  └──────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
         ↓                          ↓
    ┌────────────┐            ┌──────────────┐
    │ PDF Parser │            │  RAG Service │
    │ + Chunker  │            │ + OpenAI API │
    └────────────┘            └──────────────┘
         ↓                          ↓
    ┌─────────────────────────────────────┐
    │      ChromaDB Vector Store          │
    │  (text-embedding-3-small embeddings)│
    └─────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python 3.9+
- OpenAI API key (get one at https://platform.openai.com/api-keys)

### Setup

1. **Clone the repository:**
   ```bash
   cd ai-rag-chatbot
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-actual-key-here
   ```

5. **Run the application:**
   ```bash
   uvicorn main:app --reload
   ```

   The app will be available at `http://localhost:8000`

## Usage

### Web Interface

1. **Open your browser** → http://localhost:8000
2. **Upload PDFs** using the left panel
3. **Ask questions** about your documents in the chat panel
4. **View sources** to see which documents were used for each answer

### API Endpoints

#### Upload Document
```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "file=@document.pdf"
```

Response:
```json
{
  "doc_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "document.pdf",
  "chunks_created": 42,
  "message": "Successfully processed document.pdf with 42 chunks"
}
```

#### List Documents
```bash
curl "http://localhost:8000/api/documents"
```

Response:
```json
[
  {
    "doc_id": "550e8400-e29b-41d4-a716-446655440000",
    "filename": "document.pdf",
    "chunk_count": 42
  }
]
```

#### Ask a Question
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?",
    "top_k": 5
  }'
```

Response:
```json
{
  "answer": "The document discusses ...",
  "sources": [
    {
      "doc_id": "550e8400-e29b-41d4-a716-446655440000",
      "filename": "document.pdf",
      "page": 1,
      "chunk_index": 0,
      "score": 0.92,
      "content": "..."
    }
  ],
  "context_used": 1
}
```

#### Delete Document
```bash
curl -X DELETE "http://localhost:8000/api/documents/{doc_id}"
```

## Project Structure

```
ai-rag-chatbot/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .env.example                 # Example environment variables
│
├── main.py                      # FastAPI application entry point
├── config.py                    # Configuration from environment
│
├── api/
│   └── routes/
│       ├── documents.py         # Document upload/list/delete endpoints
│       └── chat.py              # Question answering endpoint
│
├── services/
│   ├── pdf_processor.py         # PDF parsing and chunking
│   ├── vector_store.py          # ChromaDB wrapper for storage/retrieval
│   └── rag_service.py           # RAG pipeline with OpenAI integration
│
├── models/
│   └── schemas.py               # Pydantic models for API requests/responses
│
├── static/
│   └── index.html               # Web UI for the chatbot
│
├── uploads/                     # Temporary storage for uploaded PDFs
│
└── chroma_db/                   # ChromaDB persistent storage (auto-created)
```

## Configuration

Edit `.env` to customize:

```env
# OpenAI API configuration
OPENAI_API_KEY=sk-your-key

# ChromaDB settings
CHROMA_PERSIST_DIR=./chroma_db              # Where to store embeddings
CHROMA_COLLECTION_NAME=documents             # Vector collection name

# Text chunking settings
CHUNK_SIZE=1000                              # Characters per chunk
CHUNK_OVERLAP=200                            # Overlap between chunks

# RAG settings
TOP_K_RESULTS=5                              # Default number of chunks to retrieve
```

## How It Works

### 1. Document Upload & Chunking
- User uploads a PDF file via the web interface
- System extracts text from PDF using `pdfplumber`
- Text is split into overlapping chunks (1000 chars, 200 overlap)
- Each chunk includes metadata (filename, page number, chunk index)

### 2. Embedding & Indexing
- Chunks are sent to OpenAI API for embedding using `text-embedding-3-small`
- Embeddings and metadata are stored in ChromaDB
- ChromaDB maintains a local persistent database

### 3. Question Answering
- User submits a question
- Question is embedded using the same embedding model
- ChromaDB finds the top-5 most similar chunks using cosine similarity
- Retrieved chunks are concatenated to form context
- Context + question is sent to GPT-4o-mini
- GPT-4o-mini generates an answer based only on provided context
- System returns answer with source citations

## Example Usage

### Python Example

```python
import requests

# Upload a PDF
with open('document.pdf', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/documents/upload',
        files={'file': f}
    )
    doc = response.json()
    print(f"Uploaded: {doc['filename']} with {doc['chunks_created']} chunks")

# Ask a question
response = requests.post(
    'http://localhost:8000/api/chat',
    json={
        'question': 'What are the key findings?',
        'top_k': 5
    }
)
result = response.json()
print(f"Answer: {result['answer']}")
print(f"Used {result['context_used']} context chunks")
for source in result['sources']:
    print(f"  - {source['filename']} (Page {source['page']}, Score: {source['score']:.2f})")
```

### JavaScript/Fetch Example

```javascript
// Upload a file
const formData = new FormData();
formData.append('file', fileInput.files[0]);

const uploadResponse = await fetch('/api/documents/upload', {
    method: 'POST',
    body: formData
});
const uploadResult = await uploadResponse.json();
console.log(`Uploaded: ${uploadResult.filename}`);

// Ask a question
const chatResponse = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
        question: 'What is the main topic?',
        top_k: 5
    })
});
const chatResult = await chatResponse.json();
console.log(chatResult.answer);
chatResult.sources.forEach(source => {
    console.log(`📄 ${source.filename} (Page ${source.page})`);
});
```

## Performance Considerations

- **Chunk Size**: Larger chunks (1000 chars) provide more context but may include less relevant information. Adjust based on your use case.
- **Top-K Results**: Retrieving more chunks increases context but also computation cost. Default is 5.
- **Embeddings**: `text-embedding-3-small` is fast and cost-effective. For better quality, use `text-embedding-3-large`.
- **ChromaDB**: Uses in-memory caching for faster queries. Persistent storage is on disk.

## Troubleshooting

### "OPENAI_API_KEY not found"
Make sure you've created a `.env` file and added your actual OpenAI API key.

### "No documents indexed to answer your question"
You need to upload at least one PDF first. Use the web interface or the upload API endpoint.

### "Error processing PDF"
- Ensure the file is a valid PDF
- Check that the PDF contains text (not just scanned images without OCR)
- Try a smaller PDF file first

### Port 8000 already in use
Run on a different port:
```bash
uvicorn main:app --port 8001 --reload
```

## Advanced Topics

### Using a Different LLM Model
Edit `services/rag_service.py` and change the model:
```python
response = self.client.chat.completions.create(
    model="gpt-4",  # or "gpt-3.5-turbo", etc.
    ...
)
```

### Custom Chunking Strategy
Edit `services/pdf_processor.py` to modify chunking parameters or use different separators.

### Different Embedding Model
Edit `services/vector_store.py`:
```python
self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
    api_key=settings.openai_api_key,
    model_name="text-embedding-3-large",  # Use large for better quality
)
```

## API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Dependencies

- **FastAPI** — Modern web framework for building APIs
- **Uvicorn** — ASGI server for running FastAPI
- **pdfplumber** — PDF text extraction with layout understanding
- **langchain-text-splitters** — Text chunking with RecursiveCharacterTextSplitter
- **chromadb** — Vector database for embeddings storage and retrieval
- **openai** — Official OpenAI Python client
- **pydantic-settings** — Environment variable configuration

## License

This project is provided as-is for educational and commercial use.

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the API documentation at `/docs`
3. Check OpenAI API status at https://status.openai.com

## Next Steps

- Deploy to production using Docker
- Add authentication/user management
- Implement multi-user document management
- Add support for other file formats (DOCX, TXT, etc.)
- Implement semantic search filters
- Add conversation memory/chat history
- Use local embeddings (e.g., BAAI/bge-small-en-v1.5) instead of OpenAI
