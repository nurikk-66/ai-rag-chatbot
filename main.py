"""FastAPI application for RAG chatbot."""
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from api.routes import documents, chat

# Create FastAPI app
app = FastAPI(
    title="RAG Chatbot",
    description="A Retrieval-Augmented Generation chatbot using ChromaDB and OpenAI",
    version="1.0.0",
)

# Include routers
app.include_router(documents.router)
app.include_router(chat.router)

# Serve static files
static_dir = Path("static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def root():
    """Serve the main UI."""
    index_path = Path("static/index.html")
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "RAG Chatbot API. See /docs for API documentation."}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
