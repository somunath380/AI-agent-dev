import os
from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

# model config

# Provider selection
CHAT_PROVIDER = os.getenv("CHAT_PROVIDER", "google").lower()
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()

OLLAMA_CHAT_MODEL = os.getenv(
    "OLLAMA_CHAT_MODEL",
    "qwen3.5:4b"
)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

OLLAMA_EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "nomic-embed-text:latest"
)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_CHAT_MODEL = os.getenv(
    "GOOGLE_CHAT_MODEL",
    "gemini-2.5-flash"
)

GOOGLE_EMBEDDING_MODEL = os.getenv(
    "GOOGLE_EMBEDDING_MODEL",
    "gemini-embedding-001"
)


# Chroma configuration
CHROMA_PATH = Path(
    os.getenv("CHROMA_PATH", str(ROOT_DIR / "chroma_db"))
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "vector_search"
)

# Retrieval configuration
RETRIEVER_K = int(
    os.getenv("RETRIEVER_K", "4")
)
