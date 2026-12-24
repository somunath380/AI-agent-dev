
import os
import re
from dotenv import load_dotenv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

# Model config

# Provider selection
CHAT_PROVIDER = os.getenv("CHAT_PROVIDER", "ollama").lower()
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()

OLLAMA_CHAT_MODEL = os.getenv(
    "OLLAMA_CHAT_MODEL",
    "qwen3.5:4b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "nomic-embed-text:latest"
)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_CHAT_MODEL = os.getenv(
    "GOOGLE_CHAT_MODEL",
    "gemini-3.5-flash-lite"
)

GOOGLE_EMBEDDING_MODEL = os.getenv(
    "GOOGLE_EMBEDDING_MODEL",
    "gemini-embedding-001"
)

# Chroma configuration

CHROMA_PATH = Path(
    os.getenv("CHROMA_PATH", str(ROOT_DIR / "chroma_db"))
)

# Automatically generate collection name from embedding provider and model
embedding_model = (
    OLLAMA_EMBEDDING_MODEL
    if EMBEDDING_PROVIDER == "ollama"
    else GOOGLE_EMBEDDING_MODEL
)

collection_default = re.sub(
    r"[^a-zA-Z0-9_-]",
    "_",
    f"book_{EMBEDDING_PROVIDER}_{embedding_model}"
).lower()

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    collection_default
)

# Retrieval configuration
RETRIEVER_K = int(
    os.getenv("RETRIEVER_K", "4")
)
