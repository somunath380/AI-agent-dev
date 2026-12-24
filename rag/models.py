
from langchain.chat_models import init_chat_model
from langchain_ollama import OllamaEmbeddings


from rag.config import (
    CHAT_PROVIDER,
    EMBEDDING_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    GOOGLE_CHAT_MODEL,
    GOOGLE_EMBEDDING_MODEL
)


def get_chat_model():
    print(f"\nchat provider: {CHAT_PROVIDER}\n")
    if CHAT_PROVIDER == "ollama":
        return init_chat_model(
            f"ollama:{OLLAMA_CHAT_MODEL}",
            base_url=OLLAMA_BASE_URL
        )
    elif CHAT_PROVIDER == "google":
        return init_chat_model(
            f"google_genai:{GOOGLE_CHAT_MODEL}",
            api_key=GOOGLE_API_KEY
        )
    else:
        raise ValueError(f"Unsupported provider: {CHAT_PROVIDER}")

def get_embeddings():
    print(f"\nembedding provider: {EMBEDDING_PROVIDER}\n")
    if EMBEDDING_PROVIDER == "ollama":
        return OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )
    elif EMBEDDING_PROVIDER == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=GOOGLE_EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY
        )
    else:
        raise ValueError(f"Unsupported provider: {EMBEDDING_PROVIDER}")