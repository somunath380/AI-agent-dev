
from langchain_chroma import Chroma

from rag.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    RETRIEVER_K
)

from rag.models import get_embeddings


def get_store():
    embedding = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=str(CHROMA_PATH)
    )


def get_retriever(k: int = RETRIEVER_K):
    store = get_store()

    return store.as_retriever(
        search_kwargs={"k": k}
    )
