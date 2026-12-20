from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from pathlib import Path
# from dotenv import load_dotenv

# load_dotenv(override=True)

root = Path(__file__).resolve().parents[2]

CHROMA_PATH = root / "chroma_db"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest",
    base_url="http://localhost:11434"
)

store = Chroma(
    collection_name="vector_search",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_PATH)
)

def get_retriever(k: int = 4):
    retriever = store.as_retriever(search_kwargs={"k": k})
    return retriever
