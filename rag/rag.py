from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from pathlib import Path

root = Path(__file__).resolve().parents[2]

chroma_path = root / "chroma_db"

model = init_chat_model("ollama:qwen3.5:4b")

embedding = OllamaEmbeddings(
    model="nomic-embed-text:latest",
    base_url="http://localhost:11434"
)

store = Chroma(
    collection_name="vector_search",
    embedding_function=embedding,
    persist_directory=chroma_path
)

def get_retriever(k: int = 4):
    return store.as_retriever(search_kwargs={"k": k})

def format_docs(docs):
    return "\n\n".join(f"[page {d.metadata['page']}] {d.page_content}" for d in docs)

retriever = get_retriever(4)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the context below. "
     "If the answer is not in the context, say \"I don't know.\"\n\n"
     "Context: \n{context}"),
    ("human", "{question}")
])

context = {
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
}

chain = context | prompt

result = chain.invoke({"question": "what this book is about"})

print(result.to_messages())
