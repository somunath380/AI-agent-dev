from langchain.messages import HumanMessage, AIMessage
from rag.models import get_chat_model
from rag.chains import rewrite_question


def main():
    model = get_chat_model()

    history = [
        HumanMessage("What is RAG?"),
        AIMessage("RAG stands for Retrieval Augmented Generation."),
        HumanMessage("What are the three ways to adapt a model?"),
        AIMessage("Prompt engineering, RAG and finetuning."),
        HumanMessage("How does vector search work in RAG?"),
        AIMessage("It retrieves relevant documents using embeddings.")
    ]

    questions = [
        "How does it work?",
        "What about the second one?",
        "What is semantic search?"
    ]

    for question in questions:
        rewritten = rewrite_question(question, history, model)

        print(f"\nOriginal:  {question}")
        print(f"Rewritten: {rewritten}")


if __name__ == "__main__":
    main()