from rag.models import get_chat_model
from rag.store import get_retriever
from rag.chains import answer
from langchain.messages import HumanMessage, AIMessage

def trim_history(history, max_messages):
    if max_messages <= 0:
        return []
    return history[-max_messages:]

def main(model, retriever):
    history = []
    # Prediction:
    # After asking "What is RAG?", the question
    # "What about its limitations?" should be rewritten as
    # "What are the limitations of RAG?"
    while True:
        try:
            question = input("ask me a question:\n").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                break
            # Execute RAG pipeline
            response, docs, rewritten_question = answer(
                question=question,
                model=model,
                retriever=retriever,
                history=history
            )
            # print standalone question
            print(f"\nsearching for: {rewritten_question}\n")
            # Print answer
            print("\nLLM ANSWER\n")
            print(response)

            # Print source pages
            if docs:
                pages = sorted({
                    doc.metadata.get("page", "unknown")
                    for doc in docs
                }, key=str)

                print("\nSOURCE PAGES\n")

                for page in pages:
                    print(f"Page: {page}")

        except Exception as exc:
            print(f"Error in RAG pipeline: {exc}")
            continue
        except (EOFError, KeyboardInterrupt):
            break
        history.extend(
            [
                HumanMessage(question),
                AIMessage(response)
            ]
        )
        history = trim_history(history, 6)


if __name__ == "__main__":
    # Initialize dependencies
    model = get_chat_model()
    retriever = get_retriever()
    main(model, retriever)
