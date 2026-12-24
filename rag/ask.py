
import argparse

from rag.models import get_chat_model
from rag.store import get_retriever
from rag.chains import answer


def main():
    parser = argparse.ArgumentParser(
        description="Ask a question using RAG"
    )

    parser.add_argument(
        "question",
        help="The question user asked"
    )

    args = parser.parse_args()

    try:
        # Initialize dependencies
        model = get_chat_model()
        retriever = get_retriever()

        # Execute RAG pipeline
        response, docs, rewritten_question = answer(
            question=args.question,
            model=model,
            retriever=retriever
        )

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


if __name__ == "__main__":
    main()
