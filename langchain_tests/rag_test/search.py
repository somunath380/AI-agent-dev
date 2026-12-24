import argparse
from store import store

def main():
    parser = argparse.ArgumentParser(description="enter question")
    parser.add_argument("question", help="enter question")
    args = parser.parse_args()
    question: str = args.question or ""
    if not question.strip():
        parser.error("enter question")

    results = store.similarity_search_with_score(
        query=question,
        k=4
    )
    for doc, distance in results:
        print(f"distance-{distance}, page number-{doc.metadata['page']}, content-{doc.page_content[:500]}\n\n")

if __name__ == "__main__":
    main()