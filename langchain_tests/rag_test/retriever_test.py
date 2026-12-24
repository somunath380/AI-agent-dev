from store import get_retriever


TEST_CASES = [
    {
        "question": "what does RAG do?",
        "expected_pages": range(10, 13)
    },
    {
        "question": "tell me the writers name who wrote this book",
        "expected_pages": range(25, 28)
    },
    {
        "question": "what is on page 45?",
        "expected_pages": range(40, 43)
    },
    {
        "question": "how we can retrieve better information from vector stores?",
        "expected_pages": range(50, 55)
    },
    {
        "question": "what is the current weather status?",
        "expected_pages": None
    }
]


def get_page(doc):
    return doc.metadata.get("page")


def run_evaluation(k):

    retriever = get_retriever(k=k)

    hits = 0
    total = 0

    print(f"\n{'=' * 60}")
    print(f"RETRIEVAL EVALUATION | k={k}")
    print(f"{'=' * 60}")

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]
        expected_pages = test["expected_pages"]

        docs = retriever.invoke(question)

        retrieved_pages = [
            get_page(doc) for doc in docs
        ]

        print(f"\nQuestion {index}: {question}")
        print(f"Retrieved pages: {retrieved_pages}")

        # Out-of-scope question
        if expected_pages is None:

            print("Top chunk:")
            if docs:
                print(docs[0].page_content)
            else:
                print("No documents retrieved.")

            continue

        total += 1

        # HIT if any retrieved page falls within expected range
        if any(
            page is not None and page in expected_pages
            for page in retrieved_pages
        ):
            print("Result: HIT")
            hits += 1
        else:
            print("Result: MISS")

    print(f"\n{'-' * 60}")
    print(f"k={k} | HITs: {hits}/{total}")
    print(f"{'-' * 60}")

    return hits


if __name__ == "__main__":

    results = {}

    for k in [2, 4, 8]:
        results[k] = run_evaluation(k)

    print("\nFINAL COMPARISON")
    print("=" * 40)

    for k, hits in results.items():
        print(f"k={k}: {hits}/4 HITs")