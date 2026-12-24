from rag.store import get_store
from rag.config import COLLECTION_NAME


def main():
    store = get_store()
    data = store.get(include=["metadatas"])

    ids = data["ids"]
    pages = [m["page"] for m in data["metadatas"] if m and "page" in m]

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Chunk count: {len(ids)}")
    if pages:
        print(f"Page range: {min(pages)} to {max(pages)}")
        print(f"Distinct pages with chunks: {len(set(pages))}")
    else:
        print("No chunks found. Did you run build_index.py for this collection?")


if __name__ == "__main__":
    main()