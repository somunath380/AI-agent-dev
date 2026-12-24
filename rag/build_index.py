from dotenv import load_dotenv
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
import argparse
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from rag.store import get_store
from rag.load_pdf import load_pdf

load_dotenv(override=True)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
store = get_store()


def generate_chunk_id(chunk: Document) -> str:
    key = f"{chunk.metadata['source']}|{chunk.metadata['page']}|{chunk.metadata['start_index']}|{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def main():
    # gets filepath /Desktop/Books/AI/AI Engineering by Chip Huyen.pdf
    parser = argparse.ArgumentParser(description="Load a PDF into Documents")
    parser.add_argument("path", help="add pdf path")
    parser.add_argument("--max-pages", type=int, default=None, help="max number of pages the code will store")
    args = parser.parse_args()
    if not args.path.strip():
        parser.error("add pdf path")
    file_path = Path(args.path)
    if not file_path.is_file():
        parser.error(f"PDF not found: {file_path}")

    # loads all pages
    all_docs = load_pdf(file_path)
    total_pages = len(all_docs)
    max_pages = args.max_pages or total_pages
    docs: list[Document] = all_docs[:max_pages]

    # do chunking with splits 1000/200
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    chunk_ids = [generate_chunk_id(chunk) for chunk in chunks]

    # store the chunks in batches of 100 inside try/except
    batch = 100
    chunks_added = 0
    
    # Store chunks in batches of 100
    batch = 100

    chunks_added = 0
    chunks_skipped = 0
    failed_batches = []

    for i in range(0, len(chunks), batch):
        batch_number = (i // batch) + 1
        batch_chunks = chunks[i:i + batch]
        batch_chunk_ids = chunk_ids[i:i + batch]
        try:
            # Check existing chunks
            existing = set(
                store.get(ids=batch_chunk_ids).get("ids", [])
            )
            new_chunks = []
            new_ids = []

            for chunk, chunk_id in zip(batch_chunks, batch_chunk_ids):
                if chunk_id not in existing:
                    new_chunks.append(chunk)
                    new_ids.append(chunk_id)
            # Skip batch if everything already exists
            if not new_chunks:
                chunks_skipped += len(batch_chunks)
                print(
                    f"Batch {batch_number}: "
                    f"All {len(batch_chunks)} chunks already exist. Skipping."
                )
                continue
            # Add new chunks
            store.add_documents(
                documents=new_chunks,
                ids=new_ids
            )
            chunks_added += len(new_chunks)
            chunks_skipped += len(batch_chunks) - len(new_chunks)
            print(
                f"Batch {batch_number}: "
                f"Added {len(new_chunks)} chunks successfully."
            )

        except Exception as exc:
            failed_batches.append({
                "batch": batch_number,
                "error": str(exc)
            })

            print(
                f"Batch {batch_number} failed: {exc}"
            )

    # Final summary
    print("\n========== INDEXING SUMMARY ==========")
    print(f"Total chunks generated: {len(chunks)}")
    print(f"Chunks added: {chunks_added}")
    print(f"Chunks skipped: {chunks_skipped}")
    print(f"Failed batches: {len(failed_batches)}")

    if failed_batches:
        print("\nFailed batch details:")

        for failure in failed_batches:
            print(
                f"Batch {failure['batch']}: {failure['error']}"
            )

if __name__ == "__main__":
    main()