from dotenv import load_dotenv
from langchain_core.documents import Document
from load_pdf import load_pdf
import argparse
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from store import store

load_dotenv(override=True)


def generate_chunk_id(chunk: Document) -> str:
    key = f"{chunk.metadata['source']}|{chunk.metadata['page']}|{chunk.metadata['start_index']}|{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def main():
    # gets filepath /Desktop/Books/AI/AI Engineering by Chip Huyen.pdf
    # parser = argparse.ArgumentParser(description="Load a PDF into Documents")
    # parser.add_argument("path", help="add pdf path")
    # parser.add_argument("--max-pages", default=100, help="max number of pages the code will store")
    # args = parser.parse_args()
    # if not args.path.strip():
    #     parser.error("add pdf path")
    # file_path = Path(args.path)
    # max_pages = args.max_pages
    # if not file_path.is_file():
    #     parser.error(f"PDF not found: {file_path}")

    file_path = Path("/home/lonewolf/Desktop/Books/AI/AI Engineering by Chip Huyen.pdf")
    max_pages = 450
    # loads 100 pages
    docs: list[Document] = load_pdf(file_path)[1:max_pages+1] # since page 0 is blank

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
    for i in range(0, len(chunks), batch):
        batch_chunks = chunks[i: i+batch]
        batch_chunk_ids = chunk_ids[i: i+batch]
        existing = set(store.get(ids=batch_chunk_ids).get("ids", []))
        new_chunks = []
        new_ids = []

        for chunk, chunk_id in zip(batch_chunks, batch_chunk_ids):
            if chunk_id not in existing:
                new_chunks.append(chunk)
                new_ids.append(chunk_id)

        if new_chunks:
            store.add_documents(
                documents=new_chunks,
                ids=new_ids
            )
            chunks_added += len(new_chunks)
    print(f"added {chunks_added} chunks of {file_path} file's, first 100 pages on the chroma db")

if __name__ == "__main__":
    main()