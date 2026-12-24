from pathlib import Path
from langchain_core.documents import Document
import argparse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tests.rag_test.load_pdf import load_pdf

def main():
    parser = argparse.ArgumentParser(description="Load a PDF into Documents")
    parser.add_argument("path", help="add pdf path")
    args = parser.parse_args()
    if not args.path.strip():
        parser.error("add pdf path")
    # "Desktop/Books/AI/AI Engineering by Chip Huyen.pdf"
    file_path = Path(args.path)
    if not file_path.is_file():
        parser.error(f"PDF not found: {file_path}")
    docs: list[Document] = load_pdf(file_path)
    settings = [(500, 50), (1000, 200), (2000, 200)]
    for size, overlap in settings:
        splitter = RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=overlap,
                add_start_index=True
            )
        chunks = splitter.split_documents(docs)
        total_length = sum(len(chunk.page_content) for chunk in chunks)
        avg_length = total_length / len(chunks) if chunks else 0
        print(f"size={size} overlap={overlap} chunks={len(chunks)} avg={avg_length:.0f}")
        if size == 1000:
            for i in range(len(chunks) - 1):
                first = chunks[i]
                second = chunks[i+1]
                if first.metadata["page"] == second.metadata["page"]:
                    print("\n--- First chunk ---")
                    print("Metadata:", first.metadata)
                    print(first.page_content)
                    print("\n--- Second chunk ---")
                    print("Metadata:", second.metadata)
                    print(second.page_content)
                    break

if __name__ == "__main__":
    main()