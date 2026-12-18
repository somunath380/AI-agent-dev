from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader
import argparse

def main():
    parser = argparse.ArgumentParser(description="Load a PDF into Documents")
    parser.add_argument("path", help="add pdf path")
    args = parser.parse_args()
    if not args.path.strip():
        parser.error("add pdf path")
    # file_path = Path().home() / "Desktop/Books/AI/AI Engineering by Chip Huyen.pdf"
    file_path = Path(args.path)
    if not file_path.is_file():
        parser.error(f"PDF not found: {file_path}")
    docs: list[Document] = load_pdf(file_path)
    for doc in docs[:2]:
        print("\nMetadata: ", doc.metadata)
        print("Content: ", doc.page_content[:200])

def load_pdf(path: Path) -> list[Document]:
    pages = PdfReader(path).pages
    docs = []
    empty_pages = []
    for page_number, page in enumerate(pages, start=1):
        content = page.extract_text() or ""
        if not content.strip():
            print(f"warning: page {page_number} has no text")
            empty_pages.append(page_number)

        doc = Document(
            page_content=content,
            metadata={
                "source": str(path),
                "page": page_number
            }
        )
        docs.append(doc)
    if empty_pages:
        print(f"Total empty pages: {len(empty_pages)}")
    return docs

if __name__ == "__main__":
    main()