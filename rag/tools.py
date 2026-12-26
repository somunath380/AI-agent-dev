from langchain_core.tools import tool, StructuredTool, ToolException
from datetime import datetime
from rag.chains import format_docs
from pathlib import Path
from typing import List
from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool(return_direct=True)
def get_current_time() -> str:
    """get the current time in hour-min-sec format %H:%M:%S"""
    return datetime.now().strftime("%H:%M:%S")

def make_search_book_tool(retriever):
    @tool
    def search_book(query: str) -> str:
        """Search the indexed book for passages relevant to the query.
        Use this for any question about the book's content.
        Returns passages labelled with page numbers."""
        docs = retriever.invoke(query)
        return format_docs(docs) if docs else "No results found."
    return search_book

@tool
def read_text_file(filename: str) -> str:
    """Read a .txt or .md file from the data folder.
    Pass only the file name, for example 'notes.txt'.
    """
    path = (DATA_DIR/filename).resolve()
    if not path.is_relative_to(DATA_DIR):
        return "Access denied: the file is outside the data folder."
    if path.suffix not in {".txt", ".md"} or not path.is_file():
        return "File not found or unsupported type."
    return path.read_text(encoding="utf-8")[:5000]

@tool
def list_data_files() -> List[str]:
    """Returns all the file name inside the data directory."""
    filenames = [ file.name for file in DATA_DIR.iterdir() if file.is_file()]
    return filenames

class DivideInput(BaseModel):
    a: float = Field(description="the numerator")
    b: float = Field(description="the divisor. must not be zero")

def divide(a: float, b: float) -> float:
    if b == 0:
        raise ToolException("cannot divide by zero. tell the user, or ask for a different divisor.")
    return a/b

divide_tool = StructuredTool.from_function(
    func=divide,
    name="divide",
    description="Divide a by b and return the result",
    args_schema=DivideInput,
    handle_tool_error=True,
    handle_validation_error=True
)

if __name__ == "__main__":
    print(multiply.name)
    print(multiply.description)
    print(multiply.args)
    print(get_current_time.name)
    print(get_current_time.description)
    print(get_current_time.args)
