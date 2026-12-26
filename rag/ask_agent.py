from rag.tools import get_current_time, multiply, \
    make_search_book_tool, read_text_file, list_data_files, divide_tool
from rag.models import get_chat_model
from rag.agent import run_agent
from rag.store import get_retriever


SYSTEM_PROMPT = """
For questions about the book, always call search_book first, write a specific
descriptive query (not a single keyword), and cite page numbers.
If the results do not contain the answer, say the book does not cover it.
For other questions, answer from general knowledge only if you are sure;
for facts that change over time, say you cannot verify current information.
"""

def main():
    retriever = get_retriever()
    search_book = make_search_book_tool(retriever)
    tools = [
        multiply, 
        get_current_time, 
        search_book,
        read_text_file,
        list_data_files,
        divide_tool
    ]
    model = get_chat_model().bind_tools(tools)
    while True:
        try:
            question = input("ask me question: \n")
            answer = run_agent(question, model, tools, system_prompt=SYSTEM_PROMPT)
            print(f"AI answer: {answer}\n")
        except Exception as exc:
            print(f"Error in agent: {exc}")
            continue
        except (EOFError, KeyboardInterrupt):
            break

if __name__ == "__main__":
    main()