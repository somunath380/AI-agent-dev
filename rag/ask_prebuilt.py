from langchain.agents import create_agent
from rag.models import get_chat_model
from rag.tools import get_current_time, multiply, \
    make_search_book_tool, read_text_file, list_data_files, divide_tool
from rag.store import get_retriever

SYSTEM_PROMPT = """
You are an assistant for the indexed book. For any question the book might answer, call search_book first. Use general knowledge only for math, time and unrelated questions, 
write a specific descriptive query (not a single keyword), and cite page numbers.
If the results do not contain the answer, say the book does not cover it.
For other questions, answer from general knowledge only if you are sure;
for facts that change over time, say you cannot verify current information.
"""

def main():
    retriever = get_retriever()
    model = get_chat_model()

    tools = [
        multiply, 
        get_current_time, 
        make_search_book_tool(retriever),
        read_text_file,
        list_data_files,
        divide_tool
    ]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT
    )
    while True:
        try:
            question = input("enter question:\n").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={"recursion_limit": 10}
            )
            for msg in result["messages"]:
                print(f"Type: {msg.type}")
                print(f"Tool calls: {getattr(msg, 'tool_calls', [])}")
                print(f"Content: {str(msg.text)}")
                print("-" * 40)
        except (EOFError, KeyboardInterrupt):
            break
        except Exception as exc:
            print(f"Error in agent: {exc}")
            continue

if __name__ == "__main__":
    main()