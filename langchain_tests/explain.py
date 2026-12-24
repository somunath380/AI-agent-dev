
import argparse
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model, BaseChatModel
from langchain_core.prompt_values import PromptValue
from dotenv import load_dotenv

load_dotenv(override=True)


def ask_llm(prompt_value: PromptValue, model: BaseChatModel) -> str:
    response = model.invoke(prompt_value)
    return response.text


def main():
    parser = argparse.ArgumentParser(description="Enter topic to explain")

    parser.add_argument("topic", help="The topic to explain")

    parser.add_argument(
        "--level",
        default="beginner",
        help="Explanation level (default: beginner)"
    )

    parser.add_argument(
        "--style",
        default="two sentences",
        help="Explanation style (default: two sentences)"
    )

    args = parser.parse_args()

    if not args.topic.strip():
        parser.error("Please enter a valid topic")

    model = init_chat_model("google_genai:gemini-3.5-flash-lite")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a developer. Explain at {level} level using {style}."),
        ("human", "Explain {topic}.")
    ])

    prompt_value = prompt.invoke({
        "topic": args.topic,
        "level": args.level,
        "style": args.style
    })

    print(prompt_value.to_messages())

    response = ask_llm(prompt_value, model)

    print(response)


if __name__ == "__main__":
    main()
