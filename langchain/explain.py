import argparse
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv(override=True)

model = init_chat_model("google_genai:gemini-3.5-flash-lite")

parser = argparse.ArgumentParser(description="enter args")
parser.add_argument("topic", help="the topic to explain")
parser.add_argument(
    "--level",
    default="beginner",
    help="Explaination level (default: beginner)"
)
parser.add_argument(
    "--style",
    default="two sentences",
    help="Explaination style (default: two sentences)"
)
args = parser.parse_args()

topic = str(args.topic)
level = args.level
style = args.style

def main(model):
    if topic.strip().lower():
        print("enter a message!")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "you are a developer. answer users question in {style} with a {level} level"),
        ("human", "explain {topic}")
    ])
    input = prompt.invoke({"style": style, "level": level, "topic": topic})
    print(input.to_messages())
    response = ask_llm(input, model)
    print(response)

def ask_llm(message, model):
    response = model.invoke(message)
    return response.text

if __name__ == "__main__":
    main(model)