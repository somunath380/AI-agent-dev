import argparse
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv(override=True)

class Summary(BaseModel):
    title: str
    bullets: list[str] = Field(description="bullet points", min_length=3, max_length=3)
    difficulty: Literal["beginner", "intermediate", "advanced"]

def main():
    parser = argparse.ArgumentParser(description="enter topic")
    parser.add_argument("topic", help="add topic")
    args = parser.parse_args()
    if not args.topic.strip():
        parser.error("add topic")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a developer"),
        ("human", "explain {topic}")
    ])
    model = init_chat_model("google_genai:gemini-3.5-flash-lite")

    chain = prompt | model.with_structured_output(Summary)

    result = chain.invoke({"topic": args.topic})
    print(result.model_dump_json(indent=2))
    print(result.title)

if __name__ == "__main__":
    main()