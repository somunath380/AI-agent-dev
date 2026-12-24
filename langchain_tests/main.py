from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
load_dotenv(override=True)

system_msg = SystemMessage("You are a senior person. answer in one line.")
model = init_chat_model("google_genai:gemini-3.5-flash-lite")

def main(model, system_msg):
    qna_list = [system_msg]
    while True:
        raw = input("Enter your question (type 'exit' to quit): ")
        if raw.strip().lower() == "exit":
            break
        user_question = raw.strip()
        if not user_question:
            print("Question cannot be empty.")
            continue
        user_msg = HumanMessage(user_question)
        qna_list.append(user_msg)
        try:
            ai_ans, ip_tokens = ask_llm(qna_list, model)
        except Exception as exe:
            print(f"error from llm: {exe}")
            continue
        qna_list.append(ai_ans)
        print(ai_ans.text, "\n", ip_tokens)

def ask_llm(messages, model):
    response = model.invoke(messages)
    resp, ip_tokens = response, response.usage_metadata or {}
    return resp, ip_tokens.get("input_tokens")

if __name__ == "__main__":
    try:
        main(model, system_msg)
    except (KeyboardInterrupt, EOFError):
        print("exiting")
    