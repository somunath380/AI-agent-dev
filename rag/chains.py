
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the context below. "
        'If the answer is not in the context, say "I don\'t know."\n\n'
        "Context:\n{context}"
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])


def format_docs(docs):
    return "\n\n".join(
        f"[page {d.metadata.get('page', 'unknown')}] {d.page_content}"
        for d in docs
    )


def answer(question, model, retriever, history=None):
    history = history or []
    rewritten_question = rewrite_question(question, history, model)

    # 1. Retrieve relevant documents
    docs = retriever.invoke(rewritten_question)

    # 2. Format retrieved context
    context = format_docs(docs)

    # 3. Prepare prompt
    prompt_input = {
        "context": context,
        "question": question,
        "history": history
    }

    prompt_value = prompt.invoke(prompt_input)

    # 4. Invoke LLM
    result = model.invoke(prompt_value)

    # 5. Return answer and documents
    return result.text, docs, rewritten_question

def rewrite_question(question, history, model):
    if not history:
        return question
    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the user's last message as a standalone question, "
            "using chat history to resolve references like 'it', 'that', "
            "or 'the second one'. Return only the rewritten question. "
            "If already standalone, return it unchanged."
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}")
    ])
    prompt_value = rewrite_prompt.invoke({
        "history": history,
        "question": question
    })
    result = model.invoke(prompt_value)
    return result.text.strip()
