
from langchain_core.prompts import ChatPromptTemplate


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the context below. "
        'If the answer is not in the context, say "I don\'t know."\n\n'
        "Context:\n{context}"
    ),
    ("human", "{question}")
])


def format_docs(docs):
    return "\n\n".join(
        f"[page {d.metadata.get('page', 'unknown')}] {d.page_content}"
        for d in docs
    )


def answer(question, model, retriever):
    # 1. Retrieve relevant documents
    docs = retriever.invoke(question)

    # 2. Format retrieved context
    context = format_docs(docs)

    # 3. Prepare prompt
    prompt_input = {
        "context": context,
        "question": question
    }

    prompt_value = prompt.invoke(prompt_input)

    # 4. Invoke LLM
    result = model.invoke(prompt_value)

    # 5. Return answer and documents
    return result.text, docs
