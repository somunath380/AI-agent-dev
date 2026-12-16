# My learning progress

Last updated: 2026-12-14
Current stage: 2 (RAG), about to start
Hours per week: not set (ask me at the start of Stage 2)

## Stages (status: not started / weak / okay / strong)
1. LangChain building blocks: strong
2. RAG: not started
3. Memory and conversation: not started (early preview done in chat.py)
4. Tools and agents: not started
5. LangGraph: not started
6. LangSmith, evaluation and deployment: not started

## Setup
- Python venv, `langchain[google-genai]`, `python-dotenv`, `pydantic`
- API key in `.env` (kept out of Git), loaded with `load_dotenv()`
- Model: `init_chat_model("google_genai:gemini-3.5-flash-lite")`
- Imports used: `langchain.chat_models`, `langchain.messages`, `langchain_core.prompts`

## What I built
- ask.py: CLI that calls a chat model and prints answer plus token usage
- chat.py: terminal chat that sends full message history each turn, with clean exit and error handling
- explain.py: CLI using ChatPromptTemplate with topic, level and style variables, prints rendered messages
- summarize.py: `prompt | model.with_structured_output(Summary)` returning a validated Pydantic object (title, exactly 3 bullets, difficulty Literal)

## Concepts I understand
- invoke() returns an AIMessage; use `.text` and `.usage_metadata`
- Models are stateless; chat history must be re-sent, so input tokens grow every turn
- System, human and AI messages; a prompt template produces a PromptValue the model accepts directly
- Literal braces in templates must be doubled
- The `|` pipe chains Runnables; `with_structured_output` returns a validated Pydantic instance
- Schema field names and descriptions are part of the prompt

## Weak spots
- Context trimming: keep the system message plus the LAST n messages (I said "first n" once). Revisit in Stage 3.
- Failed calls: don't leave a HumanMessage in history with no reply (resolved in chat.py)
- Parser vs model output: the model outputs an AIMessage, and StrOutputParser turns it into a str
- Inverted-condition bug in an empty-input check (fixed); read my own conditions carefully
- Remember to include run output when submitting code
- Still to do: add try/except around invoke in summarize.py, and clearer field descriptions, docstring and system prompt

## Outdated code to avoid
- `langchain.chat_models.ChatOpenAI`-style imports, `llm.predict`, `LLMChain`, `.format()`
- `langchain.schema` (use `langchain.messages`), `pydantic_v1`, `PydanticOutputParser` with format instructions
- Old model names like gemini-2.5-flash

## Next task
- Stage 2, Lesson 1: document loaders (load a PDF or text file with the current LangChain loaders and inspect the Document objects: page_content and metadata)
