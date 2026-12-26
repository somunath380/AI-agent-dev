# My learning progress

Last updated: 2026-12-26
Current stage: 5 (LangGraph), lesson 1 next
Hours per week: not set (asked several times; assume ~5 until I answer)

## Working agreement
- Give the next lesson and task only after I finish the previous task and answer its questions
- If I say "skip this", skip that part and move on; do not leave items pending

## Stages (status: not started / weak / okay / strong)
1. LangChain building blocks: strong
2. RAG: okay (done except retrieval evaluation, skipped on purpose)
3. Memory and conversation: okay (rewrite + chat loop + trimming done)
4. Tools and agents: okay (tool calling, own agent loop, retrieval-as-tool, safe file tools, schemas/errors, create_agent done)
5. LangGraph: not started
6. LangSmith, evaluation and deployment: not started

## Setup
- Python venv, `langchain[google-genai]`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`, `pypdf`, `python-dotenv`, `pydantic`
- Embeddings: local Ollama `nomic-embed-text:latest` (qwen3-embedding:0.6b gave poor results)
- Chat model: Google (Gemini) for now, because local `qwen3.5:4b` takes over 5 minutes per reply on my hardware; Qwen tool calling is untested
- Run everything from the project root with `python -m rag.<name>`
- Package `rag/`: config.py (reads .env), models.py (only place that creates models), store.py (get_store, get_retriever), chains.py (answer, rewrite_question, format_docs), agent.py (run_agent), tools.py, ask.py, ask_agent.py (my own loop), ask_prebuilt.py (create_agent), chat_rag.py, build_index.py, load_pdf.py, check_index.py; plus `data/` (files for the file tools), `.env`, `.env.example`, `.gitignore`
- Providers switch through .env (CHAT_PROVIDER, EMBEDDING_PROVIDER); collection name derived from embedding provider + model
- Test book: first 100 pages indexed (252 chunks at 1000/200); chat sources have shown pages up to 542, so confirm which collection is in use

## What I built
- Stage 1: ask.py, chat.py, explain.py, summarize.py (old scripts, kept under learning/)
- Stage 2: load_pdf.py, split.py, embed_demo.py, store/build_index (sha256 IDs, per-batch dedup, try/except per batch, --max-pages, exit code 1 on failure), RAG chain answer() returning text + docs
- Swap test passed: only .env changed to switch chat model
- Stage 3: rewrite_question(), chat_rag.py (history, standalone-question rewrite, trim_history to last 6 messages, history updated only after a successful turn)
- Stage 4: tools.py (multiply, get_current_time with return_direct, make_search_book_tool closure, read_text_file, list_data_files, divide_tool with Pydantic args_schema and ToolException), agent.py (run_agent: max_steps, system_prompt, unknown-tool check, return_direct only when every call in a step is direct), ask_agent.py, ask_prebuilt.py (create_agent)

## Concepts I understand
- Document, loaders, scanned PDFs need OCR; split_documents works per page; chunk_size counts characters
- Embeddings and cosine similarity; vectors from different models are not comparable; new embedding model = new collection
- Chroma returns distance (lower is better) and always returns k results; distance cutoffs are unreliable
- Deterministic IDs (hashlib.sha256, not hash()) make indexing resumable; module-level code runs on import
- Retrieval problem vs generation problem: check whether the answer is in the retrieved chunks; "answer only from context" cannot fix bad retrieval
- Dependency injection (pass model and retriever in) makes code testable with fakes
- Follow-ups need a standalone-question rewrite for the retriever; history goes into the answer prompt via MessagesPlaceholder; trim history by whole turns; mutable default arguments are shared between calls, use None
- A tool = function + schema; the docstring is part of the prompt; the model never runs the function, it returns tool_calls; I run it and send back one ToolMessage per call
- Agent = loop until no tool_calls; max_steps is a safety net; models may batch several tool calls in one step
- Retrieval as a tool needs a closure; agentic RAG is flexible but costs extra model calls and is less predictable
- File tools: path limits live in code (resolve() then is_relative_to, suffix allowlist, size cap); prompt injection: the code check is the real defense; tests for security should call the tool directly
- args_schema with Field descriptions; ToolException + handle_tool_error / handle_validation_error return errors to the model; unexpected exceptions still reach my own except; return_direct skips the final model call (only safe when output is the final answer)
- create_agent (langchain.agents) is the prebuilt loop: returns the whole state (messages), final message can be a ToolMessage with return_direct; recursion_limit counts graph steps (default 9,999, always set a low one; GraphRecursionError)
- An agent can skip a tool if the system prompt/docstring does not clearly say when to use it (routing failure, not retrieval failure); run several times because behavior varies

## Weak spots
- Write a prediction BEFORE running (skipped many times)
- Inverted conditions: read conditions carefully
- Variable name slips in error branches
- Test with the real target model (Qwen), not only Gemini
- Test cases need expected pages I verified myself in the book
- Still to do: try/except around invoke in summarize.py; clearer field descriptions, docstring and system prompt there

## Open items
- Stage 2 retrieval test (retriever_test.py: verified expected pages, metadata-filter test, 6+ scored questions, k=2/4/8): skipped; do it before the Stage 5 RAG agent
- Retest with local Qwen when hardware allows (tool calling, rewrite, "I don't know" questions)
- Confirm which Chroma collection chat/agent use (sources showed pages up to 542, index check showed 2-100)
- ask_prebuilt.py: catch GraphRecursionError; make the system prompt say this is a book assistant, then rerun "What is RAG?" several times
- Optional: fake-model tests with pytest, --show-prompt flag, nomic-embed-text prefixes

## Outdated code to avoid
- `langchain.chat_models.ChatOpenAI`-style imports, `llm.predict`, `LLMChain`, `RetrievalQA`, `.format()`
- `ConversationBufferMemory`, `ConversationChain`, `ConversationalRetrievalChain` (deprecated; memory moves to LangGraph persistence)
- `initialize_agent`, `AgentExecutor`, `Tool(...)`, `langgraph.prebuilt.create_react_agent` in old tutorials (current: `langchain.agents.create_agent`)
- `langchain.schema` (use `langchain.messages`), `pydantic_v1` / `langchain.pydantic_v1` (use `from pydantic import BaseModel, Field`), `PydanticOutputParser` with format instructions
- `langchain_community` loaders such as PyPDFLoader (build Documents with pypdf), `langchain_community.vectorstores.Chroma` (use `langchain_chroma`), `langchain.text_splitter` (use `langchain_text_splitters`)
- Old model names like gemini-2.5-flash; "preview" model names can change

## Next task
- Stage 5, Lesson 1: state, nodes and edges; rebuild rewrite -> retrieve -> answer as a LangGraph graph (rag/graph.py, rag/ask_graph.py)