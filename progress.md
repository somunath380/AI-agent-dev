# My learning progress

Last updated: 2026-12-26
Current stage: 4 (Tools and agents), lesson 5 next
Hours per week: not set (asked several times; assume ~5 until I answer)

## Working agreement
- Give the next lesson and task only after I finish the previous task and answer its questions
- If I say "skip this", skip that part and move on; do not leave items pending

## Stages (status: not started / weak / okay / strong)
1. LangChain building blocks: strong
2. RAG: okay (done except retrieval evaluation, skipped on purpose)
3. Memory and conversation: okay (rewrite + chat loop + trimming done)
4. Tools and agents: okay (tool calling, agent loop, retrieval-as-tool and safe file tools done; input schemas and prebuilt agent pending)
5. LangGraph: not started
6. LangSmith, evaluation and deployment: not started

## Setup
- Python venv, `langchain[google-genai]`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`, `pypdf`, `python-dotenv`, `pydantic`
- Embeddings: local Ollama `nomic-embed-text:latest` (qwen3-embedding:0.6b gave poor results)
- Chat model: Google (Gemini) for now, because local `qwen3.5:4b` takes over 5 minutes per reply on my hardware; Qwen tool calling is untested
- Run everything from the project root with `python -m rag.<name>`
- Package `rag/`: config.py (reads .env), models.py (only place that creates models), store.py (get_store, get_retriever), chains.py (answer, rewrite_question, format_docs), agent.py (run_agent), tools.py, ask.py, ask_agent.py (entry point that builds tools and runs the agent), chat_rag.py, build_index.py, load_pdf.py, check_index.py; plus `data/` (files for the file tools), `.env`, `.env.example`, `.gitignore`
- Providers switch through .env (CHAT_PROVIDER, EMBEDDING_PROVIDER); collection name derived from embedding provider + model
- Test book: first 100 pages indexed (252 chunks at 1000/200); chat sources have shown pages up to 542, so confirm which collection is in use

## What I built
- Stage 1: ask.py, chat.py, explain.py, summarize.py (old scripts, kept under learning/)
- Stage 2: load_pdf.py, split.py, embed_demo.py, store/build_index (sha256 IDs, per-batch dedup, try/except per batch, --max-pages, exit code 1 on failure), RAG chain answer() returning text + docs
- Swap test passed: only .env changed to switch chat model
- Stage 3: rewrite_question(), chat_rag.py (history, standalone-question rewrite, trim_history to last 6 messages, history updated only after a successful turn)
- Stage 4: tools.py (multiply, get_current_time, make_search_book_tool closure, read_text_file, list_data_files), agent.py (run_agent loop with max_steps and system_prompt), ask_agent.py; agentic RAG tested on 4 questions; file tools tested with a path-escape attempt and a prompt-injection line

## Concepts I understand
- Document, loaders, scanned PDFs need OCR; split_documents works per page; chunk_size counts characters
- Embeddings and cosine similarity; vectors from different models are not comparable; new embedding model = new collection; question-to-question similarity beats question-to-answer
- Chroma returns distance (lower is better) and always returns k results; distance cutoffs are unreliable
- Deterministic IDs (hashlib.sha256, not hash()) make indexing resumable; module-level code runs on import
- Retrieval problem vs generation problem: check whether the answer is in the retrieved chunks
- "Answer only from context" reduces hallucination but cannot fix bad retrieval
- Dependency injection (pass model and retriever in) makes code testable with fakes
- Follow-ups need a standalone-question rewrite for the retriever; history goes into the answer prompt via MessagesPlaceholder
- Trim history by whole turns; `history[-0:]` returns the whole list; mutable default arguments (history=[]) are shared between calls, use None
- A tool = function + schema; the docstring is part of the prompt; the model never runs the function, it returns tool_calls; I run the tool and send back one ToolMessage per call; the model decides whether to use a tool
- Agent = loop until no tool_calls; max_steps is a safety net; models may batch several tool calls in one step
- Retrieval as a tool needs a closure (the model can only fill declared arguments); agentic RAG is flexible but costs extra model calls and is less predictable than a fixed pipeline
- A system prompt must define behavior outside the tool's scope, or the model improvises
- Search queries written by the model can be bare keywords; tool docstrings and the system prompt can steer them
- File tools: the model chooses the path, so limits must be in code: resolve() then is_relative_to(DATA_DIR) (blocks .., absolute paths, symlinks), suffix allowlist, size cap
- Prompt injection: text inside files or tool results can contain instructions; the code check is the real defense, a system prompt line is only