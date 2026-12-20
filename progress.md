# My learning progress

Last updated: 2026-12-18
Current stage: 2 (RAG), lesson 6 next
Hours per week: not set (asked several times; assume ~5 until I answer)

## Stages (status: not started / weak / okay / strong)
1. LangChain building blocks: strong
2. RAG: okay (in progress; retrieval evaluation unfinished)
3. Memory and conversation: not started (early preview done in chat.py)
4. Tools and agents: not started
5. LangGraph: not started
6. LangSmith, evaluation and deployment: not started

## Setup
- Python venv, `langchain[google-genai]`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`, `pypdf`, `python-dotenv`, `pydantic`
- Local Ollama: chat model `qwen3.5:4b`, embedding model `nomic-embed-text:latest` (tried qwen3-embedding:0.6b first: poor results)
- Stage 1 chat model: `init_chat_model("google_genai:gemini-3.5-flash-lite")`; plan is to use `init_chat_model("ollama:qwen3.5:4b")` from now
- Vector store: Chroma, persisted on disk, collection `vector_search` (rename to include the embedding model name)
- Book used for testing: AI Engineering (Chip Huyen), ~991 pages, first ~450 pages indexed (to verify)

## What I built
- ask.py, chat.py, explain.py, summarize.py (Stage 1)
- load_pdf.py: pypdf, one Document per page, metadata source + page, warns on empty pages
- split.py: RecursiveCharacterTextSplitter at 500/50, 1000/200, 2000/200
- embed_demo.py: embed sentences, cosine similarity ranking
- store.py: Chroma + OllamaEmbeddings, `get_retriever(k)`
- build_index.py: sha256 chunk IDs from source|page|start_index|text, checks existing IDs per batch before embedding, --max-pages
- search.py: similarity_search_with_score, prints distance, page, snippet
- retriever_test.py: HIT/MISS test over k=2,4,8 (expected pages need fixing)

## Concepts I understand
- Document = page_content + metadata; a loader builds Documents from a source
- Scanned PDFs have no text layer, so loaders return empty pages (need OCR)
- split_documents splits each Document separately, so overlap never crosses page breaks; chunk_size counts characters; PDF text has "\n" per line, so cuts land on line ends, not sentences
- Embeddings: similar meaning = similar vector; cosine similarity; vectors from different models are not comparable and have different sizes
- Question-to-question similarity beats question-to-answer; embeddings handle negation poorly
- Chroma returns a distance (lower = more similar), and always returns k results even for unrelated questions
- Vector memory = chunks x dimensions x 4 bytes (5,000 x 3072 x 4 is about 61 MB)
- Deterministic IDs (hashlib.sha256, not hash()) make indexing resumable and stop duplicates
- A new embedding model needs a new collection (same IDs would silently skip chunks)
- Distance cutoffs are unreliable: scores depend on model and data, irrelevant chunks can score close to relevant ones
- Retrievers return Documents and are Runnables

## Weak spots
- Context trimming: keep the system message plus the LAST n messages. Revisit in Stage 3.
- Failed calls: don't leave a HumanMessage in history with no reply
- Parser vs model output: model gives an AIMessage, StrOutputParser turns it into a str
- Inverted conditions (empty-input check; "less than" threshold for a distance): read conditions carefully
- Always include run output when submitting code, and state a prediction before running
- Page-number questions need a metadata filter, not embeddings
- Test cases need expected pages I verified myself in the book
- Still to do: try/except around invoke in summarize.py; clearer field descriptions, docstring and system prompt

## Open items from Stage 2
- build_index.py: `type=int` on --max-pages, try/except inside the batch loop, print totals and timing
- Check index page range and chunk count
- Fix retrieve_test.py: verified expected pages, metadata-filter test for page questions, 6+ scored questions, hits/total returned
- Answer: why can't a score comparison across models be fair; what do intro pages in the index tell me
- Optional: nomic-embed-text query/document prefixes

## Outdated code to avoid
- `langchain.chat_models.ChatOpenAI`-style imports, `llm.predict`, `LLMChain`, `RetrievalQA`, `.format()`
- `langchain.schema` (use `langchain.messages`), `pydantic_v1`, `PydanticOutputParser` with format instructions
- `langchain_community` loaders such as PyPDFLoader (package no longer maintained; build Documents with pypdf), `langchain_community.vectorstores.Chroma` (use `langchain_chroma`), `langchain.text_splitter` (use `langchain_text_splitters`)
- Old model names like gemini-2.5-flash; "preview" model names can change

## Next task
- Stage 2, Lesson 6: RAG chain with Qwen (rag.py): retriever | format_docs | prompt | model | StrOutputParser, print the final prompt, show source pages, test an answerable, an unanswerable and a differently worded question