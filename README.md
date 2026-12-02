# 📄 RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) app: upload PDF/TXT files, ask questions, get answers grounded in your documents with source citations.

## Architecture
```
Upload -> Extract text -> Chunk (800 chars, 150 overlap) -> Embed (all-MiniLM-L6-v2)
       -> FAISS index -> Query embedding -> Top-K retrieval -> LLM (context-only prompt) -> Answer + sources
```

## Tech Stack
Python, Streamlit, FAISS, Sentence-Transformers (HuggingFace), pypdf, OpenAI-compatible LLM API (Groq / OpenAI / OpenRouter).

## Setup
```bash
git clone <your-repo-url> && cd rag-project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Configuration
Enter in the sidebar, or set env vars `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`.

| Provider | Base URL | Example model |
|---|---|---|
| Groq (free tier) | https://api.groq.com/openai/v1 | openai/gpt-oss-20b |
| OpenAI | https://api.openai.com/v1 | gpt-4o-mini |
| OpenRouter | https://openrouter.ai/api/v1 | meta-llama/llama-3.3-8b-instruct |

## Features
- Multi-document upload (PDF, TXT)
- Page-level source citations
- Adjustable Top-K retrieval
- Hallucination control: model answers only from retrieved context

## Project Structure
```
app.py    # Streamlit UI
rag.py    # Chunking, embeddings, FAISS, retrieval, generation
```

## Future Improvements
Hybrid search (BM25 + vectors), reranking, persistent index, conversation memory, evaluation (RAGAS).
