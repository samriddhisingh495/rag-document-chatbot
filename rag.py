"""Core RAG pipeline: load -> chunk -> embed -> FAISS index -> retrieve -> generate."""
import os
from dataclasses import dataclass

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
_embedder = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def load_file(name: str, data: bytes) -> list[tuple[str, int]]:
    """Return list of (text, page_number) from a PDF or TXT file."""
    if name.lower().endswith(".pdf"):
        import io

        reader = PdfReader(io.BytesIO(data))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    return [(data.decode("utf-8", errors="ignore"), 1)]


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return [c for c in chunks if c.strip()]


class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks: list[Chunk] = []

    def add_documents(self, files: dict[str, bytes]):
        new_chunks = []
        for name, data in files.items():
            for text, page in load_file(name, data):
                for c in chunk_text(text):
                    new_chunks.append(Chunk(c, name, page))
        if not new_chunks:
            raise ValueError("No text found in the files (it may be a scanned PDF).")

        emb = get_embedder().encode(
            [c.text for c in new_chunks], normalize_embeddings=True, show_progress_bar=False
        )
        emb = np.asarray(emb, dtype="float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.chunks.extend(new_chunks)
        return len(new_chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.index is None:
            return []
        q = get_embedder().encode([query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer ONLY using the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Be concise and mention the source file/page when useful."
)


def generate_answer(query: str, results: list[tuple[Chunk, float]], api_key: str,
                    base_url: str, model: str) -> str:
    context = "\n\n".join(
        f"[{c.source} | page {c.page}]\n{c.text}" for c, _ in results
    )
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return resp.choices[0].message.content
