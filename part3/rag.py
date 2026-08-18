"""Sentence-wise chunking, embedding (sentence-transformers, local & free), and a
FAISS vector index over the policy knowledge base. Every chunk keeps a pointer back
to its parent document id, since Part 3's retrieval evaluation is scored at the
document level, not the chunk level.
"""
import re
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from part3.kb.documents import DOCUMENTS

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    text: str


def chunk_documents() -> list[Chunk]:
    """Sentence-wise chunking: each sentence in a document becomes its own chunk,
    tagged with the parent document id so retrieval can be scored at the document level."""
    chunks: list[Chunk] = []
    for doc in DOCUMENTS:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(doc["text"].strip()) if s.strip()]
        for i, sentence in enumerate(sentences):
            chunks.append(Chunk(
                chunk_id=f"{doc['id']}::s{i}",
                doc_id=doc["id"],
                doc_title=doc["title"],
                text=sentence,
            ))
    return chunks


class KnowledgeBaseIndex:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.chunks = chunk_documents()
        texts = [c.text for c in self.chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        embeddings = embeddings.astype(np.float32)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine similarity
        self.index.add(embeddings)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        query_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        query_emb = query_emb.astype(np.float32)
        scores, indices = self.index.search(query_emb, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results


_INDEX_SINGLETON: KnowledgeBaseIndex | None = None


def get_index() -> KnowledgeBaseIndex:
    global _INDEX_SINGLETON
    if _INDEX_SINGLETON is None:
        _INDEX_SINGLETON = KnowledgeBaseIndex()
    return _INDEX_SINGLETON
