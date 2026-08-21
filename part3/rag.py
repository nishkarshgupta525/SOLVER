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
from part3.local_models import get_embedding_model_path

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Salient-term extraction for the scope-coverage guardrail. Tokens shorter than 4
# characters are skipped: short tokens and acronyms (e.g. "SLA", "COD") are embedded
# unreliably by a sentence-level bi-encoder and produce false out-of-scope alarms.
_TERM_RE = re.compile(r"[a-zA-Z]{4,}")
_STOPWORDS = frozenset("""
about again also always another appreciate area areas around back because been before
being below best better between both bought bring came cannot come coming could does
doing done down during each early else even ever every fact fair fast find first from
full give given goes going gone good great half hand have having help here high hold
home into itself just keep kept kind know known last late left less like line long
made make makes many mean might more most much must name need needs next nice none
once only open other over part past place point rather really right said same
seem seen sent shall should show side since some soon sort still such sure take taken
tell than that thats their them then there these they thing think this those thou
three through thus time together told took toward turn under until upon used uses
using very want wants ways well went were what when where which while whole will
wish with within without would your yours
""".split())


def salient_terms(text: str) -> list[str]:
    """Content words a groundedness check should be able to account for."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in _TERM_RE.findall(text.lower()):
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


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
        self.model = SentenceTransformer(str(get_embedding_model_path()))
        self.chunks = chunk_documents()
        texts = [c.text for c in self.chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        embeddings = embeddings.astype(np.float32)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine similarity
        self.index.add(embeddings)

        # Vocabulary of salient KB terms, embedded once, for the scope-coverage guardrail.
        self.kb_terms = sorted({t for c in self.chunks for t in salient_terms(c.text)})
        self.kb_term_embeddings = self.model.encode(
            self.kb_terms, convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)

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

    def score_query_terms(self, query: str) -> tuple[float, str | None, list[tuple[str, float]]]:
        """Scope-coverage signal. Every salient term in the query is embedded and matched
        against the KB's own salient-term vocabulary. Returns
        (weakest_term_score, weakest_term, all_term_scores_ascending).

        A query can be *chunk-similar* to the KB while still naming a concept the KB has
        never heard of -- "What is Flipkart's policy for lunar deliveries to Mars?" scores
        highly against delivery chunks purely on "Flipkart/policy/deliveries", but "lunar"
        matches nothing in the KB vocabulary. That is exactly what this catches, and it is
        why the guardrail needs this signal in addition to the chunk-similarity threshold.
        """
        terms = salient_terms(query)
        if not terms:
            return 1.0, None, []
        term_emb = self.model.encode(
            terms, convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        sims = (term_emb @ self.kb_term_embeddings.T).max(axis=1)
        scored = sorted(zip(terms, (float(v) for v in sims)), key=lambda kv: kv[1])
        return scored[0][1], scored[0][0], scored


_INDEX_SINGLETON: KnowledgeBaseIndex | None = None


def get_index() -> KnowledgeBaseIndex:
    global _INDEX_SINGLETON
    if _INDEX_SINGLETON is None:
        _INDEX_SINGLETON = KnowledgeBaseIndex()
    return _INDEX_SINGLETON
