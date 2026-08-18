"""Precision@3 / Recall@3 retrieval evaluation, computed at the document level:
each of the top-3 retrieved chunks is mapped back to its parent document and the
resulting document list is deduplicated before scoring against the query's
relevant-document answer key (from the Part 3 Task 1 knowledge-base authoring step).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part3.rag import get_index

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "part3" / "reports"

# Query -> set of relevant document ids (the answer key, authored alongside the KB in Task 1)
EVAL_QUERIES = [
    {
        "query": "How long do I have to return a pair of shoes?",
        "relevant_docs": {"doc_return_apparel_footwear"},
    },
    {
        "query": "How do I get a refund for a cash on delivery order?",
        "relevant_docs": {"doc_cod_refund_timeline"},
    },
    {
        "query": "When will my order be delivered if I live in a small town far from the city?",
        "relevant_docs": {"doc_delivery_sla_nonmetro"},
    },
    {
        "query": "Can I get my furniture picked up if I want to return it?",
        "relevant_docs": {"doc_reverse_pickup_eligibility", "doc_return_home"},
    },
    {
        "query": "What if my product arrives damaged or broken?",
        "relevant_docs": {"doc_damaged_defective"},
    },
    {
        "query": "Can I exchange a shirt I bought for a different size?",
        "relevant_docs": {"doc_exchange_policy"},
    },
]

K = 3


def evaluate() -> tuple[list[dict], float, float]:
    index = get_index()
    rows = []
    for item in EVAL_QUERIES:
        query = item["query"]
        relevant = item["relevant_docs"]

        results = index.search(query, k=K)
        retrieved_doc_ids_in_order = [chunk.doc_id for chunk, _ in results]
        # dedupe while preserving order
        seen = set()
        deduped_docs = []
        for doc_id in retrieved_doc_ids_in_order:
            if doc_id not in seen:
                seen.add(doc_id)
                deduped_docs.append(doc_id)

        retrieved_set = set(deduped_docs)
        true_positives = retrieved_set & relevant

        precision = len(true_positives) / len(retrieved_set) if retrieved_set else 0.0
        recall = len(true_positives) / len(relevant) if relevant else 0.0

        rows.append({
            "query": query,
            "relevant_docs": sorted(relevant),
            "retrieved_docs_top3_deduped": deduped_docs,
            "true_positives": sorted(true_positives),
            "precision_at_3": precision,
            "recall_at_3": recall,
        })

    avg_precision = sum(r["precision_at_3"] for r in rows) / len(rows)
    avg_recall = sum(r["recall_at_3"] for r in rows) / len(rows)
    return rows, avg_precision, avg_recall


def main():
    rows, avg_precision, avg_recall = evaluate()

    lines = ["# Part 3 Retrieval Evaluation (Precision@3 / Recall@3, document-level)\n"]
    for i, row in enumerate(rows, start=1):
        lines.append(f"## Query {i}: \"{row['query']}\"\n")
        lines.append(f"- Relevant docs (answer key): {row['relevant_docs']}")
        lines.append(f"- Retrieved top-3 chunks -> deduped parent docs: {row['retrieved_docs_top3_deduped']}")
        lines.append(f"- True positives (retrieved ∩ relevant): {row['true_positives']}")
        n_tp = len(row["true_positives"])
        n_retrieved = len(row["retrieved_docs_top3_deduped"])
        n_relevant = len(row["relevant_docs"])
        lines.append(f"- Precision@3 = |TP| / |retrieved deduped| = {n_tp} / {n_retrieved} = {row['precision_at_3']:.4f}")
        lines.append(f"- Recall@3 = |TP| / |relevant| = {n_tp} / {n_relevant} = {row['recall_at_3']:.4f}\n")
        print(f"[Query {i}] P@3={row['precision_at_3']:.4f} ({n_tp}/{n_retrieved})  "
              f"R@3={row['recall_at_3']:.4f} ({n_tp}/{n_relevant})  -- {row['query']}")

    precision_terms = " + ".join(f"{r['precision_at_3']:.4f}" for r in rows)
    recall_terms = " + ".join(f"{r['recall_at_3']:.4f}" for r in rows)
    lines.append("## Averages across all queries\n")
    lines.append(f"- Average Precision@3 = ({precision_terms}) / {len(rows)} = {avg_precision:.4f}")
    lines.append(f"- Average Recall@3 = ({recall_terms}) / {len(rows)} = {avg_recall:.4f}\n")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "retrieval_eval.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nAvg Precision@3={avg_precision:.4f}  Avg Recall@3={avg_recall:.4f}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
