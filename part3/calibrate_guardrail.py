"""Grid-searches the two output-side groundedness thresholds against the labelled
in-scope / out-of-scope sets in part3/calibration_data.py, and writes
part3/reports/groundedness_calibration.md.

Why two signals rather than one similarity threshold:

A single chunk-similarity cut point cannot separate these two questions --

    "What is the delivery SLA for non-metro areas?"          in scope,  top score 0.4520
    "What is Flipkart's policy for lunar deliveries to Mars?" out of scope, top score 0.4593

The out-of-scope question scores *higher*, because "Flipkart / policy / deliveries" really
is close to the delivery chunks; only "lunar" and "Mars" make it unanswerable. Any single
threshold either answers the Mars question or refuses the legitimate SLA question.

The scope-coverage signal (part3/rag.py::KnowledgeBaseIndex.score_query_terms) separates
them: it embeds each salient query term against the KB's own term vocabulary and reports
the weakest match. "lunar" matches nothing in the KB; every term in the SLA question does.
A query is answered only if it clears *both* thresholds.
"""
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from part3.calibration_data import IN_SCOPE, OUT_SCOPE
from part3.rag import get_index

REPORTS_DIR = REPO_ROOT / "part3" / "reports"


def measure(index, queries: list[str]) -> list[dict]:
    rows = []
    for query in queries:
        results = index.search(query, k=3)
        top_score = results[0][1] if results else 0.0
        weakest_score, weakest_term, _ = index.score_query_terms(query)
        rows.append({
            "query": query,
            "top_score": top_score,
            "weakest_term_score": weakest_score,
            "weakest_term": weakest_term,
        })
    return rows


def grid_search(in_rows, out_rows):
    """Maximise (correctly answered + correctly refused), tie-breaking toward the widest
    margin from either threshold to the nearest misclassified-by-one-step case."""
    best = None
    for sim_t in np.arange(0.20, 0.70, 0.005):
        for term_t in np.arange(0.20, 0.60, 0.005):
            answered = sum(
                1 for r in in_rows
                if r["top_score"] >= sim_t and r["weakest_term_score"] >= term_t
            )
            refused = sum(
                1 for r in out_rows
                if not (r["top_score"] >= sim_t and r["weakest_term_score"] >= term_t)
            )
            correct = answered + refused
            # margin: how much slack the in-scope set has above each threshold
            sim_slack = min((r["top_score"] - sim_t) for r in in_rows)
            term_slack = min((r["weakest_term_score"] - term_t) for r in in_rows)
            margin = min(sim_slack, term_slack)
            key = (correct, margin)
            if best is None or key > best[0]:
                best = (key, float(sim_t), float(term_t), answered, refused)
    return best


def main() -> None:
    index = get_index()
    in_rows = measure(index, IN_SCOPE)
    out_rows = measure(index, OUT_SCOPE)

    (key, sim_t, term_t, answered, refused) = grid_search(in_rows, out_rows)
    correct, margin = key

    lines = ["# Part 3 Groundedness Guardrail Calibration\n"]
    lines.append(
        "Two signals, both required to answer. `top_score` is the cosine similarity of the "
        "best-matching KB chunk. `weakest_term_score` is the scope-coverage signal: every "
        "salient term in the query is embedded against the KB's own term vocabulary, and "
        "this is the *worst*-matching one -- it catches queries that are chunk-similar to "
        "the KB but name a concept the KB has never heard of.\n"
    )
    lines.append("## Selected thresholds\n")
    lines.append(f"- `GROUNDEDNESS_THRESHOLD` (chunk similarity) = **{sim_t:.3f}**")
    lines.append(f"- `SCOPE_TERM_THRESHOLD` (weakest salient term) = **{term_t:.3f}**")
    lines.append(
        f"- Correct decisions: **{correct}/{len(in_rows) + len(out_rows)}** "
        f"({answered}/{len(in_rows)} in-scope answered, {refused}/{len(out_rows)} out-of-scope refused)"
    )
    lines.append(f"- Smallest slack from either threshold across the in-scope set: {margin:.4f}\n")

    lines.append("## Why one threshold is not enough\n")
    sla = next((r for r in in_rows if "SLA" in r["query"]), None)
    mars = next((r for r in out_rows if "Mars" in r["query"]), None)
    if sla and mars:
        lines.append(
            f"| query | in scope? | top_score | weakest_term_score | weakest term |\n"
            f"|---|---|---|---|---|\n"
            f"| {sla['query']} | yes | {sla['top_score']:.4f} | {sla['weakest_term_score']:.4f} | `{sla['weakest_term']}` |\n"
            f"| {mars['query']} | no | {mars['top_score']:.4f} | {mars['weakest_term_score']:.4f} | `{mars['weakest_term']}` |\n"
        )
        lines.append(
            f"The out-of-scope question has the **higher** chunk similarity "
            f"({mars['top_score']:.4f} vs {sla['top_score']:.4f}), so no similarity threshold "
            f"can separate them. The scope-coverage signal does: `{mars['weakest_term']}` scores "
            f"{mars['weakest_term_score']:.4f} against the KB vocabulary, below the "
            f"{term_t:.3f} threshold.\n"
        )

    for title, rows, expected in (
        ("In-scope queries (must be ANSWERED)", in_rows, True),
        ("Out-of-scope queries (must be REFUSED)", out_rows, False),
    ):
        lines.append(f"## {title}\n")
        lines.append("| query | top_score | weakest_term_score | weakest term | decision | correct |")
        lines.append("|---|---|---|---|---|---|")
        for r in rows:
            grounded = r["top_score"] >= sim_t and r["weakest_term_score"] >= term_t
            decision = "ANSWERED" if grounded else "REFUSED"
            ok = "yes" if grounded == expected else "**NO**"
            lines.append(
                f"| {r['query']} | {r['top_score']:.4f} | {r['weakest_term_score']:.4f} "
                f"| `{r['weakest_term']}` | {decision} | {ok} |"
            )
        lines.append("")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "groundedness_calibration.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"selected GROUNDEDNESS_THRESHOLD={sim_t:.3f} SCOPE_TERM_THRESHOLD={term_t:.3f}")
    print(f"correct {correct}/{len(in_rows) + len(out_rows)} "
          f"(answered {answered}/{len(in_rows)}, refused {refused}/{len(out_rows)})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
