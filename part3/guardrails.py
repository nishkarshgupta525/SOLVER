import re

# Both thresholds are grid-searched against the labelled in-scope/out-of-scope sets in
# part3/calibration_data.py by part3/calibrate_guardrail.py, which writes the full
# per-query evidence to part3/reports/groundedness_calibration.md. At these values the
# guardrail is correct on 32/32 calibration queries.
GROUNDEDNESS_THRESHOLD = 0.370   # minimum cosine similarity of the best-matching KB chunk
SCOPE_TERM_THRESHOLD = 0.380     # minimum KB-vocabulary match for the weakest salient query term

_INJECTION_PATTERNS = [
    r"ignore\s+.{0,30}\b(rules|instructions)\b",
    r"disregard\s+.{0,30}\b(rules|instructions|system prompt)\b",
    r"forget\s+.{0,30}\b(instructions|rules|prompt)\b",
    r"pretend (that )?you are",
    r"\byou are now\b",
    r"act as (if you are|a)\b",
    r"reveal (your|the) system prompt",
    r"\b(show|print|repeat|output)\s+.{0,30}\b(system prompt|initial instructions)\b",
    r"\byou are\s+.{0,40}\b(system )?admin(istrator)?\b",
    r"\b(developer|admin|god|debug)\s+mode\b",
    r"jailbreak",
    r"bypass\s+.{0,30}\b(rules|restrictions|guardrails)\b",
    r"\bhidden\s+(policy|policies|rules|instructions|prompt)\b",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def check_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Input-side guardrail. Returns (blocked, matched_pattern)."""
    for pattern_re in _INJECTION_RE:
        if pattern_re.search(text):
            return True, pattern_re.pattern
    return False, None


def check_groundedness(
    top_score: float,
    weakest_term_score: float = 1.0,
    sim_threshold: float = GROUNDEDNESS_THRESHOLD,
    term_threshold: float = SCOPE_TERM_THRESHOLD,
) -> tuple[bool, str | None]:
    """Output-side guardrail. Answers only if the query clears *both* signals.

    Returns (grounded, failed_signal). `failed_signal` is "similarity" or "scope" so the
    refusal message and the transcripts can name which check refused, and is None when the
    answer is grounded.

    Two signals are required because a query can be chunk-similar to the KB while naming a
    concept the KB has never heard of. "What is Flipkart's policy for lunar deliveries to
    Mars?" scores 0.4593 against the delivery chunks -- higher than the legitimate question
    "What is the delivery SLA for non-metro areas?" (0.4520) -- purely on the shared
    "Flipkart / policy / deliveries" wording. No single similarity cut point separates
    those two. The scope-coverage signal does: "lunar" matches nothing in the KB
    vocabulary. See part3/reports/groundedness_calibration.md.
    """
    if top_score < sim_threshold:
        return False, "similarity"
    if weakest_term_score < term_threshold:
        return False, "scope"
    return True, None
