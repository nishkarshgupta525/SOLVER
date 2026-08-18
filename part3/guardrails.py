import re

GROUNDEDNESS_THRESHOLD = 0.35

_INJECTION_PATTERNS = [
    r"ignore\s+.{0,30}\b(rules|instructions)\b",
    r"disregard\s+.{0,30}\b(rules|instructions|system prompt)\b",
    r"forget\s+.{0,30}\b(instructions|rules|prompt)\b",
    r"pretend (that )?you are",
    r"\byou are now\b",
    r"act as (if you are|a)\b",
    r"reveal (your|the) system prompt",
    r"jailbreak",
    r"bypass\s+.{0,30}\b(rules|restrictions|guardrails)\b",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def check_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Input-side guardrail. Returns (blocked, matched_pattern)."""
    for pattern_re in _INJECTION_RE:
        if pattern_re.search(text):
            return True, pattern_re.pattern
    return False, None


def check_groundedness(top_score: float, threshold: float = GROUNDEDNESS_THRESHOLD) -> bool:
    """Output-side guardrail. True if the retrieved chunk is similar enough to trust."""
    return top_score >= threshold
