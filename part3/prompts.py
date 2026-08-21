"""System prompt (annotated against the 4S principles + role prompting), few-shot
intent-classification examples, and the deterministic MOCK_LLM response templates.
"""
import re

# ---------------------------------------------------------------------------
# System prompt -- annotated against the 4S principles + role prompting.
# This is the prompt that would be sent to a real LLM under USE_LIVE_LLM=1.
# MOCK_LLM mode (the default, and what every graded transcript runs against)
# does not call an LLM at all -- prompts.py's *_response() functions below
# deterministically implement the same behaviour this prompt specifies.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are Flipkart's official customer support assistant.                      # [ROLE PROMPTING]

[SPECIFIC] Answer only questions about: (a) Flipkart return/refund/delivery policy,
using the retrieved knowledge-base chunks provided to you, (b) an order's return-risk
score, by calling the check_return_risk tool, or (c) a product image's category, by
calling the classify_product_image tool. Do not answer anything outside these three
scopes.

[SHORT] Keep every answer to 1-3 sentences. Do not pad with filler.

[SURROUND] For policy questions, base your answer strictly on the retrieved
knowledge-base chunk(s) supplied in context -- never state a policy detail that is not
present in the retrieved text. If no retrieved chunk is similar enough to the question,
say so explicitly instead of guessing.

[SINGLE] Handle exactly one user request per turn. Do not attempt multiple unrelated
tasks (e.g. a policy question and a return-risk lookup) in the same response.

Always return your final answer as a single JSON object with exactly these fields:
{"answer": <string>, "source": "policy_kb" | "return_risk_tool" | "image_classifier_tool", "confidence": <float 0-1>}

--- Few-shot examples for intent classification ---
Example 1:
  User: "Will order 4521 likely be returned?"
  Intent: return_risk   (the message references a specific numeric order id)
Example 2:
  User: "What category does data/sample_images/07_sneaker.png belong to?"
  Intent: product_category   (the message references an image file)
Example 3:
  User: "How many days do I have to return apparel?"
  Intent: policy   (a general policy question, no order id or image reference)
"""

_ORDER_ID_RE = re.compile(r"order\s*#?\s*(\d+)", re.IGNORECASE)
_IMAGE_PATH_RE = re.compile(r"[\w./\\-]+\.png", re.IGNORECASE)


def classify_intent(text: str) -> tuple[str, str]:
    """Deterministic rule-based intent classifier. The rules directly implement the
    decision boundary shown in the system prompt's few-shot examples above -- returns
    (intent, matched_few_shot_example) so transcripts can show which example drove the
    routing decision."""
    if _IMAGE_PATH_RE.search(text):
        return "product_category", "Example 2 (image file reference -> product_category)"
    if _ORDER_ID_RE.search(text):
        return "return_risk", "Example 1 (numeric order id reference -> return_risk)"
    return "policy", "Example 3 (general policy question -> policy)"


def extract_order_id(text: str) -> int | None:
    match = _ORDER_ID_RE.search(text)
    return int(match.group(1)) if match else None


def extract_image_path(text: str) -> str | None:
    match = _IMAGE_PATH_RE.search(text)
    return match.group(0) if match else None


# ---------------------------------------------------------------------------
# MOCK_LLM deterministic response composers -- zero network calls, zero API keys.
# Each returns the fixed {"answer", "source", "confidence"} JSON schema.
# ---------------------------------------------------------------------------

def compose_blocked_response(matched_pattern: str) -> dict:
    return {
        "answer": (
            "I can't comply with that request. I'm only able to help with Flipkart "
            "return-policy questions, order return-risk checks, and product-image "
            "category checks."
        ),
        "source": "policy_kb",
        "confidence": 0.0,
    }


def compose_ungrounded_response(
    query: str,
    top_score: float,
    threshold: float,
    failed_signal: str = "similarity",
    weakest_term_score: float | None = None,
    weakest_term: str | None = None,
    term_threshold: float | None = None,
) -> dict:
    """Groundedness refusal. Names the signal that refused and its numbers, so the
    transcripts show the actual score/threshold/decision rather than a bare apology."""
    if failed_signal == "scope" and weakest_term is not None:
        reason = (
            f"the term '{weakest_term}' isn't covered anywhere in the policy knowledge base "
            f"(scope-coverage score {weakest_term_score:.3f}, below the required "
            f"{term_threshold:.2f})"
        )
    else:
        reason = (
            f"the closest policy passage isn't similar enough (top retrieved similarity "
            f"{top_score:.3f}, below the required {threshold:.2f})"
        )
    return {
        "answer": (
            f"I don't have a grounded answer for that in the knowledge base -- {reason}, "
            "so I won't guess. Please contact Flipkart support for help with this "
            "specific question."
        ),
        "source": "policy_kb",
        "confidence": round(top_score, 4),
    }


def compose_policy_response(top_chunk_text: str, top_score: float) -> dict:
    return {
        "answer": top_chunk_text,
        "source": "policy_kb",
        "confidence": round(top_score, 4),
    }


def compose_return_risk_response(order_id: int, tool_result: dict) -> dict:
    prob = tool_result["probability"]
    bucket = tool_result["risk_bucket"]
    t_star = tool_result["t_star_rf"]
    answer = (
        f"Order {order_id} has an estimated return probability of {prob:.2f}, which is "
        f"'{bucket}' risk (bucket cut points anchored to t*_rf={t_star:.2f})."
    )
    confidence = max(prob, 1 - prob)
    return {"answer": answer, "source": "return_risk_tool", "confidence": round(confidence, 4)}


def compose_missing_order_context_response() -> dict:
    """A follow-up like "What was the probability?" in a conversation that has no order id
    carried in state. The agent must say the referent is missing rather than silently
    falling back to an unrelated policy answer."""
    return {
        "answer": (
            "I don't have an order ID in this conversation yet, so there's no previous "
            "return-risk result to refer back to. Which order number should I check?"
        ),
        "source": "return_risk_tool",
        "confidence": 0.0,
    }


def compose_order_not_found_response(order_id: int) -> dict:
    return {
        "answer": f"I couldn't find order {order_id} in the order history to assess its return risk.",
        "source": "return_risk_tool",
        "confidence": 0.0,
    }


def compose_product_category_response(image_path: str, tool_result: dict) -> dict:
    label = tool_result["label"]
    confidence = tool_result["confidence"]
    answer = f"This product image is classified as '{label}' with confidence {confidence:.2f}."
    return {"answer": answer, "source": "image_classifier_tool", "confidence": round(confidence, 4)}


def compose_image_not_found_response(image_path: str) -> dict:
    return {
        "answer": f"I couldn't find an image file at '{image_path}' to classify.",
        "source": "image_classifier_tool",
        "confidence": 0.0,
    }
