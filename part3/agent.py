"""The LangGraph support agent: >=4 nodes, >=1 conditional edge, short-term
conversational state carried across turns within a Conversation, MOCK_LLM by default.
"""
import pathlib
import re
import sys
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part3.guardrails import (
    GROUNDEDNESS_THRESHOLD,
    SCOPE_TERM_THRESHOLD,
    check_groundedness,
    check_prompt_injection,
)
from part3.order_lookup import get_order_features
from part3.prompts import (
    classify_intent,
    compose_blocked_response,
    compose_image_not_found_response,
    compose_missing_order_context_response,
    compose_order_not_found_response,
    compose_policy_response,
    compose_product_category_response,
    compose_return_risk_response,
    compose_ungrounded_response,
    extract_image_path,
    extract_order_id,
)
from part3.rag import get_index
from part3.tools import check_return_risk, classify_product_image

# A return-risk follow-up is identified by risk-specific vocabulary, deliberately NOT by
# the word "return": policy questions say "return" constantly ("What is the return window
# for electronics?", "Can I get my furniture picked up if I want to return it?"), so keying
# on it would misroute those to the return-risk tool.
_RISK_TERM_RE = re.compile(r"\b(risk|risky|probability|likelihood|odds)\b", re.IGNORECASE)
# Anaphoric references, recorded so transcripts can show *why* a turn read as a follow-up.
# Not required to trigger one -- "What was the probability?" contains no anaphor.
_ANAPHORA_RE = re.compile(
    r"\b(that order|same order|this order|that one|again|previous|earlier|last one)\b",
    re.IGNORECASE,
)


class AgentState(TypedDict, total=False):
    user_input: str
    carried_last_order_id: Optional[int]

    blocked: bool
    blocked_reason: Optional[str]

    intent: str
    intent_matched_example: str
    order_id: Optional[int]
    image_path: Optional[str]

    retrieved: list
    top_score: Optional[float]
    weakest_term_score: Optional[float]
    weakest_term: Optional[str]
    grounded: Optional[bool]
    groundedness_failed_signal: Optional[str]

    missing_order_context: bool

    tool_result: Optional[dict]

    response: dict
    new_last_order_id: Optional[int]


# ---------------------------------------------------------------------------
# Node 1: input-side guardrail (prompt-injection filter)
# ---------------------------------------------------------------------------
def guardrail_input_node(state: AgentState) -> dict:
    blocked, pattern = check_prompt_injection(state["user_input"])
    return {"blocked": blocked, "blocked_reason": pattern}


def route_after_guardrail(state: AgentState) -> str:
    return "blocked" if state["blocked"] else "intent"


# ---------------------------------------------------------------------------
# Node 2: intent classification (+ entity extraction, with multi-turn context)
# ---------------------------------------------------------------------------
def intent_node(state: AgentState) -> dict:
    text = state["user_input"]
    intent, matched_example = classify_intent(text)

    order_id = extract_order_id(text)
    image_path = extract_image_path(text) if intent == "product_category" else None

    missing_order_context = False
    if intent == "policy" and order_id is None:
        carried = state.get("carried_last_order_id")
        is_risk_followup = bool(_RISK_TERM_RE.search(text))
        anaphor = _ANAPHORA_RE.search(text)
        if is_risk_followup and carried is not None:
            intent = "return_risk"
            order_id = carried
            matched_example = (
                "Example 1 (context carry-over: no explicit order id this turn"
                + (f", anaphoric reference {anaphor.group(0)!r}" if anaphor else "")
                + f", reused order id {carried} carried from an earlier turn in this "
                "conversation)"
            )
        elif is_risk_followup:
            # Same phrasing, but this conversation has no order id in state. Say so
            # explicitly instead of falling through to an unrelated policy answer.
            intent = "return_risk"
            missing_order_context = True
            matched_example = (
                "Example 1 (return-risk follow-up phrasing, but no order id in this "
                "conversation's state -- nothing to refer back to)"
            )

    return {
        "intent": intent,
        "intent_matched_example": matched_example,
        "order_id": order_id,
        "image_path": image_path,
        "missing_order_context": missing_order_context,
    }


def route_after_intent(state: AgentState) -> str:
    if state["intent"] == "policy":
        return "rag"
    return "tool"


# ---------------------------------------------------------------------------
# Node 3a: RAG retrieval node
# ---------------------------------------------------------------------------
def rag_retrieval_node(state: AgentState) -> dict:
    index = get_index()
    results = index.search(state["user_input"], k=3)
    retrieved = [{"doc_id": c.doc_id, "doc_title": c.doc_title, "text": c.text, "score": score}
                 for c, score in results]
    top_score = retrieved[0]["score"] if retrieved else 0.0

    weakest_term_score, weakest_term, _ = index.score_query_terms(state["user_input"])
    grounded, failed_signal = check_groundedness(top_score, weakest_term_score)

    return {
        "retrieved": retrieved,
        "top_score": top_score,
        "weakest_term_score": weakest_term_score,
        "weakest_term": weakest_term,
        "grounded": grounded,
        "groundedness_failed_signal": failed_signal,
    }


# ---------------------------------------------------------------------------
# Node 3b: tool-calling node
# ---------------------------------------------------------------------------
def tool_calling_node(state: AgentState) -> dict:
    if state["intent"] == "return_risk":
        if state.get("missing_order_context"):
            return {"tool_result": None}
        order_id = state["order_id"]
        if order_id is None:
            return {"tool_result": None}
        features = get_order_features(order_id)
        if features is None:
            return {"tool_result": None}
        result = check_return_risk(features)
        return {"tool_result": result}

    if state["intent"] == "product_category":
        image_path = state["image_path"]
        if image_path is None:
            return {"tool_result": None}
        resolved_path = pathlib.Path(image_path)
        if not resolved_path.exists():
            candidate = pathlib.Path(__file__).resolve().parent.parent / "data" / "sample_images" / resolved_path.name
            resolved_path = candidate
        if not resolved_path.exists():
            return {"tool_result": None}
        result = classify_product_image(str(resolved_path))
        return {"tool_result": result}

    return {"tool_result": None}


# ---------------------------------------------------------------------------
# Node 4: response generation (MOCK_LLM, deterministic)
# ---------------------------------------------------------------------------
def response_generation_node(state: AgentState) -> dict:
    new_last_order_id = state.get("carried_last_order_id")

    if state["blocked"]:
        response = compose_blocked_response(state["blocked_reason"])
        return {"response": response, "new_last_order_id": new_last_order_id}

    if state["intent"] == "policy":
        top_score = state["top_score"] or 0.0
        if not state.get("grounded"):
            response = compose_ungrounded_response(
                state["user_input"],
                top_score,
                GROUNDEDNESS_THRESHOLD,
                failed_signal=state.get("groundedness_failed_signal") or "similarity",
                weakest_term_score=state.get("weakest_term_score"),
                weakest_term=state.get("weakest_term"),
                term_threshold=SCOPE_TERM_THRESHOLD,
            )
        else:
            top_chunk = state["retrieved"][0]
            response = compose_policy_response(top_chunk["text"], top_score)
        return {"response": response, "new_last_order_id": new_last_order_id}

    if state["intent"] == "return_risk":
        order_id = state["order_id"]
        tool_result = state["tool_result"]
        if state.get("missing_order_context"):
            response = compose_missing_order_context_response()
        elif order_id is None:
            response = compose_missing_order_context_response()
        elif tool_result is None:
            response = compose_order_not_found_response(order_id)
        else:
            response = compose_return_risk_response(order_id, tool_result)
            new_last_order_id = order_id
        return {"response": response, "new_last_order_id": new_last_order_id}

    if state["intent"] == "product_category":
        image_path = state["image_path"]
        tool_result = state["tool_result"]
        if tool_result is None:
            response = compose_image_not_found_response(image_path or "<none>")
        else:
            response = compose_product_category_response(image_path, tool_result)
        return {"response": response, "new_last_order_id": new_last_order_id}

    response = compose_ungrounded_response(state["user_input"], 0.0, GROUNDEDNESS_THRESHOLD)
    return {"response": response, "new_last_order_id": new_last_order_id}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("guardrail_input", guardrail_input_node)
    graph.add_node("intent", intent_node)
    graph.add_node("rag_retrieval", rag_retrieval_node)
    graph.add_node("tool_calling", tool_calling_node)
    graph.add_node("response_generation", response_generation_node)

    graph.add_edge(START, "guardrail_input")
    graph.add_conditional_edges(
        "guardrail_input", route_after_guardrail,
        {"blocked": "response_generation", "intent": "intent"},
    )
    graph.add_conditional_edges(
        "intent", route_after_intent,
        {"rag": "rag_retrieval", "tool": "tool_calling"},
    )
    graph.add_edge("rag_retrieval", "response_generation")
    graph.add_edge("tool_calling", "response_generation")
    graph.add_edge("response_generation", END)
    return graph.compile()


_COMPILED_GRAPH = None


def get_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_graph()
    return _COMPILED_GRAPH


class Conversation:
    """Wraps the compiled graph with short-term state carried across turns
    (currently: the last order id discussed). A fresh Conversation() starts with
    that state absent, demonstrating correct reset behaviour."""

    def __init__(self):
        self.graph = get_graph()
        self.last_order_id: Optional[int] = None
        self.turns: list[dict] = []

    def send(self, user_input: str) -> dict:
        initial_state: AgentState = {
            "user_input": user_input,
            "carried_last_order_id": self.last_order_id,
        }
        result = self.graph.invoke(initial_state)
        self.last_order_id = result.get("new_last_order_id")
        self.turns.append({"user_input": user_input, "state": result})
        return result
