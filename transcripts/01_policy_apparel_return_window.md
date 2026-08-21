# Transcript 01: Policy question -- apparel/footwear return window

### Turn 1

**User:** How many days do I have to return apparel or footwear?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.8650 doc=`doc_return_apparel_footwear`: "Apparel and footwear items can be returned within 30 days of delivery."
2. score=0.6756 doc=`doc_exchange_policy`: "Apparel and footwear items are eligible for a one-time size or color exchange within 30 days of delivery, subject to stock availability."
3. score=0.5950 doc=`doc_return_home`: "Home and furniture items can be returned within 7 days of delivery."

**[Output-side groundedness guardrail]** two signals, both required:

- Similarity score: 0.8650
- Required threshold: 0.37 -> PASS
- Scope-coverage score (weakest salient term `days`): 1.0000
- Required threshold: 0.38 -> PASS
- **Decision: ANSWERED**

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "Apparel and footwear items can be returned within 30 days of delivery.",
  "source": "policy_kb",
  "confidence": 0.865
}
```
