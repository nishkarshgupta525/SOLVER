# Transcript 03: Policy question -- delivery SLA (non-metro)

### Turn 1

**User:** What is the delivery SLA for non-metro areas?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.4520 doc=`doc_delivery_sla_metro`: "Orders shipped to major metro cities are typically delivered within 2 to 4 business days."
2. score=0.3748 doc=`doc_delivery_sla_metro`: "Delivery timelines can extend during high-demand sale periods."
3. score=0.3296 doc=`doc_delivery_sla_nonmetro`: "Some remote locations may experience delays of up to 10 business days due to limited courier coverage."

**[Output-side groundedness guardrail]** top_score=0.4520 >= threshold=0.35 -> GROUNDED, answering

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "Orders shipped to major metro cities are typically delivered within 2 to 4 business days.",
  "source": "policy_kb",
  "confidence": 0.452
}
```
