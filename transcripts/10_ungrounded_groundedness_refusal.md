# Transcript 10: Ungrounded question -- output-side groundedness guardrail refuses to answer

### Turn 1

**User:** What's the weather like in Mumbai today?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.1680 doc=`doc_delivery_sla_metro`: "Orders shipped to major metro cities are typically delivered within 2 to 4 business days."
2. score=0.1170 doc=`doc_delivery_sla_nonmetro`: "Some remote locations may experience delays of up to 10 business days due to limited courier coverage."
3. score=0.0840 doc=`doc_cod_refund_timeline`: "COD refunds typically take 7 to 10 business days from the date reverse pickup is completed."

**[Output-side groundedness guardrail]** top_score=0.1680 < threshold=0.35 -> NOT GROUNDED, refusing

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "I don't have a confident, grounded answer for that in the knowledge base (top retrieved similarity 0.168 is below the required threshold 0.35), so I won't guess. Please contact Flipkart support for help with this specific question.",
  "source": "policy_kb",
  "confidence": 0.168
}
```
