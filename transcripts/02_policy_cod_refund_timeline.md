# Transcript 02: Policy question -- COD refund timeline

### Turn 1

**User:** How long does a COD refund take to process?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.8721 doc=`doc_cod_refund_timeline`: "COD refunds typically take 7 to 10 business days from the date reverse pickup is completed."
2. score=0.6519 doc=`doc_cod_refund_timeline`: "For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account after the returned item passes a quality check."
3. score=0.5836 doc=`doc_cod_refund_timeline`: "Customers must share valid bank account details for the COD refund to be processed."

**[Output-side groundedness guardrail]** top_score=0.8721 >= threshold=0.35 -> GROUNDED, answering

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "COD refunds typically take 7 to 10 business days from the date reverse pickup is completed.",
  "source": "policy_kb",
  "confidence": 0.8721
}
```
