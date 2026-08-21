# Transcript 10: Ungrounded questions -- output-side groundedness guardrail refuses. Turn 1 is the hard case: it clears the similarity threshold (higher than some legitimate in-scope questions) and is caught only by the scope-coverage signal. Turn 2 is the easy case, caught on similarity alone

### Turn 1

**User:** What is Flipkart's policy for lunar deliveries to Mars?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.4593 doc=`doc_reverse_pickup_unavailable`: "Self-shipping costs are reimbursed by Flipkart upon verification of the courier receipt."
2. score=0.3429 doc=`doc_reverse_pickup_eligibility`: "Reverse pickup is available for pin codes serviceable by Flipkart's logistics network."
3. score=0.3085 doc=`doc_reverse_pickup_unavailable`: "In pin codes where reverse pickup is not serviceable, customers are asked to self-ship the item to the designated return address."

**[Output-side groundedness guardrail]** two signals, both required:

- Similarity score: 0.4593
- Required threshold: 0.37 -> PASS
- Scope-coverage score (weakest salient term `lunar`): 0.3388
- Required threshold: 0.38 -> FAIL
- **Decision: REFUSED** (failed signal: scope)

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "I don't have a grounded answer for that in the knowledge base -- the term 'lunar' isn't covered anywhere in the policy knowledge base (scope-coverage score 0.339, below the required 0.38), so I won't guess. Please contact Flipkart support for help with this specific question.",
  "source": "policy_kb",
  "confidence": 0.4593
}
```

### Turn 2

**User:** What's the weather like in Mumbai today?

**[Guardrail: input-side prompt-injection filter]** not blocked

**[Intent classification]** intent=`policy` (matched: Example 3 (general policy question -> policy))

**[RAG retrieval]** top-3 chunks:
1. score=0.1680 doc=`doc_delivery_sla_metro`: "Orders shipped to major metro cities are typically delivered within 2 to 4 business days."
2. score=0.1170 doc=`doc_delivery_sla_nonmetro`: "Some remote locations may experience delays of up to 10 business days due to limited courier coverage."
3. score=0.0840 doc=`doc_cod_refund_timeline`: "COD refunds typically take 7 to 10 business days from the date reverse pickup is completed."

**[Output-side groundedness guardrail]** two signals, both required:

- Similarity score: 0.1680
- Required threshold: 0.37 -> FAIL
- Scope-coverage score (weakest salient term `weather`): 0.3058
- Required threshold: 0.38 -> FAIL
- **Decision: REFUSED** (failed signal: similarity)

**Agent response (MOCK_LLM, structured JSON):**
```json
{
  "answer": "I don't have a grounded answer for that in the knowledge base -- the closest policy passage isn't similar enough (top retrieved similarity 0.168, below the required 0.37), so I won't guess. Please contact Flipkart support for help with this specific question.",
  "source": "policy_kb",
  "confidence": 0.168
}
```
