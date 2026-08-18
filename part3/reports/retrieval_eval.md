# Part 3 Retrieval Evaluation (Precision@3 / Recall@3, document-level)

## Query 1: "How long do I have to return a pair of shoes?"

- Relevant docs (answer key): ['doc_return_apparel_footwear']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_return_apparel_footwear', 'doc_exchange_policy', 'doc_return_home']
- True positives (retrieved ∩ relevant): ['doc_return_apparel_footwear']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 3 = 0.3333
- Recall@3 = |TP| / |relevant| = 1 / 1 = 1.0000

## Query 2: "How do I get a refund for a cash on delivery order?"

- Relevant docs (answer key): ['doc_cod_refund_timeline']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_cod_refund_timeline', 'doc_prepaid_refund_timeline', 'doc_cancellation_policy']
- True positives (retrieved ∩ relevant): ['doc_cod_refund_timeline']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 3 = 0.3333
- Recall@3 = |TP| / |relevant| = 1 / 1 = 1.0000

## Query 3: "When will my order be delivered if I live in a small town far from the city?"

- Relevant docs (answer key): ['doc_delivery_sla_nonmetro']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_delivery_sla_metro', 'doc_delivery_sla_nonmetro']
- True positives (retrieved ∩ relevant): ['doc_delivery_sla_nonmetro']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 2 = 0.5000
- Recall@3 = |TP| / |relevant| = 1 / 1 = 1.0000

## Query 4: "Can I get my furniture picked up if I want to return it?"

- Relevant docs (answer key): ['doc_return_home', 'doc_reverse_pickup_eligibility']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_return_home']
- True positives (retrieved ∩ relevant): ['doc_return_home']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 1 = 1.0000
- Recall@3 = |TP| / |relevant| = 1 / 2 = 0.5000

## Query 5: "What if my product arrives damaged or broken?"

- Relevant docs (answer key): ['doc_damaged_defective']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_damaged_defective', 'doc_return_beauty']
- True positives (retrieved ∩ relevant): ['doc_damaged_defective']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 2 = 0.5000
- Recall@3 = |TP| / |relevant| = 1 / 1 = 1.0000

## Query 6: "Can I exchange a shirt I bought for a different size?"

- Relevant docs (answer key): ['doc_exchange_policy']
- Retrieved top-3 chunks -> deduped parent docs: ['doc_exchange_policy', 'doc_return_apparel_footwear']
- True positives (retrieved ∩ relevant): ['doc_exchange_policy']
- Precision@3 = |TP| / |retrieved deduped| = 1 / 2 = 0.5000
- Recall@3 = |TP| / |relevant| = 1 / 1 = 1.0000

## Averages across all queries

- Average Precision@3 = (0.3333 + 0.3333 + 0.5000 + 1.0000 + 0.5000 + 0.5000) / 6 = 0.5278
- Average Recall@3 = (1.0000 + 1.0000 + 1.0000 + 0.5000 + 1.0000 + 1.0000) / 6 = 0.9167
