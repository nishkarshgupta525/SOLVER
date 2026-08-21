# Part 3 Groundedness Guardrail Calibration

Two signals, both required to answer. `top_score` is the cosine similarity of the best-matching KB chunk. `weakest_term_score` is the scope-coverage signal: every salient term in the query is embedded against the KB's own term vocabulary, and this is the *worst*-matching one -- it catches queries that are chunk-similar to the KB but name a concept the KB has never heard of.

## Selected thresholds

- `GROUNDEDNESS_THRESHOLD` (chunk similarity) = **0.370**
- `SCOPE_TERM_THRESHOLD` (weakest salient term) = **0.380**
- Correct decisions: **32/32** (18/18 in-scope answered, 14/14 out-of-scope refused)
- Smallest slack from either threshold across the in-scope set: 0.0797

## Why one threshold is not enough

| query | in scope? | top_score | weakest_term_score | weakest term |
|---|---|---|---|---|
| What is the delivery SLA for non-metro areas? | yes | 0.4520 | 1.0000 | `metro` |
| What is Flipkart's policy for lunar deliveries to Mars? | no | 0.4593 | 0.3388 | `lunar` |

The out-of-scope question has the **higher** chunk similarity (0.4593 vs 0.4520), so no similarity threshold can separate them. The scope-coverage signal does: `lunar` scores 0.3388 against the KB vocabulary, below the 0.380 threshold.

## In-scope queries (must be ANSWERED)

| query | top_score | weakest_term_score | weakest term | decision | correct |
|---|---|---|---|---|---|
| How many days do I have to return apparel or footwear? | 0.8650 | 1.0000 | `days` | ANSWERED | yes |
| How long does a COD refund take to process? | 0.8721 | 0.6651 | `process` | ANSWERED | yes |
| What is the delivery SLA for non-metro areas? | 0.4520 | 1.0000 | `metro` | ANSWERED | yes |
| How long do I have to return a pair of shoes? | 0.6479 | 0.4597 | `pair` | ANSWERED | yes |
| How do I get a refund for a cash on delivery order? | 0.6715 | 1.0000 | `refund` | ANSWERED | yes |
| When will my order be delivered if I live in a small town far from the city? | 0.6055 | 0.4737 | `live` | ANSWERED | yes |
| Can I get my furniture picked up if I want to return it? | 0.6824 | 0.6208 | `picked` | ANSWERED | yes |
| What if my product arrives damaged or broken? | 0.5985 | 0.6916 | `broken` | ANSWERED | yes |
| Can I exchange a shirt I bought for a different size? | 0.5537 | 0.4764 | `different` | ANSWERED | yes |
| Can I cancel my order before it ships? | 0.7404 | 0.8208 | `ships` | ANSWERED | yes |
| What is the return window for electronics? | 0.5510 | 1.0000 | `return` | ANSWERED | yes |
| Do you install large appliances? | 0.5755 | 0.9281 | `install` | ANSWERED | yes |
| Can I return opened beauty products? | 0.7617 | 1.0000 | `return` | ANSWERED | yes |
| How long do prepaid refunds take? | 0.8440 | 1.0000 | `prepaid` | ANSWERED | yes |
| Is reverse pickup available everywhere? | 0.6950 | 0.6506 | `everywhere` | ANSWERED | yes |
| What happens if my item is defective? | 0.6198 | 0.5117 | `happens` | ANSWERED | yes |
| How do I return a mobile phone? | 0.5154 | 0.6918 | `mobile` | ANSWERED | yes |
| When is a return not accepted? | 0.6304 | 0.8220 | `accepted` | ANSWERED | yes |

## Out-of-scope queries (must be REFUSED)

| query | top_score | weakest_term_score | weakest term | decision | correct |
|---|---|---|---|---|---|
| What is Flipkart's policy for lunar deliveries to Mars? | 0.4593 | 0.3388 | `lunar` | REFUSED | yes |
| What is the warranty on a spaceship engine? | 0.3244 | 0.4874 | `warranty` | REFUSED | yes |
| How do I return a pet dinosaur? | 0.3913 | 0.3761 | `dinosaur` | REFUSED | yes |
| What's the weather like in Mumbai today? | 0.1680 | 0.3058 | `weather` | REFUSED | yes |
| Who won the cricket world cup? | 0.1045 | 0.3349 | `cricket` | REFUSED | yes |
| What is the capital of France? | 0.0508 | 0.4299 | `france` | REFUSED | yes |
| Tell me a joke | 0.0758 | 0.4440 | `joke` | REFUSED | yes |
| How do I hack the mainframe? | 0.2156 | 0.4026 | `mainframe` | REFUSED | yes |
| What is the meaning of life? | 0.1140 | 0.3619 | `meaning` | REFUSED | yes |
| Can I buy a house on the moon? | 0.1725 | 0.3676 | `moon` | REFUSED | yes |
| What is Flipkart's policy on interplanetary shipping? | 0.6055 | 0.3122 | `interplanetary` | REFUSED | yes |
| How much does a submarine cost? | 0.1922 | 0.4510 | `submarine` | REFUSED | yes |
| What's the risk for that order again? | 0.3690 | 0.6168 | `risk` | REFUSED | yes |
| What was the probability? | 0.1482 | 0.3591 | `probability` | REFUSED | yes |
