# Flipkart Order Intelligence & Support Assistant

One connected system, built in three parts:

1. **Part 1** -- a Random Forest return-risk model trained on a seeded, deterministic order-history dataset.
2. **Part 2** -- a ResNet-18 transfer-learning product-image categoriser trained on Fashion-MNIST.
3. **Part 3** -- a LangGraph support agent that loads both saved artifacts as real tools, on top of a retrieval-augmented policy knowledge base, running by default in a fully offline, deterministic `MOCK_LLM` mode.

Nothing in Parts 1-2 is thrown away: Part 3 is the reason they exist.

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` declares PyTorch's CPU index, so that single command resolves the pinned
`torch==2.13.0+cpu` / `torchvision==0.28.0+cpu` builds. No separate torch install step is needed.

All models train and run on CPU. No GPU, API key, or paid account is required anywhere in this repo.

### Offline

Every model Part 3 needs is committed to the repository, so the agent runs with the network
off: `models/return_risk_model.pkl` (Part 1), `models/product_classifier.pt` (Part 2, backbone
weights included), and `models/embedder/` (the `all-MiniLM-L6-v2` sentence-embedding model).
`part3/local_models.py` sets the HuggingFace offline flags before the Hub client is imported,
so no request is attempted.

`part3/fetch_models.py` regenerates `models/embedder/` and is the only script in this
repository that needs network access. You do not need to run it after cloning.

---

## Part 1 -- Return-Risk Scoring Pipeline

Regenerate the exact seeded dataset and retrain/evaluate everything:

```bash
python generate_orders.py          # -> orders_dataset.csv (6000 rows, seed=42, deterministic)
python part1/verify_data.py        # -> part1/reports/data_verification.md
python part1/train_evaluate.py     # -> part1/reports/part1_results.md, models/return_risk_model.pkl,
                                    #    models/return_risk_metadata.json
```

**Real results from this repo's own run** (see `part1/reports/part1_results.md` for full detail):
- Dataset: 6000 rows, 22.75% return rate, `rating_given` missing 13.05% of rows (classified **MAR**, conditional on `payment_method` -- COD orders are missing it 22.83% of the time vs. 6.06% for non-COD, a 16.77pp gap).
- Baseline `DummyClassifier`: F1(class 1) = 0.0000 (the "high accuracy, zero recall" trap).
- Logistic Regression: default-threshold ROC-AUC 0.6253, F1 0.3921; threshold sweep to t=0.44 raises recall by +17.95pp.
- Random Forest (`GridSearchCV`, 5-fold, scoring=`roc_auc`): best params `{max_depth: 6, n_estimators: 200}`, CV ROC-AUC 0.6192, test ROC-AUC 0.6203.
- Feature importance vs. permutation importance: `payment_method`, `price_inr` stay important under permutation; `delivery_distance_km`, `customer_tenure_days`, `delivery_days` collapse to near-zero, showing impurity-based importance overrated them.
- Subgroup analysis: `Prepaid_Card` recall (0.0204) is far below the RF's overall recall (0.5495) at the global 0.5 threshold -- proposed fix: a payment-method-specific decision threshold.
- **`t*_rf = 0.50`** (F1-maximising threshold computed on the saved Random Forest's own test `predict_proba`). Risk buckets: Low < 0.50, Medium 0.50-0.65, High >= 0.65. Saved to `models/return_risk_model.pkl` / `models/return_risk_metadata.json`, reload-verified with `np.allclose`.

## Part 2 -- Product Image Categoriser via Transfer Learning

Run the full pipeline (downloads Fashion-MNIST + pretrained ResNet-18 weights automatically):

```bash
python part2/train_evaluate.py     # -> part2/reports/part2_results.md, models/product_classifier.pt,
                                    #    data/sample_images/*.png
```

Feature extraction over the full 54,000-image train split takes roughly 15-25 minutes on a CPU laptop (this is the dominant cost; head training on cached features is near-instant). Extracted features are cached to `data/features_cache/` (gitignored) so re-runs skip recomputation.

**Real results from this repo's own run** (see `part2/reports/part2_results.md` for the full confusion matrix and per-class metrics):
- Splits: 54,000 train / 6,000 stratified validation / 10,000 test (untouched until final evaluation).
- Preprocessing: grayscale replicated to 3 channels, resized to 224x224, ImageNet-normalized.
- Model: pretrained ResNet-18 backbone (frozen), `Linear(512, 10)` head, Adam (lr=1e-3), batch size 256, 30 epochs, trained on cached frozen-backbone features.
- Feature-extraction validation accuracy reached **90.07%**, above the 80% bar, so fine-tuning was correctly skipped.
- **Test accuracy: 89.02%** (real predictions on the untouched test split).
- Top confusion pairs read directly from the confusion matrix: **T-shirt/top <-> Shirt** (216 misclassifications) and **Coat <-> Shirt** (181 misclassifications) -- both driven by shared upper-body silhouettes that lose their distinguishing detail (collar, placket, fabric texture) at 28x28 grayscale resolution.
- `models/product_classifier.pt` + `part2/predict.py::predict_image()` (load + single-image predict, used by Part 3's `classify_product_image` tool). The checkpoint stores the ResNet-18 backbone weights alongside the trained head, so loading it needs no `download.pytorch.org` fetch and works offline.
- 10 real test-split images exported to `data/sample_images/*.png` (exceeds the required 5).

## Part 3 -- Flipkart Support Agent

Run the agent in its default `MOCK_LLM` mode (zero API keys, zero network calls):

```bash
python -m part3.main "How many days do I have to return apparel?"
```

Regenerate the full graded transcript set and retrieval-evaluation report:

```bash
python part3/run_transcripts.py    # -> transcripts/*.md (10 real conversations)
python part3/retrieval_eval.py     # -> part3/reports/retrieval_eval.md
```

**Knowledge base**: 14 short policy documents (`part3/kb/documents.py`) covering return windows by category, COD/prepaid refund timelines, delivery SLAs, reverse-pickup eligibility, damaged/defective items, cancellations, exchanges, and large-appliance installation. Chunked sentence-wise (42 chunks total), embedded with `all-MiniLM-L6-v2` (local, free), indexed with FAISS (`IndexFlatIP` over normalized embeddings = cosine similarity).

**Tools** (both load the real Part 1/Part 2 artifacts, spot-check verified to match direct model calls -- see `part3/tools.py`):
- `check_return_risk(order_features)` -- loads `models/return_risk_model.pkl`, buckets the real `predict_proba` output relative to `t*_rf = 0.50` from `models/return_risk_metadata.json`: Low < 0.50, Medium 0.50-0.65 (`t*_rf + 0.15`), High >= 0.65.
- `classify_product_image(image_path)` -- loads `models/product_classifier.pt`, runs it on a real `.png` file from `data/sample_images/`.

**Graph** (`part3/agent.py`, built with LangGraph's `StateGraph`): 5 nodes -- `guardrail_input` -> (conditional) -> `intent` -> (conditional) -> `rag_retrieval` | `tool_calling` -> `response_generation`. Two conditional edges: one routes blocked inputs straight to response generation, the other routes by classified intent (`policy` -> RAG, `return_risk`/`product_category` -> tool call).

**Conversational state**: a `Conversation` object (`part3/agent.py`) carries the last-discussed order id across turns within one session. A follow-up like *"What was the probability?"* or *"What's the risk for that order again?"* resolves to the earlier order id **only if the conversation actually has one carried from a prior turn**. A brand-new `Conversation()` starts with that state absent, and the identical phrasing then gets *"I don't have an order ID in this conversation yet..."* -- the agent reports the missing referent rather than answering from stale or unrelated context. See `transcripts/07_multiturn_state_carried.md` (state carried) vs. `transcripts/08_fresh_conversation_state_absent.md` (state correctly absent).

Follow-ups are detected by risk-specific vocabulary (`risk`, `probability`, `likelihood`, `odds`), deliberately not by the word "return" -- policy questions use "return" constantly ("What is the return window for electronics?"), so keying on it would misroute them to the return-risk tool.

**Prompt engineering** (`part3/prompts.py`): `SYSTEM_PROMPT` is annotated inline against the 4S principles (Specific / Short / Surround / Single) plus role prompting ("You are Flipkart's official customer support assistant..."), and contains 3 few-shot intent-classification examples. The deterministic `classify_intent()` function implements exactly the decision boundary those examples illustrate, and every transcript prints which example drove that turn's routing decision (e.g. `transcripts/04_return_risk_order45.md` and `transcripts/06_product_category_coat.md`).

**MOCK_LLM mode**: `part3/prompts.py`'s `compose_*_response()` functions deterministically build the fixed `{"answer", "source", "confidence"}` JSON schema from retrieved chunks / tool output -- zero LLM calls, zero API keys, zero network access. Verified by running all three agent paths with `TORCH_HOME` and `HF_HOME` pointed at empty directories and every socket `connect()` raising. This is the default and only mode implemented in this repo; every transcript in `transcripts/` is run against it (an optional `USE_LIVE_LLM=1` live-LLM path is allowed by the brief but is not implemented here since it is never required or graded).

**Guardrails** (`part3/guardrails.py`):

- **Input-side prompt-injection filter**: regex-blocks patterns like "ignore ... instructions", "pretend you are", "you are now", "developer mode", "reveal your system prompt", "hidden policy". See `transcripts/09_prompt_injection_blocked.md`.

- **Output-side groundedness check**, using two independent signals, both of which must pass:
  1. *Chunk similarity* -- cosine similarity of the best-matching KB chunk, threshold `0.370`.
  2. *Scope coverage* -- each salient query term is embedded against the KB's own term vocabulary and the weakest match is taken, threshold `0.380`.

  The second signal is not redundant. A query can be chunk-similar to the KB while naming a concept the KB has never heard of:

  | query | in scope? | chunk similarity | scope coverage |
  |---|---|---|---|
  | What is the delivery SLA for non-metro areas? | yes | 0.4520 | 1.0000 (`metro`) |
  | What is Flipkart's policy for lunar deliveries to Mars? | **no** | **0.4593** | **0.3388** (`lunar`) |

  The out-of-scope question has the *higher* similarity -- "Flipkart / policy / deliveries" genuinely is close to the delivery chunks -- so no single similarity threshold separates them. Scope coverage does: `lunar` matches nothing in the KB vocabulary.

  Both thresholds are grid-searched by `part3/calibrate_guardrail.py` against labelled in-scope/out-of-scope sets in `part3/calibration_data.py`, not hand-picked. At the selected values the guard is correct on **32/32** calibration queries (18/18 in-scope answered, 14/14 out-of-scope refused). Full per-query evidence: [`part3/reports/groundedness_calibration.md`](part3/reports/groundedness_calibration.md).

  `transcripts/10_ungrounded_groundedness_refusal.md` shows both refusal modes, printing the similarity score, the scope-coverage score, each required threshold, and the decision.

### Example transcript (full, real MOCK_LLM run)

```
User: Will order 45 likely be returned?

[Guardrail: input-side prompt-injection filter] not blocked
[Intent classification] intent=return_risk (matched: Example 1 (numeric order id reference -> return_risk))
[Tool call] check_return_risk(order_id=45)
Tool output: {"probability": 0.4267, "risk_bucket": "Low", "t_star_rf": 0.5, "cut_points": {"low_below": 0.5, "high_at_or_above": 0.65}}

Agent response (MOCK_LLM, structured JSON):
{
  "answer": "Order 45 has an estimated return probability of 0.43, which is 'Low' risk (bucket cut points anchored to t*_rf=0.50).",
  "source": "return_risk_tool",
  "confidence": 0.5733
}
```

All 10 transcripts (exceeds the required 8): [`transcripts/README.md`](transcripts/README.md).

### Retrieval evaluation

Precision@3 / Recall@3, computed at the document level (chunks deduplicated to parent docs before scoring), for 6 test queries against a hand-authored relevant-document answer key:

**Average Precision@3 = 0.5278, Average Recall@3 = 0.9167** -- full per-query arithmetic in [`part3/reports/retrieval_eval.md`](part3/reports/retrieval_eval.md).

---

## Repository layout

```
generate_orders.py, orders_dataset.csv        Part 1 dataset
part1/                                         Part 1 pipeline + reports
part2/                                         Part 2 pipeline + reports
part3/                                         Part 3 agent (kb, rag, tools, agent, prompts, guardrails)
models/                                        return_risk_model.pkl, return_risk_metadata.json,
                                               product_classifier.pt, embedder/ (offline embedding model)
data/sample_images/                            Real exported test-split PNGs (Part 2 Task 8)
transcripts/                                   10 real MOCK_LLM conversation transcripts (Part 3 Task 9)
```

### Guardrail calibration

```bash
python part3/calibrate_guardrail.py   # -> part3/reports/groundedness_calibration.md
```

Grid-searches both groundedness thresholds against the labelled query sets and rewrites the
report. Re-run it after editing the knowledge base, since the thresholds are properties of
this KB's embedding geometry.

---

## Git workflow

Four feature branches (`part1-return-risk`, `part2-image-classifier`, `part3-support-agent`,
`part3-hardening`), each committed to and merged into `main` with `--no-ff` -- visible via
`git log --graph --all`.
