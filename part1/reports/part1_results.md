# Part 1 Results

## Task 4: Baseline (DummyClassifier, most_frequent)

- Accuracy: 0.7725
- F1 (class 1 = returned): 0.0000

The baseline's accuracy looks deceptively high because the dataset is imbalanced (~77% of orders are NOT returned): a classifier that always predicts 'not returned' gets that ~77% accuracy for free while never once correctly identifying an actual return. Its F1-score for the returned=1 class is 0.0 because it has zero recall -- it never predicts the positive class at all -- which is the classic 'high accuracy, zero recall' trap: accuracy alone hides a model that is completely useless for the actual business problem of catching orders likely to be returned.

## Task 5: Logistic Regression (class_weight=balanced)

### Default threshold (0.5)

- Accuracy: 0.5917
- F1 (class 1): 0.3921
- Recall (class 1): 0.5788
- Precision (class 1): 0.2964
- ROC-AUC: 0.6253

### Threshold sweep (0.10 to 0.90, step 0.02)

- F1-maximising threshold: t=0.44
- Recall at t=0.44: 0.7582
- Precision at t=0.44: 0.2801
- Recall gain vs default threshold: +17.95 percentage points

Lowering the decision threshold from 0.50 to 0.44 trades precision for recall: precision drops from 0.2964 to 0.2801, while recall rises by 17.95 percentage points. In business terms, this means accepting more false alarms (orders flagged as high-return-risk that would not actually have been returned, costing a wasted proactive-intervention touch such as a support call or verification step) in exchange for catching substantially more of the orders that truly will be returned, which is the more expensive error to miss (a silently lost return-risk order that could have been intervened on).

## Task 6: Random Forest (GridSearchCV, scoring=roc_auc, 5-fold)

- Best params: {'clf__max_depth': 6, 'clf__n_estimators': 200}
- Best CV ROC-AUC: 0.6192
- Held-out test ROC-AUC: 0.6203
- |CV - test| gap: 0.0011

## Task 7: Feature importance vs. permutation importance

### Top 5 by impurity-based `.feature_importances_`

| feature | impurity_importance | mapped_raw_column | permutation_importance (raw col, ROC-AUC drop) |
|---|---|---|---|
| cat__payment_method_COD | 0.1788 | payment_method | 0.0957 |
| num__price_inr | 0.1323 | price_inr | 0.0124 |
| num__delivery_distance_km | 0.0957 | delivery_distance_km | 0.0006 |
| num__customer_tenure_days | 0.0900 | customer_tenure_days | -0.0051 |
| num__delivery_days | 0.0884 | delivery_days | 0.0030 |

Impurity-based `.feature_importances_` is biased toward high-cardinality continuous columns because the Gini/entropy criterion can find spurious, overfit-prone splits on any continuous variable with many unique values, inflating its apparent importance regardless of whether it truly predicts the target; permutation importance avoids this bias because it directly measures the real drop in held-out ROC-AUC when a feature's values are shuffled, which noisy continuous columns with no true signal will not survive. The feature(s) that lose most of their importance under the permutation measure are: `customer_tenure_days`, `delivery_distance_km`, `delivery_days` -- these were ranked highly by impurity-based importance but their permutation-importance ROC-AUC drop is near zero, indicating the model was not actually relying on them for real predictive signal.

### Interpretation of top 5 (why each plausibly drives return risk)

- **cat__payment_method_COD** (raw: `payment_method`, importance 0.1788): COD orders are paid for only after the customer has already received (and can physically inspect) the item, which structurally lowers the commitment cost of returning it compared to prepaid orders.
- **num__price_inr** (raw: `price_inr`, importance 0.1323): higher-priced items carry more financial risk for the customer, making them more likely to be scrutinized after delivery and returned if unsatisfactory.
- **num__delivery_distance_km** (raw: `delivery_distance_km`, importance 0.0957): longer shipping distances are correlated with more handling and transit time, which can plausibly increase damage or delay-driven dissatisfaction.
- **num__customer_tenure_days** (raw: `customer_tenure_days`, importance 0.0900): longer-tenured customers have more established purchase/return patterns with the platform, which plausibly correlates with lower return propensity.
- **num__delivery_days** (raw: `delivery_days`, importance 0.0884): longer delivery times can increase customer dissatisfaction or cause the customer to have moved on / no longer want the item by the time it arrives.

## Task 8: Subgroup / root-cause analysis (RF @ threshold 0.5)

- Overall recall: 0.5495, overall precision: 0.3240

### By product_category

| product_category | n | recall | precision |
|---|---|---|---|
| Electronics | 261 | 0.4423 | 0.3286 |
| Apparel | 385 | 0.5200 | 0.3171 |
| Footwear | 217 | 0.5893 | 0.3626 |
| Beauty | 116 | 0.6129 | 0.4750 |
| Home | 221 | 0.6765 | 0.2347 |

### By payment_method

| payment_method | n | recall | precision |
|---|---|---|---|
| Prepaid_Card | 283 | 0.0204 | 0.2000 |
| Prepaid_UPI | 294 | 0.0417 | 0.3333 |
| Wallet | 120 | 0.0952 | 0.2222 |
| COD | 503 | 0.9355 | 0.3273 |

The weakest subgroup is payment_method=`Prepaid_Card`, with recall 0.0204 versus the overall recall of 0.5495 at the global 0.5 threshold -- the model under-flags returns for this payment method because the global threshold is calibrated to the overall (COD-heavy) probability distribution, which sits at systematically different baseline risk than non-COD orders. A concrete fix: use a payment-method-specific decision threshold (tune a separate F1-maximising threshold per payment_method subgroup on validation data, the same threshold-sweep procedure already used in Task 5/9) rather than one global cut point, so each subgroup's recall/precision trade-off is calibrated to its own probability distribution instead of being dominated by the majority subgroup's calibration.

## Task 9: Final artifact (tuned Random Forest pipeline)

- t*_rf (F1-maximising threshold on this saved RF model's own test predict_proba): 0.50
- Recall at t*_rf: 0.5495
- Precision at t*_rf: 0.3240
- F1 at t*_rf: 0.4076
- Risk buckets: Low < 0.50, Medium 0.50-0.65, High >= 0.65
- Saved to: `models/return_risk_model.pkl`
- Reload verification (np.allclose on predict_proba): True
- Metadata saved to: `models/return_risk_metadata.json`
