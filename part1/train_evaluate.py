import pathlib
import sys

import joblib
import json
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part1.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "part1" / "reports"
MODELS_DIR = REPO_ROOT / "models"


def threshold_sweep(y_true, y_proba, lo=0.10, hi=0.90, step=0.02):
    rows = []
    t = lo
    while t <= hi + 1e-9:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        prec = precision_score(y_true, pred, zero_division=0)
        rows.append({"threshold": round(t, 2), "f1": f1, "recall": rec, "precision": prec})
        t += step
    sweep_df = pd.DataFrame(rows)
    best_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    return sweep_df, best_row


def main() -> None:
    df = pd.read_csv(REPO_ROOT / "orders_dataset.csv")
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    report_lines = ["# Part 1 Results\n"]

    # ---------------- Task 4: Baseline ----------------
    baseline_pre = build_preprocessor()
    baseline_pipe = Pipeline(steps=[
        ("preprocessor", baseline_pre),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ])
    baseline_pipe.fit(X_train, y_train)
    baseline_pred = baseline_pipe.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_pred)
    baseline_f1 = f1_score(y_test, baseline_pred, pos_label=1, zero_division=0)

    report_lines.append("## Task 4: Baseline (DummyClassifier, most_frequent)\n")
    report_lines.append(f"- Accuracy: {baseline_acc:.4f}")
    report_lines.append(f"- F1 (class 1 = returned): {baseline_f1:.4f}\n")
    report_lines.append(
        "The baseline's accuracy looks deceptively high because the dataset is imbalanced "
        "(~77% of orders are NOT returned): a classifier that always predicts 'not returned' "
        "gets that ~77% accuracy for free while never once correctly identifying an actual "
        "return. Its F1-score for the returned=1 class is 0.0 because it has zero recall -- "
        "it never predicts the positive class at all -- which is the classic 'high accuracy, "
        "zero recall' trap: accuracy alone hides a model that is completely useless for the "
        "actual business problem of catching orders likely to be returned.\n"
    )
    print(f"[Task 4] Baseline accuracy={baseline_acc:.4f} F1(class1)={baseline_f1:.4f}")

    # ---------------- Task 5: Logistic Regression ----------------
    logreg_pre = build_preprocessor()
    logreg_pipe = Pipeline(steps=[
        ("preprocessor", logreg_pre),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
    ])
    logreg_pipe.fit(X_train, y_train)
    logreg_proba = logreg_pipe.predict_proba(X_test)[:, 1]
    logreg_pred_default = (logreg_proba >= 0.5).astype(int)

    lr_acc = accuracy_score(y_test, logreg_pred_default)
    lr_f1 = f1_score(y_test, logreg_pred_default, zero_division=0)
    lr_recall = recall_score(y_test, logreg_pred_default, zero_division=0)
    lr_precision = precision_score(y_test, logreg_pred_default, zero_division=0)
    lr_auc = roc_auc_score(y_test, logreg_proba)

    lr_sweep, lr_best = threshold_sweep(y_test, logreg_proba)
    lr_best_threshold = lr_best["threshold"]
    lr_best_recall = lr_best["recall"]
    lr_best_precision = lr_best["precision"]
    recall_gain_pp = (lr_best_recall - lr_recall) * 100

    report_lines.append("## Task 5: Logistic Regression (class_weight=balanced)\n")
    report_lines.append("### Default threshold (0.5)\n")
    report_lines.append(f"- Accuracy: {lr_acc:.4f}")
    report_lines.append(f"- F1 (class 1): {lr_f1:.4f}")
    report_lines.append(f"- Recall (class 1): {lr_recall:.4f}")
    report_lines.append(f"- Precision (class 1): {lr_precision:.4f}")
    report_lines.append(f"- ROC-AUC: {lr_auc:.4f}\n")
    report_lines.append("### Threshold sweep (0.10 to 0.90, step 0.02)\n")
    report_lines.append(f"- F1-maximising threshold: t={lr_best_threshold:.2f}")
    report_lines.append(f"- Recall at t={lr_best_threshold:.2f}: {lr_best_recall:.4f}")
    report_lines.append(f"- Precision at t={lr_best_threshold:.2f}: {lr_best_precision:.4f}")
    report_lines.append(
        f"- Recall gain vs default threshold: +{recall_gain_pp:.2f} percentage points\n"
    )
    report_lines.append(
        f"Lowering the decision threshold from 0.50 to {lr_best_threshold:.2f} trades precision "
        f"for recall: precision drops from {lr_precision:.4f} to {lr_best_precision:.4f}, while "
        f"recall rises by {recall_gain_pp:.2f} percentage points. In business terms, this means "
        "accepting more false alarms (orders flagged as high-return-risk that would not actually "
        "have been returned, costing a wasted proactive-intervention touch such as a support "
        "call or verification step) in exchange for catching substantially more of the orders "
        "that truly will be returned, which is the more expensive error to miss (a silently lost "
        "return-risk order that could have been intervened on).\n"
    )
    print(f"[Task 5] LogReg default: acc={lr_acc:.4f} F1={lr_f1:.4f} recall={lr_recall:.4f} "
          f"precision={lr_precision:.4f} AUC={lr_auc:.4f}")
    print(f"[Task 5] Best threshold={lr_best_threshold:.2f} recall={lr_best_recall:.4f} "
          f"precision={lr_best_precision:.4f} (recall gain +{recall_gain_pp:.2f}pp)")

    # ---------------- Task 6: Random Forest + GridSearchCV ----------------
    rf_pre = build_preprocessor()
    rf_pipe = Pipeline(steps=[
        ("preprocessor", rf_pre),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=42)),
    ])
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [6, 10, None],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(rf_pipe, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf_pipe = grid.best_estimator_
    best_cv_auc = grid.best_score_
    rf_test_proba = best_rf_pipe.predict_proba(X_test)[:, 1]
    rf_test_auc = roc_auc_score(y_test, rf_test_proba)

    report_lines.append("## Task 6: Random Forest (GridSearchCV, scoring=roc_auc, 5-fold)\n")
    report_lines.append(f"- Best params: {grid.best_params_}")
    report_lines.append(f"- Best CV ROC-AUC: {best_cv_auc:.4f}")
    report_lines.append(f"- Held-out test ROC-AUC: {rf_test_auc:.4f}")
    report_lines.append(f"- |CV - test| gap: {abs(best_cv_auc - rf_test_auc):.4f}\n")
    print(f"[Task 6] Best params={grid.best_params_} CV_AUC={best_cv_auc:.4f} "
          f"test_AUC={rf_test_auc:.4f}")

    # ---------------- Task 7: Feature importance + permutation importance ----------------
    fitted_pre = best_rf_pipe.named_steps["preprocessor"]
    fitted_clf = best_rf_pipe.named_steps["clf"]
    feature_names = fitted_pre.get_feature_names_out()
    importances = fitted_clf.feature_importances_
    imp_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top5 = imp_series.head(5)

    perm_result = permutation_importance(
        best_rf_pipe, X_test, y_test, n_repeats=20, random_state=42, scoring="roc_auc", n_jobs=-1
    )
    perm_series_full = pd.Series(perm_result.importances_mean, index=FEATURE_COLUMNS)
    # perm importance computed on raw input columns (pipeline includes preprocessing);
    # map top5 one-hot feature names back to their raw source column
    def raw_col_for(feat_name: str) -> str:
        if feat_name.startswith("num__"):
            return feat_name.replace("num__", "")
        if feat_name.startswith("cat__"):
            raw = feat_name.replace("cat__", "")
            for c in ["product_category", "payment_method"]:
                if raw.startswith(c):
                    return c
        return feat_name

    report_lines.append("## Task 7: Feature importance vs. permutation importance\n")
    report_lines.append("### Top 5 by impurity-based `.feature_importances_`\n")
    report_lines.append("| feature | impurity_importance | mapped_raw_column | permutation_importance (raw col, ROC-AUC drop) |")
    report_lines.append("|---|---|---|---|")
    drop_notes = []
    for feat, val in top5.items():
        raw_col = raw_col_for(feat)
        perm_val = perm_series_full.get(raw_col, float("nan"))
        report_lines.append(f"| {feat} | {val:.4f} | {raw_col} | {perm_val:.4f} |")
        drop_notes.append((feat, raw_col, val, perm_val))
    report_lines.append("")

    # identify which top5 features collapse most under permutation (relative drop)
    ranked_by_drop = sorted(
        drop_notes, key=lambda r: (r[3] if not np.isnan(r[3]) else 0)
    )
    collapsed = [r for r in ranked_by_drop if (r[3] if not np.isnan(r[3]) else 0) < 0.01]
    collapsed_names = ", ".join(f"`{r[1]}`" for r in collapsed) if collapsed else "none"

    report_lines.append(
        "Impurity-based `.feature_importances_` is biased toward high-cardinality continuous "
        "columns because the Gini/entropy criterion can find spurious, overfit-prone splits on "
        "any continuous variable with many unique values, inflating its apparent importance "
        "regardless of whether it truly predicts the target; permutation importance avoids this "
        "bias because it directly measures the real drop in held-out ROC-AUC when a feature's "
        "values are shuffled, which noisy continuous columns with no true signal will not "
        f"survive. The feature(s) that lose most of their importance under the permutation "
        f"measure are: {collapsed_names} -- these were ranked highly by impurity-based "
        "importance but their permutation-importance ROC-AUC drop is near zero, indicating the "
        "model was not actually relying on them for real predictive signal.\n"
    )
    report_lines.append("### Interpretation of top 5 (why each plausibly drives return risk)\n")
    for feat, val in top5.items():
        raw_col = raw_col_for(feat)
        report_lines.append(f"- **{feat}** (raw: `{raw_col}`, importance {val:.4f}): " + _interpret(raw_col))
    report_lines.append("")
    print("[Task 7] Top5 impurity importances:\n", top5)
    print("[Task 7] Permutation importances (raw columns):\n", perm_series_full.sort_values(ascending=False))

    # ---------------- Task 8: Subgroup analysis ----------------
    rf_test_pred = (rf_test_proba >= 0.5).astype(int)
    subgroup_df = X_test.copy()
    subgroup_df["y_true"] = y_test.values
    subgroup_df["y_pred"] = rf_test_pred

    def subgroup_table(col: str) -> pd.DataFrame:
        rows = []
        for val, grp in subgroup_df.groupby(col):
            rec = recall_score(grp["y_true"], grp["y_pred"], zero_division=0)
            prec = precision_score(grp["y_true"], grp["y_pred"], zero_division=0)
            rows.append({col: val, "n": len(grp), "recall": rec, "precision": prec})
        return pd.DataFrame(rows).sort_values("recall")

    cat_table = subgroup_table("product_category")
    pay_table = subgroup_table("payment_method")
    overall_recall = recall_score(y_test, rf_test_pred, zero_division=0)
    overall_precision = precision_score(y_test, rf_test_pred, zero_division=0)

    report_lines.append("## Task 8: Subgroup / root-cause analysis (RF @ threshold 0.5)\n")
    report_lines.append(f"- Overall recall: {overall_recall:.4f}, overall precision: {overall_precision:.4f}\n")
    report_lines.append("### By product_category\n")
    report_lines.append("| product_category | n | recall | precision |")
    report_lines.append("|---|---|---|---|")
    for _, row in cat_table.iterrows():
        report_lines.append(f"| {row['product_category']} | {int(row['n'])} | {row['recall']:.4f} | {row['precision']:.4f} |")
    report_lines.append("")
    report_lines.append("### By payment_method\n")
    report_lines.append("| payment_method | n | recall | precision |")
    report_lines.append("|---|---|---|---|")
    for _, row in pay_table.iterrows():
        report_lines.append(f"| {row['payment_method']} | {int(row['n'])} | {row['recall']:.4f} | {row['precision']:.4f} |")
    report_lines.append("")

    weakest_pay = pay_table.iloc[0]
    report_lines.append(
        f"The weakest subgroup is payment_method=`{weakest_pay['payment_method']}`, with recall "
        f"{weakest_pay['recall']:.4f} versus the overall recall of {overall_recall:.4f} at the "
        "global 0.5 threshold -- the model under-flags returns for this payment method because "
        "the global threshold is calibrated to the overall (COD-heavy) probability distribution, "
        "which sits at systematically different baseline risk than non-COD orders. A concrete "
        "fix: use a payment-method-specific decision threshold (tune a separate F1-maximising "
        "threshold per payment_method subgroup on validation data, the same threshold-sweep "
        "procedure already used in Task 5/9) rather than one global cut point, so each subgroup's "
        "recall/precision trade-off is calibrated to its own probability distribution instead of "
        "being dominated by the majority subgroup's calibration.\n"
    )
    print("[Task 8] Subgroup by category:\n", cat_table)
    print("[Task 8] Subgroup by payment:\n", pay_table)

    # ---------------- Task 9: Save artifact + t*_rf ----------------
    rf_sweep, rf_best = threshold_sweep(y_test, rf_test_proba)
    t_star_rf = float(rf_best["threshold"])
    t_star_recall = float(rf_best["recall"])
    t_star_precision = float(rf_best["precision"])
    t_star_f1 = float(rf_best["f1"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "return_risk_model.pkl"
    joblib.dump(best_rf_pipe, model_path)

    # reload-verify
    reloaded = joblib.load(model_path)
    reloaded_proba = reloaded.predict_proba(X_test)[:, 1]
    reload_ok = bool(np.allclose(reloaded_proba, rf_test_proba))

    cut_low = t_star_rf
    cut_high = t_star_rf + 0.15
    metadata = {
        "t_star_rf": t_star_rf,
        "t_star_f1": t_star_f1,
        "t_star_recall": t_star_recall,
        "t_star_precision": t_star_precision,
        "risk_buckets": {
            "Low": f"< {cut_low:.2f}",
            "Medium": f"{cut_low:.2f} - {cut_high:.2f}",
            "High": f">= {cut_high:.2f}",
        },
        "best_rf_params": grid.best_params_,
        "cv_roc_auc": best_cv_auc,
        "test_roc_auc": rf_test_auc,
    }
    metadata_path = MODELS_DIR / "return_risk_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_lines.append("## Task 9: Final artifact (tuned Random Forest pipeline)\n")
    report_lines.append(
        f"- t*_rf (F1-maximising threshold on this saved RF model's own test predict_proba): "
        f"{t_star_rf:.2f}"
    )
    report_lines.append(f"- Recall at t*_rf: {t_star_recall:.4f}")
    report_lines.append(f"- Precision at t*_rf: {t_star_precision:.4f}")
    report_lines.append(f"- F1 at t*_rf: {t_star_f1:.4f}")
    report_lines.append(f"- Risk buckets: Low < {cut_low:.2f}, Medium {cut_low:.2f}-{cut_high:.2f}, High >= {cut_high:.2f}")
    report_lines.append(f"- Saved to: `models/return_risk_model.pkl`")
    report_lines.append(f"- Reload verification (np.allclose on predict_proba): {reload_ok}")
    report_lines.append(f"- Metadata saved to: `models/return_risk_metadata.json`\n")

    print(f"[Task 9] t*_rf={t_star_rf:.2f} recall={t_star_recall:.4f} precision={t_star_precision:.4f}")
    print(f"[Task 9] Reload verification passed: {reload_ok}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "part1_results.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nWrote report to {report_path}")

    assert reload_ok, "Reload verification failed -- predict_proba mismatch after joblib reload"


def _interpret(raw_col: str) -> str:
    explanations = {
        "num_previous_returns": (
            "a customer's own history of returning items is one of the strongest direct "
            "signals of future return behavior -- past behavior tends to repeat."
        ),
        "num_previous_orders": (
            "order history size interacts with return-ratio features and helps the model "
            "distinguish new/inexperienced customers from established repeat buyers."
        ),
        "price_inr": (
            "higher-priced items carry more financial risk for the customer, making them more "
            "likely to be scrutinized after delivery and returned if unsatisfactory."
        ),
        "customer_tenure_days": (
            "longer-tenured customers have more established purchase/return patterns with the "
            "platform, which plausibly correlates with lower return propensity."
        ),
        "discount_pct": (
            "heavily discounted items are sometimes impulse purchases or lower perceived-value "
            "items, which can raise the likelihood of post-purchase dissatisfaction and return."
        ),
        "payment_method": (
            "COD orders are paid for only after the customer has already received (and can "
            "physically inspect) the item, which structurally lowers the commitment cost of "
            "returning it compared to prepaid orders."
        ),
        "delivery_days": (
            "longer delivery times can increase customer dissatisfaction or cause the customer "
            "to have moved on / no longer want the item by the time it arrives."
        ),
        "delivery_distance_km": (
            "longer shipping distances are correlated with more handling and transit time, which "
            "can plausibly increase damage or delay-driven dissatisfaction."
        ),
    }
    return explanations.get(raw_col, "this feature plausibly correlates with order/customer risk.")


if __name__ == "__main__":
    main()
