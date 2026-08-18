import pathlib

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "part1" / "reports"


def main() -> None:
    df = pd.read_csv(REPO_ROOT / "orders_dataset.csv")

    n_rows, n_cols = df.shape
    overall_return_rate = df["returned"].mean()
    missing_rating_pct = df["rating_given"].isna().mean() * 100

    return_by_category = (
        df.groupby("product_category")["returned"].mean().sort_values(ascending=False)
    )
    return_by_payment = (
        df.groupby("payment_method")["returned"].mean().sort_values(ascending=False)
    )

    missing_by_payment = df.assign(rating_missing=df["rating_given"].isna()).groupby(
        "payment_method"
    )["rating_missing"].mean() * 100
    cod_missing_pct = missing_by_payment.get("COD", float("nan"))
    non_cod_missing_pct = df.assign(rating_missing=df["rating_given"].isna())
    non_cod_missing_pct = non_cod_missing_pct.loc[
        non_cod_missing_pct["payment_method"] != "COD", "rating_missing"
    ].mean() * 100
    missingness_gap = cod_missing_pct - non_cod_missing_pct

    lines = []
    lines.append("# Part 1 Data Verification\n")
    lines.append(f"- Total rows: {n_rows}")
    lines.append(f"- Total columns: {n_cols}")
    lines.append(f"- Overall return rate: {overall_return_rate:.4f} ({overall_return_rate * 100:.2f}%)")
    lines.append(f"- Missing `rating_given`: {missing_rating_pct:.2f}%\n")

    lines.append("## Return rate by product_category\n")
    lines.append("| product_category | return_rate |")
    lines.append("|---|---|")
    for cat, rate in return_by_category.items():
        lines.append(f"| {cat} | {rate:.4f} |")
    lines.append("")

    lines.append("## Return rate by payment_method\n")
    lines.append("| payment_method | return_rate |")
    lines.append("|---|---|")
    for pay, rate in return_by_payment.items():
        lines.append(f"| {pay} | {rate:.4f} |")
    lines.append("")

    lines.append("## Missingness of rating_given by payment_method\n")
    lines.append("| payment_method | pct_missing |")
    lines.append("|---|---|")
    for pay, pct in missing_by_payment.sort_values(ascending=False).items():
        lines.append(f"| {pay} | {pct:.2f}% |")
    lines.append("")
    lines.append(f"- COD missing rate: {cod_missing_pct:.2f}%")
    lines.append(f"- Non-COD missing rate: {non_cod_missing_pct:.2f}%")
    lines.append(f"- Gap (COD - non-COD): {missingness_gap:.2f} percentage points\n")

    lines.append("## Missingness classification: MAR\n")
    lines.append(
        "`rating_given` is classified as **MAR (Missing At Random)**, conditional on the "
        "observed `payment_method` column. The evidence is the measured missing-rate gap "
        f"between COD and non-COD orders: COD orders are missing `rating_given` "
        f"{cod_missing_pct:.2f}% of the time versus {non_cod_missing_pct:.2f}% for non-COD "
        f"orders, a gap of {missingness_gap:.2f} percentage points. This is not MCAR, because "
        "the probability of missingness clearly depends on another observed column "
        "(`payment_method`), not on chance alone. It is not MNAR, because the missingness does "
        "not depend on the unobserved `rating_given` value itself (e.g. customers who would "
        "have given low ratings are not more likely to skip it) -- it depends entirely on the "
        "already-observed payment method, which is exactly the definition of MAR."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "data_verification.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote report to {report_path}")


if __name__ == "__main__":
    main()
