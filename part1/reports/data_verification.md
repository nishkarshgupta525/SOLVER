# Part 1 Data Verification

- Total rows: 6000
- Total columns: 13
- Overall return rate: 0.2275 (22.75%)
- Missing `rating_given`: 13.05%

## Return rate by product_category

| product_category | return_rate |
|---|---|
| Apparel | 0.2643 |
| Footwear | 0.2596 |
| Beauty | 0.2003 |
| Home | 0.1915 |
| Electronics | 0.1869 |

## Return rate by payment_method

| payment_method | return_rate |
|---|---|
| COD | 0.3075 |
| Wallet | 0.1785 |
| Prepaid_UPI | 0.1692 |
| Prepaid_Card | 0.1682 |

## Missingness of rating_given by payment_method

| payment_method | pct_missing |
|---|---|
| COD | 22.83% |
| Wallet | 6.40% |
| Prepaid_Card | 6.31% |
| Prepaid_UPI | 5.66% |

- COD missing rate: 22.83%
- Non-COD missing rate: 6.06%
- Gap (COD - non-COD): 16.77 percentage points

## Missingness classification: MAR

`rating_given` is classified as **MAR (Missing At Random)**, conditional on the observed `payment_method` column. The evidence is the measured missing-rate gap between COD and non-COD orders: COD orders are missing `rating_given` 22.83% of the time versus 6.06% for non-COD orders, a gap of 16.77 percentage points. This is not MCAR, because the probability of missingness clearly depends on another observed column (`payment_method`), not on chance alone. It is not MNAR, because the missingness does not depend on the unobserved `rating_given` value itself (e.g. customers who would have given low ratings are not more likely to skip it) -- it depends entirely on the already-observed payment method, which is exactly the definition of MAR.