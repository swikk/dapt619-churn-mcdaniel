# Customer churn: McDaniel

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone https://github.com/swikk/dapt619-churn-mcdaniel.git
cd dapt619-churn-mcdaniel
conda create -n churn python=3.12
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: the tests in `tests/test_raw_data.py` that check for the problems below **fail** on the raw file (one per issue); every test in `tests/test_cleaning.py` passes.

## 1. Data issues

| # | Problem | Rows affected | How you found it | What you did about it, and why |
|---|---|---|---|---|
| 1 | Duplicate `customer_id` values | 40 rows (20 duplicate pairs) | `test_customer_id_unique` | Dropped duplicates keeping the first occurrence (`unique(subset=["customer_id"], keep="first")`) so each customer is counted once. |
| 2 | Implausible `age` (< 18 or > 100) | 35 rows | `test_ages_plausible` | Replaced implausible ages with the median valid age to preserve the rows without distorting the age distribution. |
| 3 | Non-positive `monthly_charges` | 4 rows | `test_charges_positive_and_not_null` | Took the absolute value (`abs()`) assuming sign-entry errors, keeping the magnitude intact. |
| 4 | Null `total_charges` | 42 rows | `test_charges_positive_and_not_null` | Imputed missing values with `round(monthly_charges * tenure_months, 2)` based on the billing relationship. |
| 5 | Inconsistent `contract_type` casing (`month-to-month`) | Subset of Month-to-month rows | `test_expected_categories[contract_type]` | Stripped whitespace and standardized casing to `Month-to-month` so categories aren't split. |
| 6 | Trailing whitespace in `payment_method` (`Electronic check `) | Subset of Electronic check rows | `test_expected_categories[payment_method]` | Stripped leading/trailing whitespace (`str.strip_chars()`) to merge duplicate category labels. |
| 7 | Target leakage column (`cancellation_reason`) | All 3,020 rows (1 column) | `test_no_leakage_columns` | Dropped `cancellation_reason` because it is only known after a customer has already churned. |

Final `pytest -v` output:

```
tests/test_cleaning.py::test_deduplicates_and_drops_leakage PASSED                           [  9%]
tests/test_cleaning.py::test_fixes_charges_ages_and_categories PASSED                        [ 18%]
tests/test_cleaning.py::test_does_not_mutate_input PASSED                                    [ 27%]
tests/test_raw_data.py::test_churn_is_binary PASSED                                          [ 36%]
tests/test_raw_data.py::test_customer_id_unique FAILED                                       [ 45%]
tests/test_raw_data.py::test_ages_plausible FAILED                                           [ 54%]
tests/test_raw_data.py::test_charges_positive_and_not_null FAILED                            [ 63%]
tests/test_raw_data.py::test_expected_categories[contract_type-expected0] FAILED             [ 72%]
tests/test_raw_data.py::test_expected_categories[payment_method-expected1] FAILED            [ 81%]
tests/test_raw_data.py::test_expected_categories[gender-expected2] PASSED                    [ 90%]
tests/test_raw_data.py::test_no_leakage_columns FAILED                                       [100%]
=================================== 6 failed, 5 passed in 0.61s ===================================
```

## 2. What drives churn?

### Churn rate by contract type

| Contract type | Customers | Churn rate |
|---|---:|---:|
| Month-to-month | 1,638 | 43.89% |
| One year | 742 | 14.82% |
| Two year | 620 | 6.94% |

Month-to-month customers churn at more than 6x the rate of two-year contract customers.

### My question: Does tech support reduce churn across internet service types?

| Internet service | Tech support | Customers | Churn rate |
|---|---|---:|---:|
| Fiber optic | No | 856 | 47.78% |
| Fiber optic | Yes | 430 | 34.88% |
| DSL | No | 704 | 20.03% |
| No | No internet service | 624 | 19.07% |
| DSL | Yes | 386 | 13.73% |

Fiber optic customers without tech support have the highest churn rate at **47.78%**. Having tech support is associated with a substantial drop in churn for both Fiber optic (-12.9 percentage points) and DSL (-6.3 percentage points).

### Lazy query plan

```
AGGREGATE[maintain_order: false]
  [len().alias("customers"), col("churn").mean().round().alias("churn_rate")] BY [col("contract_type")]
  FROM
   WITH_COLUMNS:
   [col("contract_type").str.strip_chars([null]).str.replace(["(?i)^month-to-month$", "Month-to-month"])]
    Csv SCAN [data/raw/churn_raw.csv]
    PROJECT 2/15 COLUMNS
    ESTIMATED ROWS: 2482
```

What Polars optimized: **Projection pushdown** (`PROJECT 2/15 COLUMNS`) — Polars only reads the 2 columns needed for the aggregation (`contract_type` and `churn`) from the CSV instead of loading all 15 columns into memory.

## 3. Model comparison

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression | 0.8316 ± 0.0020 | 0.89s |
| Gradient boosting | 0.8088 ± 0.0038 | 0.65s |
| TabICL | 0.8390 ± 0.0063 | 62.14s |

Which model I would deploy, and why: I saved **TabICL** as the best-performing model because it achieved the highest 3-fold cross-validated ROC AUC (**0.8390**), beating Logistic Regression (0.8316) and HistGradientBoosting (0.8088). However, in a latency-sensitive production environment, Logistic Regression is a strong alternative since it is within 0.0074 AUC while running ~70x faster and offering direct coefficient interpretability.

## 4. App

![A prediction](screenshots/prediction.png)
![The error message](screenshots/error.png)
