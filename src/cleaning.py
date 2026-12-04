import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data. Never modify the raw file."""
    cleaned = df.clone()

    # 1. Drop duplicate customer IDs (keep first occurrence)
    cleaned = cleaned.unique(subset=["customer_id"], keep="first", maintain_order=True)

    # 2. Standardize string whitespace and contract_type sentence casing
    cleaned = cleaned.with_columns(
        pl.col("payment_method").str.strip_chars(),
        pl.col("contract_type").str.strip_chars().str.to_lowercase().str.to_sentencecase(),
    )

    # 3. Fix negative monthly_charges by taking absolute value (sign-entry error)
    cleaned = cleaned.with_columns(
        pl.col("monthly_charges").abs()
    )

    # 4. Impute missing total_charges using monthly_charges * tenure_months
    cleaned = cleaned.with_columns(
        pl.col("total_charges").fill_null(
            (pl.col("monthly_charges") * pl.col("tenure_months")).round(2)
        )
    )

    # 5. Replace implausible ages (< 18 or > 100) with median valid age
    median_age = (
        cleaned.filter((pl.col("age") >= 18) & (pl.col("age") <= 100))
        .select(pl.col("age").median())
        .item()
    )
    cleaned = cleaned.with_columns(
        pl.when((pl.col("age") < 18) | (pl.col("age") > 100))
        .then(pl.lit(int(round(median_age))))
        .otherwise(pl.col("age"))
        .alias("age")
    )

    # 6. Drop cancellation_reason to prevent target leakage
    if "cancellation_reason" in cleaned.columns:
        cleaned = cleaned.drop("cancellation_reason")

    return cleaned
