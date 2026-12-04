"""Part 2: what drives churn? Run from the repo root: python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

df = clean(load_raw())

by_contract = (
    df.group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(4).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("=== Churn Rate by Contract Type ===")
print(by_contract)

by_internet_support = (
    df.group_by(["internet_service", "tech_support"])
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(4).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("\n=== Churn Rate by Internet Service & Tech Support ===")
print(by_internet_support)

lazy_q = (
    pl.scan_csv("data/raw/churn_raw.csv")
    .with_columns(
        pl.col("contract_type")
        .str.strip_chars()
        .str.replace(r"(?i)^month-to-month$", "Month-to-month")
    )
    .group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(4).alias("churn_rate"))
)
print("\n=== Lazy Query Plan ===")
print(lazy_q.explain())
