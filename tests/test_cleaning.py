"""Tests for clean(). Run from the repo root: pytest -v tests/test_cleaning.py"""
import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def tiny():
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C"],
        "age": [5, 5, 40, 60],
        "gender": ["Female", "Female", "Male", "Female"],
        "tenure_months": [10, 10, 5, 20],
        "contract_type": ["month-to-month", "month-to-month", "One year", "Two year"],
        "payment_method": ["Electronic check ", "Electronic check ", "Credit card", "Mailed check"],
        "paperless_billing": ["Yes", "Yes", "No", "Yes"],
        "internet_service": ["DSL", "DSL", "Fiber optic", "No"],
        "phone_service": ["Yes", "Yes", "Yes", "No"],
        "online_security": ["No", "No", "Yes", "No internet service"],
        "tech_support": ["No", "No", "Yes", "No internet service"],
        "monthly_charges": [-50.0, -50.0, 80.0, 30.0],
        "total_charges": [500.0, 500.0, None, 600.0],
        "cancellation_reason": ["Price", "Price", None, None],
        "churn": [1, 1, 0, 0],
    })


def test_deduplicates_and_drops_leakage(tiny):
    out = clean(tiny)
    assert out.height == 3
    assert out["customer_id"].is_duplicated().sum() == 0
    assert "cancellation_reason" not in out.columns


def test_fixes_charges_ages_and_categories(tiny):
    out = clean(tiny)
    assert (out["monthly_charges"] > 0).all()
    assert out["total_charges"].null_count() == 0
    assert out.filter(pl.col("customer_id") == "B")["total_charges"].item() == 400.0
    assert (out["age"] >= 18).all()
    assert set(out["contract_type"].to_list()) == {"Month-to-month", "One year", "Two year"}
    assert set(out["payment_method"].to_list()) == {"Electronic check", "Credit card", "Mailed check"}


def test_does_not_mutate_input(tiny):
    snapshot = tiny.clone()
    _ = clean(tiny)
    assert tiny.equals(snapshot)
