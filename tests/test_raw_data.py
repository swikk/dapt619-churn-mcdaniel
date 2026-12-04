"""What should the raw data look like? Run from the repo root: pytest -v tests/test_raw_data.py"""
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


def test_ages_plausible(raw):
    bad = raw.filter((raw["age"] < 18) | (raw["age"] > 100)).height
    assert bad == 0, f"{bad} rows have implausible age (<18 or >100)"


def test_charges_positive_and_not_null(raw):
    neg_monthly = raw.filter(raw["monthly_charges"] <= 0).height
    null_total = raw["total_charges"].null_count()
    assert neg_monthly == 0 and null_total == 0, (
        f"{neg_monthly} rows have non-positive monthly_charges; {null_total} rows have null total_charges"
    )


@pytest.mark.parametrize(
    "col,expected",
    [
        ("contract_type", {"Month-to-month", "One year", "Two year"}),
        ("payment_method", {"Electronic check", "Mailed check", "Bank transfer", "Credit card"}),
        ("gender", {"Male", "Female"}),
    ],
)
def test_expected_categories(raw, col, expected):
    actual = set(raw[col].drop_nulls().unique().to_list())
    unexpected = actual - expected
    assert not unexpected, f"Unexpected values in {col}: {unexpected}"


def test_no_leakage_columns(raw):
    assert "cancellation_reason" not in raw.columns, "cancellation_reason leaks churn status"
