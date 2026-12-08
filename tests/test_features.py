import pandas as pd
import pytest

from features import build_model_frame


def make_transactions(account_ids):
    return pd.DataFrame(
        {
            "transaction_id": range(1, len(account_ids) + 1),
            "account_id": account_ids,
            "amount_usd": [100.0] * len(account_ids),
            "failed_logins_24h": [0] * len(account_ids),
        }
    )


def make_accounts(account_ids):
    return pd.DataFrame({"account_id": account_ids, "prior_chargebacks": [0] * len(account_ids)})


def test_each_transaction_joins_to_its_account():
    df = build_model_frame(make_transactions([1, 1, 2]), make_accounts([1, 2]))
    assert len(df) == 3
    assert "_merge" not in df.columns


def test_unknown_account_raises_error():
    with pytest.raises(ValueError, match="no matching account"):
        build_model_frame(make_transactions([1, 99]), make_accounts([1]))


def test_duplicate_account_raises_error():
    with pytest.raises(pd.errors.MergeError):
        build_model_frame(make_transactions([1]), make_accounts([1, 1]))


def test_join_keeps_every_transaction_and_adds_account_fields():
    transactions = make_transactions([2, 1, 2])
    df = build_model_frame(transactions, make_accounts([1, 2]))
    assert df["transaction_id"].tolist() == transactions["transaction_id"].tolist()
    assert df["prior_chargebacks"].notna().all()


@pytest.mark.parametrize(
    "amount_usd, expected",
    [(999.99, 0), (1000, 1), (2500, 1)],
)
def test_is_large_amount_flag(amount_usd, expected):
    transactions = make_transactions([1])
    transactions["amount_usd"] = [amount_usd]
    df = build_model_frame(transactions, make_accounts([1]))
    assert df.loc[0, "is_large_amount"] == expected


@pytest.mark.parametrize(
    "failed_logins_24h, expected",
    [(0, "none"), (1, "low"), (2, "low"), (3, "high"), (100, "high")],
)
def test_login_pressure_bands(failed_logins_24h, expected):
    transactions = make_transactions([1])
    transactions["failed_logins_24h"] = [failed_logins_24h]
    df = build_model_frame(transactions, make_accounts([1]))
    assert df.loc[0, "login_pressure"] == expected
