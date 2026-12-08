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
