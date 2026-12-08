from __future__ import annotations

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    # Each transaction must match exactly one account. A duplicated account would
    # double-count transactions and dollars; a missing account would leave blank
    # fields that the risk rules silently treat as "no risk".
    df = transactions.merge(
        accounts, on="account_id", how="left", validate="many_to_one", indicator=True
    )
    unmatched = df.loc[df["_merge"] == "left_only", "transaction_id"].tolist()
    if unmatched:
        raise ValueError(f"Transactions with no matching account: {unmatched}")
    df = df.drop(columns="_merge")

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
