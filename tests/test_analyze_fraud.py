import pandas as pd

from analyze_fraud import summarize_results


def test_summary_includes_fraud_loss_dollars_by_label():
    scored = pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "risk_label": ["high", "high", "low", "low"],
            "amount_usd": [500.0, 300.0, 50.0, 20.0],
        }
    )
    chargebacks = pd.DataFrame(
        {
            "transaction_id": [1, 2, 2, 3],
            "loss_amount_usd": [500.0, 100.0, 50.0, 40.0],
        }
    )

    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    # Transaction 2 has two chargeback records: counted once, losses added.
    assert summary.loc["high", "chargebacks"] == 2
    assert summary.loc["high", "fraud_loss_usd"] == 650.0
    assert summary.loc["low", "chargebacks"] == 1
    assert summary.loc["low", "fraud_loss_usd"] == 40.0


def test_label_with_no_fraud_shows_zero_loss():
    scored = pd.DataFrame(
        {"transaction_id": [1, 2], "risk_label": ["high", "low"], "amount_usd": [100.0, 10.0]}
    )
    chargebacks = pd.DataFrame({"transaction_id": [1], "loss_amount_usd": [100.0]})

    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["low", "fraud_loss_usd"] == 0


def test_chargeback_rate_is_chargebacks_over_transactions():
    scored = pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "risk_label": ["high", "high", "high", "high"],
            "amount_usd": [10.0, 10.0, 10.0, 10.0],
        }
    )
    chargebacks = pd.DataFrame({"transaction_id": [1], "loss_amount_usd": [10.0]})

    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["high", "chargeback_rate"] == 0.25


def test_chargeback_for_unscored_transaction_is_ignored():
    scored = pd.DataFrame({"transaction_id": [1], "risk_label": ["low"], "amount_usd": [10.0]})
    chargebacks = pd.DataFrame({"transaction_id": [1, 999], "loss_amount_usd": [10.0, 5000.0]})

    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["low", "fraud_loss_usd"] == 10.0
    assert len(summary) == 1
