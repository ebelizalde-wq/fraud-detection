"""End-to-end checks on the real data files in data/.

These guard the business outcomes: known fraud is flagged, legitimate
customers are not marked high risk, and the summary reconciles to the inputs.
If the data files change, review the expectations below with fraud ops.
"""
import pytest

from analyze_fraud import load_inputs, main, score_transactions, summarize_results


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


@pytest.fixture(scope="module")
def scored(inputs):
    accounts, transactions, _ = inputs
    return score_transactions(transactions, accounts)


# --- Input data consistency ----------------------------------------------------

def test_transaction_ids_are_unique(inputs):
    _, transactions, _ = inputs
    assert transactions["transaction_id"].is_unique


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    unknown = set(chargebacks["transaction_id"]) - set(transactions["transaction_id"])
    assert not unknown, f"Chargebacks for unknown transactions: {sorted(unknown)}"


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    in_file = transactions["transaction_id"].isin(chargebacks["transaction_id"]).astype(int)
    assert (in_file == transactions["chargeback_within_60d"]).all()


def test_chargeback_losses_are_positive(inputs):
    _, _, chargebacks = inputs
    assert (chargebacks["loss_amount_usd"] > 0).all()


# --- Scoring outcomes on real data ----------------------------------------------

def test_scores_and_labels_are_valid(scored):
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_every_known_fraud_is_flagged(scored, inputs):
    _, _, chargebacks = inputs
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    missed = fraud.loc[fraud["risk_label"] == "low", "transaction_id"].tolist()
    assert not missed, f"Known fraud rated low risk: {missed}"


def test_no_legitimate_transaction_is_high_risk(scored, inputs):
    _, _, chargebacks = inputs
    legit = scored[~scored["transaction_id"].isin(chargebacks["transaction_id"])]
    false_alarms = legit.loc[legit["risk_label"] == "high", "transaction_id"].tolist()
    assert not false_alarms, f"Legitimate transactions rated high: {false_alarms}"


# --- Summary reconciles to the inputs -------------------------------------------

def test_summary_reconciles_to_inputs(scored, inputs):
    _, transactions, chargebacks = inputs
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary.notna().all().all()


def test_report_runs_and_prints_both_sections(capsys):
    main()
    output = capsys.readouterr().out
    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
    assert "fraud_loss_usd" in output
