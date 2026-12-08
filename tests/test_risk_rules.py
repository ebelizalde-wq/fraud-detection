from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def safe_tx(**overrides):
    """A low-risk baseline transaction; tests change one signal at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_risky_device_adds_risk():
    safe = score_transaction(safe_tx(device_risk_score=10))
    medium = score_transaction(safe_tx(device_risk_score=45))
    risky = score_transaction(safe_tx(device_risk_score=85))
    assert safe < medium < risky


def test_international_adds_risk():
    assert score_transaction(safe_tx(is_international=1)) > score_transaction(safe_tx())


def test_high_velocity_adds_risk():
    low = score_transaction(safe_tx(velocity_24h=1))
    medium = score_transaction(safe_tx(velocity_24h=3))
    high = score_transaction(safe_tx(velocity_24h=6))
    assert low < medium < high


def test_prior_chargebacks_add_risk():
    none = score_transaction(safe_tx(prior_chargebacks=0))
    one = score_transaction(safe_tx(prior_chargebacks=1))
    many = score_transaction(safe_tx(prior_chargebacks=2))
    assert none < one < many


def test_fraud_like_transaction_is_high_risk():
    tx = safe_tx(
        device_risk_score=85,
        is_international=1,
        velocity_24h=8,
        failed_logins_24h=7,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_score_is_capped_at_100():
    tx = safe_tx(
        device_risk_score=99,
        is_international=1,
        amount_usd=5000,
        velocity_24h=10,
        failed_logins_24h=10,
        prior_chargebacks=5,
    )
    assert score_transaction(tx) == 100
