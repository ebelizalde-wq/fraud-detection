import pytest

from risk_rules import label_risk, score_transaction


def safe_tx(**overrides):
    """A low-risk baseline transaction that scores 0; tests change one signal at a time."""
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


def test_safe_baseline_scores_zero():
    assert score_transaction(safe_tx()) == 0


# --- Risk labels -------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),  # exact medium cutoff
        (59, "medium"),
        (60, "high"),  # exact high cutoff
        (100, "high"),
    ],
)
def test_label_risk_thresholds(score, expected):
    assert label_risk(score) == expected


# --- Each signal on its own: exact points, including tier boundaries ---------
# Each row is (value, points). Pinning the points means a changed weight or a
# shifted cutoff (e.g. >= 70 becoming > 70) fails a test.

@pytest.mark.parametrize(
    "device_risk_score, points",
    [(0, 0), (39, 0), (40, 10), (69, 10), (70, 25), (100, 25)],
)
def test_device_risk_points(device_risk_score, points):
    assert score_transaction(safe_tx(device_risk_score=device_risk_score)) == points


@pytest.mark.parametrize("is_international, points", [(0, 0), (1, 15)])
def test_international_points(is_international, points):
    assert score_transaction(safe_tx(is_international=is_international)) == points


@pytest.mark.parametrize(
    "amount_usd, points",
    [(0, 0), (499.99, 0), (500, 10), (999.99, 10), (1000, 25), (1200, 25)],
)
def test_large_amount_adds_risk(amount_usd, points):
    assert score_transaction(safe_tx(amount_usd=amount_usd)) == points


@pytest.mark.parametrize(
    "velocity_24h, points",
    [(0, 0), (2, 0), (3, 5), (5, 5), (6, 20), (10, 20)],
)
def test_velocity_points(velocity_24h, points):
    assert score_transaction(safe_tx(velocity_24h=velocity_24h)) == points


@pytest.mark.parametrize(
    "failed_logins_24h, points",
    [(0, 0), (1, 0), (2, 10), (4, 10), (5, 20), (8, 20)],
)
def test_failed_login_points(failed_logins_24h, points):
    assert score_transaction(safe_tx(failed_logins_24h=failed_logins_24h)) == points


@pytest.mark.parametrize(
    "prior_chargebacks, points",
    [(0, 0), (1, 5), (2, 20), (5, 20)],
)
def test_prior_chargeback_points(prior_chargebacks, points):
    assert score_transaction(safe_tx(prior_chargebacks=prior_chargebacks)) == points


# --- Direction: a stronger warning sign never lowers the score ---------------

@pytest.mark.parametrize(
    "field, values",
    [
        ("device_risk_score", [0, 40, 70, 100]),
        ("is_international", [0, 1]),
        ("amount_usd", [0, 500, 1000, 5000]),
        ("velocity_24h", [1, 3, 6, 10]),
        ("failed_logins_24h", [0, 2, 5, 10]),
        ("prior_chargebacks", [0, 1, 2, 5]),
    ],
)
def test_stronger_signal_never_lowers_score(field, values):
    scores = [score_transaction(safe_tx(**{field: v})) for v in values]
    assert scores == sorted(scores), f"{field} scores went down: {scores}"
    assert scores[-1] > scores[0], f"{field} never adds risk: {scores}"


# --- Combinations and limits -------------------------------------------------

def test_signals_add_together():
    tx = safe_tx(device_risk_score=45, is_international=1, velocity_24h=3)
    assert score_transaction(tx) == 10 + 15 + 5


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
