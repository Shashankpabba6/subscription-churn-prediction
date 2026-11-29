import numpy as np

from churn.config import MONTHS_RETAINED, OFFER_COST, SAVE_RATE
from churn.metrics import lift_at, offer_value, realised_profit, recall_at


def test_perfect_ranking_lift():
    y = np.array([1] * 10 + [0] * 90)
    p = np.linspace(1, 0, 100)
    assert lift_at(y, p, 0.1) == 10
    assert recall_at(y, p, 0.1) == 1


def test_offer_value_break_even():
    fee = 10.0
    p_star = OFFER_COST / (SAVE_RATE * fee * MONTHS_RETAINED)
    assert abs(offer_value(p_star, fee)) < 1e-9
    assert offer_value(p_star + 0.01, fee) > 0 > offer_value(p_star - 0.01, fee)


def test_realised_profit():
    y = np.array([1, 0, 1, 0])
    fee = np.full(4, 10.0)
    target = np.array([1, 1, 0, 0])
    expected = SAVE_RATE * 10 * MONTHS_RETAINED - 2 * OFFER_COST
    assert np.isclose(realised_profit(y, target, fee), expected)
