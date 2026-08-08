"""Probability of profit and expected value.

Checked against identities the model must satisfy rather than golden numbers:
a probability that integrates to one, structures whose win rates must order
themselves a known way, and delta as the market's own estimate of finishing ITM.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from option_trading.analytics.greeks import compute_greeks, year_fraction
from option_trading.analytics.probability import (
    evaluate,
    terminal_probability,
)
from option_trading.models import Leg, OptionType, Proposal, Side
from option_trading.strategies.base import annotate_payoff

SPOT = 20000.0
VOL = 0.20
RATE = 0.065
NOW = datetime(2026, 8, 3, 10, 0)
EXPIRY = date(2026, 9, 3)


def make(*specs: tuple[float, OptionType, Side, float]) -> Proposal:
    """Build a proposal from (strike, right, side, entry_price) tuples."""
    legs = [
        Leg(
            underlying="NIFTY",
            expiry=EXPIRY,
            strike=strike,
            option_type=right,
            side=side,
            lots=1,
            lot_size=50,
            entry_price=price,
        )
        for strike, right, side, price in specs
    ]
    return annotate_payoff(
        Proposal(
            strategy="test",
            underlying="NIFTY",
            expiry=EXPIRY,
            legs=legs,
            rationale="",
        ),
        SPOT,
    )


def outcome_of(proposal: Proposal, steps: int = 400):
    return evaluate(
        proposal, spot=SPOT, vol=VOL, now=NOW, risk_free_rate=RATE, steps=steps
    )


# ---- the terminal distribution ------------------------------------------


def test_probability_is_monotonic_in_level():
    t = year_fraction(EXPIRY, NOW)
    levels = [SPOT * f for f in (0.7, 0.9, 1.0, 1.1, 1.3)]
    probs = [terminal_probability(SPOT, level, t, VOL, RATE) for level in levels]
    assert probs == sorted(probs)
    assert 0.0 < probs[0] < probs[-1] < 1.0


def test_probability_below_spot_is_about_half():
    """Slightly under half: lognormal median sits below the forward mean."""
    t = year_fraction(EXPIRY, NOW)
    assert terminal_probability(SPOT, SPOT, t, VOL, RATE) == pytest.approx(0.5, abs=0.05)


def test_matches_delta_as_probability_of_finishing_itm():
    """N(d2) is what makes delta a usable proxy for the chance of expiring ITM."""
    t = year_fraction(EXPIRY, NOW)
    strike = SPOT * 1.05
    itm_prob = 1.0 - terminal_probability(SPOT, strike, t, VOL, RATE)
    delta = compute_greeks(SPOT, strike, t, VOL, OptionType.CALL, RATE).delta
    # d1 exceeds d2, so delta always sits a little above the true probability.
    assert itm_prob < delta
    assert delta - itm_prob < 0.06


# ---- structures ----------------------------------------------------------


def test_long_straddle_usually_loses_and_short_straddle_usually_wins():
    """The core asymmetry the engine was previously blind to."""
    long_straddle = make(
        (20000, OptionType.CALL, Side.BUY, 480.0),
        (20000, OptionType.PUT, Side.BUY, 460.0),
    )
    short_straddle = make(
        (20000, OptionType.CALL, Side.SELL, 480.0),
        (20000, OptionType.PUT, Side.SELL, 460.0),
    )

    long_pop = outcome_of(long_straddle).win_probability
    short_pop = outcome_of(short_straddle).win_probability

    assert long_pop < 0.5 < short_pop
    # They are opposite sides of one trade, so their probabilities complete.
    assert long_pop + short_pop == pytest.approx(1.0, abs=0.01)


def test_wider_condor_wins_more_often_than_a_narrow_one():
    def condor(width: float) -> Proposal:
        return make(
            (SPOT + width, OptionType.CALL, Side.SELL, 120.0),
            (SPOT + width + 500, OptionType.CALL, Side.BUY, 40.0),
            (SPOT - width, OptionType.PUT, Side.SELL, 130.0),
            (SPOT - width - 500, OptionType.PUT, Side.BUY, 45.0),
        )

    near = outcome_of(condor(500)).win_probability
    far = outcome_of(condor(1500)).win_probability
    assert far > near


def test_long_straddle_pays_more_when_it_wins_than_it_loses():
    """Low hit rate bought with a large payoff - the point of owning one."""
    outcome = outcome_of(
        make(
            (20000, OptionType.CALL, Side.BUY, 480.0),
            (20000, OptionType.PUT, Side.BUY, 460.0),
        )
    )
    assert outcome.win_probability < 0.5
    assert outcome.expected_win > abs(outcome.expected_loss)


def test_condor_wins_small_and_loses_big():
    """The mirror image, and why win rate alone is a bad ranking."""
    outcome = outcome_of(
        make(
            (21000, OptionType.CALL, Side.SELL, 120.0),
            (21500, OptionType.CALL, Side.BUY, 40.0),
            (19000, OptionType.PUT, Side.SELL, 130.0),
            (18500, OptionType.PUT, Side.BUY, 45.0),
        )
    )
    assert outcome.win_probability > 0.6
    assert outcome.expected_win < abs(outcome.expected_loss)


def test_fairly_priced_structure_has_no_edge():
    """A trade done at model value scores zero: the measure is risk-neutral.

    This is what makes EV readable as execution quality - anything away from
    zero is spread crossed or skew captured, not a profit forecast.
    """
    t = year_fraction(EXPIRY, NOW)
    call = compute_greeks(SPOT, SPOT, t, VOL, OptionType.CALL, RATE).price
    put = compute_greeks(SPOT, SPOT, t, VOL, OptionType.PUT, RATE).price

    outcome = outcome_of(
        make(
            (SPOT, OptionType.CALL, Side.BUY, call),
            (SPOT, OptionType.PUT, Side.BUY, put),
        )
    )
    # Scaled by the 50-lot multiplier, so allow a few rupees of quadrature error.
    assert outcome.expected_value == pytest.approx(0.0, abs=SPOT * 0.02)


def test_overpaying_shows_up_as_negative_edge():
    t = year_fraction(EXPIRY, NOW)
    fair = compute_greeks(SPOT, SPOT, t, VOL, OptionType.CALL, RATE).price

    cheap = outcome_of(make((SPOT, OptionType.CALL, Side.BUY, fair)))
    dear = outcome_of(make((SPOT, OptionType.CALL, Side.BUY, fair * 1.2)))

    assert dear.expected_value < cheap.expected_value
    assert dear.edge_ratio < cheap.edge_ratio


def test_edge_ratio_is_scale_free():
    """A 10-lot trade must not outrank the same trade in 1 lot."""
    one = make((SPOT, OptionType.CALL, Side.BUY, 400.0))
    ten = make((SPOT, OptionType.CALL, Side.BUY, 400.0))
    ten.legs = [Leg(**{**leg.__dict__, "lots": 10}) for leg in ten.legs]

    a, b = outcome_of(one), outcome_of(ten)
    assert b.expected_value == pytest.approx(a.expected_value * 10, rel=1e-6)
    assert b.edge_ratio == pytest.approx(a.edge_ratio, rel=1e-6)


# ---- robustness ----------------------------------------------------------


def test_integration_converges():
    proposal = make(
        (20000, OptionType.CALL, Side.BUY, 480.0),
        (20000, OptionType.PUT, Side.BUY, 460.0),
    )
    coarse = outcome_of(proposal, steps=100)
    fine = outcome_of(proposal, steps=2000)
    assert coarse.win_probability == pytest.approx(fine.win_probability, abs=0.02)


def test_returns_none_rather_than_guessing_without_vol():
    proposal = make((SPOT, OptionType.CALL, Side.BUY, 400.0))
    assert evaluate(proposal, spot=SPOT, vol=0.0, now=NOW) is None
    assert evaluate(proposal, spot=0.0, vol=VOL, now=NOW) is None


def test_expired_proposal_does_not_divide_by_zero():
    past = make((SPOT, OptionType.CALL, Side.BUY, 400.0))
    past.expiry = EXPIRY
    result = evaluate(
        past, spot=SPOT, vol=VOL, now=datetime.combine(EXPIRY, datetime.min.time())
        + timedelta(hours=16), risk_free_rate=RATE,
    )
    # Past expiry `year_fraction` floors rather than going negative, so this
    # still returns a degenerate-but-finite answer instead of raising.
    assert result is None or 0.0 <= result.win_probability <= 1.0
