"""Black-Scholes correctness, checked against identities rather than fixtures."""

from __future__ import annotations

import math

import pytest

from option_trading.analytics.greeks import (
    bs_price,
    compute_greeks,
    implied_vol,
    year_fraction,
)
from option_trading.models import OptionType

R = 0.065


def test_put_call_parity():
    """C - P must equal S - K*e^(-rT) for any inputs. The strongest single check."""
    spot, strike, t, vol = 20_000.0, 20_100.0, 0.25, 0.18
    call = bs_price(spot, strike, t, vol, OptionType.CALL, r=R)
    put = bs_price(spot, strike, t, vol, OptionType.PUT, r=R)
    assert call - put == pytest.approx(spot - strike * math.exp(-R * t), abs=1e-6)


def test_price_exceeds_intrinsic():
    itm_call = bs_price(20_500, 20_000, 0.1, 0.15, OptionType.CALL, r=R)
    assert itm_call > 500.0

    itm_put = bs_price(19_500, 20_000, 0.1, 0.15, OptionType.PUT, r=R)
    assert itm_put > 20_000 * math.exp(-R * 0.1) - 19_500 - 1


def test_price_is_monotonic_in_vol():
    prices = [
        bs_price(20_000, 20_000, 0.25, vol, OptionType.CALL, r=R)
        for vol in (0.05, 0.10, 0.20, 0.40)
    ]
    assert prices == sorted(prices)


def test_zero_time_returns_intrinsic():
    assert bs_price(20_500, 20_000, 0.0, 0.2, OptionType.CALL, r=R) == 500.0
    assert bs_price(19_500, 20_000, 0.0, 0.2, OptionType.CALL, r=R) == 0.0


@pytest.mark.parametrize("vol", [0.08, 0.15, 0.30, 0.65])
@pytest.mark.parametrize("strike", [18_000, 20_000, 22_000])
def test_implied_vol_round_trips(vol, strike):
    """Pricing at a known vol then solving must return that vol."""
    spot, t = 20_000.0, 0.15
    for option_type in (OptionType.CALL, OptionType.PUT):
        price = bs_price(spot, strike, t, vol, option_type, r=R)
        if price < 0.05:
            continue
        solved = implied_vol(price, spot, strike, t, option_type, r=R)
        assert solved == pytest.approx(vol, abs=1e-3)


def test_implied_vol_rejects_impossible_price():
    # Below intrinsic: no volatility can produce it.
    assert implied_vol(10.0, 20_500, 20_000, 0.1, OptionType.CALL, r=R) is None
    # Above the underlying: likewise impossible for a call.
    assert implied_vol(25_000.0, 20_000, 20_000, 0.1, OptionType.CALL, r=R) is None


def test_call_and_put_delta_differ_by_one():
    spot, strike, t, vol = 20_000.0, 20_200.0, 0.2, 0.16
    call = compute_greeks(spot, strike, t, vol, OptionType.CALL, r=R)
    put = compute_greeks(spot, strike, t, vol, OptionType.PUT, r=R)
    assert call.delta - put.delta == pytest.approx(1.0, abs=1e-6)
    # Gamma and vega are identical for a call and put at the same strike.
    assert call.gamma == pytest.approx(put.gamma, abs=1e-9)
    assert call.vega == pytest.approx(put.vega, abs=1e-9)


def test_delta_bounds_and_direction():
    deep_itm = compute_greeks(25_000, 20_000, 0.1, 0.15, OptionType.CALL, r=R)
    deep_otm = compute_greeks(15_000, 20_000, 0.1, 0.15, OptionType.CALL, r=R)
    assert deep_itm.delta > 0.98
    assert deep_otm.delta < 0.02
    assert -1.0 <= compute_greeks(20_000, 20_000, 0.1, 0.15, OptionType.PUT, r=R).delta <= 0.0


def test_long_option_theta_is_negative():
    """Time decay always works against the owner of an option."""
    for option_type in (OptionType.CALL, OptionType.PUT):
        greeks = compute_greeks(20_000, 20_000, 0.05, 0.20, option_type, r=R)
        assert greeks.theta < 0


def test_year_fraction_shrinks_toward_expiry():
    from datetime import date, datetime, timedelta

    expiry = date.today() + timedelta(days=10)
    far = year_fraction(expiry, datetime.now())
    near = year_fraction(expiry, datetime.now() + timedelta(days=9))
    assert far > near > 0
