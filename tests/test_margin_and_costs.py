"""Payoff mathematics, margin classification, and the Indian cost model."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from option_trading.costs import leg_costs, round_trip_costs
from option_trading.margin import (
    estimate_margin,
    is_defined_risk,
    net_quantity,
    worst_case_loss,
)
from option_trading.models import Leg, OptionType, Side

EXPIRY = date.today() + timedelta(days=7)


def leg(strike, option_type, side, lots=1, price=100.0, lot_size=50):
    return Leg(
        underlying="TEST",
        expiry=EXPIRY,
        strike=strike,
        option_type=option_type,
        side=side,
        lots=lots,
        lot_size=lot_size,
        entry_price=price,
    )


def test_long_straddle_payoff():
    legs = [
        leg(20_000, OptionType.CALL, Side.BUY, price=200),
        leg(20_000, OptionType.PUT, Side.BUY, price=180),
    ]
    debit = (200 + 180) * 50

    # At the strike both legs expire worthless: the full debit is lost.
    assert sum(l.payoff_at(20_000) for l in legs) == pytest.approx(-debit)
    # Breakeven sits one debit's width away.
    assert sum(l.payoff_at(20_380) for l in legs) == pytest.approx(0.0, abs=1e-6)
    assert sum(l.payoff_at(19_620) for l in legs) == pytest.approx(0.0, abs=1e-6)
    # Beyond that it profits in both directions.
    assert sum(l.payoff_at(21_000) for l in legs) > 0
    assert sum(l.payoff_at(19_000) for l in legs) > 0


def test_long_straddle_worst_case_is_the_debit():
    legs = [
        leg(20_000, OptionType.CALL, Side.BUY, price=200),
        leg(20_000, OptionType.PUT, Side.BUY, price=180),
    ]
    assert worst_case_loss(legs) == pytest.approx((200 + 180) * 50)


def test_long_only_blocks_no_margin():
    legs = [leg(20_000, OptionType.CALL, Side.BUY)]
    assert is_defined_risk(legs)
    assert estimate_margin(legs) == 0.0


def test_naked_short_is_not_defined_risk():
    legs = [leg(20_000, OptionType.CALL, Side.SELL)]
    assert not is_defined_risk(legs)
    assert net_quantity(legs, OptionType.CALL) == -50
    # Margin falls back to a percentage of notional.
    assert estimate_margin(legs) == pytest.approx(0.12 * 20_000 * 50)


def test_short_straddle_is_not_defined_risk():
    legs = [
        leg(20_000, OptionType.CALL, Side.SELL, price=200),
        leg(20_000, OptionType.PUT, Side.SELL, price=180),
    ]
    assert not is_defined_risk(legs)
    assert estimate_margin(legs) > 100_000


def test_iron_condor_is_defined_risk():
    legs = [
        leg(20_300, OptionType.CALL, Side.SELL, price=60),
        leg(20_500, OptionType.CALL, Side.BUY, price=25),
        leg(19_700, OptionType.PUT, Side.SELL, price=55),
        leg(19_500, OptionType.PUT, Side.BUY, price=22),
    ]
    assert is_defined_risk(legs)

    credit = (60 - 25 + 55 - 22) * 50
    width = 200 * 50
    assert worst_case_loss(legs) == pytest.approx(width - credit)
    # A credit structure is margined at its worst case, not on notional.
    assert estimate_margin(legs) == pytest.approx(width - credit)


def test_debit_spread_blocks_no_extra_margin():
    """The debit already paid IS the max loss, so charging margin as well would
    reserve the same rupees twice."""
    legs = [
        leg(20_000, OptionType.CALL, Side.BUY, price=200),
        leg(20_200, OptionType.CALL, Side.SELL, price=120),
    ]
    debit = (200 - 120) * 50
    assert is_defined_risk(legs)
    assert worst_case_loss(legs) == pytest.approx(debit)
    assert estimate_margin(legs) == pytest.approx(0.0)


def test_partial_hedge_reduces_naked_margin():
    """Two shorts against one long is only one lot naked, not two."""
    two_naked = [leg(20_000, OptionType.CALL, Side.SELL, lots=2)]
    partly_hedged = [
        leg(20_000, OptionType.CALL, Side.SELL, lots=2),
        leg(20_400, OptionType.CALL, Side.BUY, lots=1),
    ]
    assert estimate_margin(partly_hedged) == pytest.approx(
        estimate_margin(two_naked) / 2
    )


def test_stt_applies_only_to_sales():
    buy = leg_costs(price=200, quantity=50, side=Side.BUY)
    sell = leg_costs(price=200, quantity=50, side=Side.SELL)
    assert buy.stt == 0.0
    assert sell.stt == pytest.approx(0.001 * 200 * 50)
    assert buy.stamp > 0 and sell.stamp == 0.0


def test_costs_scale_with_turnover():
    small = leg_costs(price=10, quantity=50, side=Side.SELL).total
    large = leg_costs(price=500, quantity=50, side=Side.SELL).total
    assert large > small > 20.0  # brokerage is the floor


def test_round_trip_costs_exceed_a_single_leg():
    one_way = leg_costs(200, 50, Side.BUY).total
    both_ways = round_trip_costs(200, 240, 50, Side.BUY)
    assert both_ways > one_way
