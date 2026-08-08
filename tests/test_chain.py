"""Chain geometry, forward derivation, and IV recovery."""

from __future__ import annotations

import pytest

from option_trading.models import OptionType

RISK_FREE = 0.065


def test_strike_geometry(chain):
    assert chain.strike_step == 50.0
    assert chain.atm_strike == 20_000.0
    assert chain.nearest_strike(20_024) == 20_000.0
    assert chain.nearest_strike(20_026) == 20_050.0


def test_offset_strike_walks_the_ladder(chain):
    atm = chain.atm_strike
    assert chain.offset_strike(atm, 2) == atm + 100.0
    assert chain.offset_strike(atm, -3) == atm - 150.0
    # Walking past the end of the listed range yields nothing rather than a
    # strike that does not exist.
    assert chain.offset_strike(atm, 999) is None


def test_offset_strike_skips_gaps(chain_factory):
    """A missing strike must not shift the ladder arithmetic."""
    chain = chain_factory()
    removed = chain.atm_strike + 100.0
    chain.quotes = {k: v for k, v in chain.quotes.items() if k[0] != removed}

    atm = chain.atm_strike
    # With 20100 gone, two steps up is 20150, not 20100.
    assert chain.offset_strike(atm, 2) == atm + 150.0


def test_solve_iv_recovers_the_input_vol(chain_factory):
    chain = chain_factory(vol=0.22, spread_pct=0.0)
    for strike in chain.strikes_within(2.0):
        for option_type in (OptionType.CALL, OptionType.PUT):
            quote = chain.get(strike, option_type)
            if quote is None or quote.mid < 1.0:
                continue
            assert chain.solve_iv(quote, RISK_FREE) == pytest.approx(0.22, abs=5e-3)


def test_atm_iv_matches(chain_factory):
    chain = chain_factory(vol=0.18, spread_pct=0.0)
    assert chain.atm_iv(RISK_FREE) == pytest.approx(0.18, abs=3e-3)


def test_forward_is_recovered_from_parity(chain_factory):
    """The parity forward must find the basis baked into the quotes."""
    chain = chain_factory(spot=20_000.0, basis=-40.0, spread_pct=0.0)
    forward = chain.forward_price(RISK_FREE)
    assert forward == pytest.approx(19_960.0, abs=2.0)


def test_forward_removes_the_call_put_iv_gap(chain_factory):
    """The regression this guards: pricing off spot when the market prices off
    the forward manufactures a call/put IV gap that is not really there."""
    chain = chain_factory(spot=20_000.0, basis=-60.0, vol=0.20, spread_pct=0.0)
    atm = chain.atm_strike
    call_iv = chain.solve_iv(chain.get(atm, OptionType.CALL), RISK_FREE)
    put_iv = chain.solve_iv(chain.get(atm, OptionType.PUT), RISK_FREE)
    assert abs(call_iv - put_iv) < 0.005


def test_strike_by_delta(chain_factory):
    chain = chain_factory(vol=0.15, dte=30, n_strikes=41)
    strike = chain.strike_by_delta(0.25, OptionType.CALL, RISK_FREE)
    assert strike is not None
    assert strike > chain.underlying_value  # a 0.25-delta call is out of the money

    greeks = chain.greeks_for(chain.get(strike, OptionType.CALL), RISK_FREE)
    assert greeks.delta == pytest.approx(0.25, abs=0.06)


def test_put_delta_selection_is_below_spot(chain_factory):
    chain = chain_factory(vol=0.15, dte=30, n_strikes=41)
    strike = chain.strike_by_delta(0.25, OptionType.PUT, RISK_FREE)
    assert strike is not None and strike < chain.underlying_value


def test_liquidity_filter_rejects_wide_markets(chain_factory):
    wide = chain_factory(spread_pct=40.0)
    quote = wide.get(wide.atm_strike, OptionType.CALL)
    assert not wide.is_tradable(quote, max_spread_pct=8.0, min_open_interest=100, min_volume=0, min_premium=1.0)

    tight = chain_factory(spread_pct=1.0)
    quote = tight.get(tight.atm_strike, OptionType.CALL)
    assert tight.is_tradable(quote, max_spread_pct=8.0, min_open_interest=100, min_volume=0, min_premium=1.0)


def test_cheap_wings_are_not_rejected_for_percentage_spread(chain_factory):
    """A one-tick spread on a 15-paise wing scores 33% but is the tightest
    market possible. Without the absolute-tick escape, no defined-risk
    structure could ever buy its wings."""
    chain = chain_factory()
    strike = chain.strikes[-1]
    quote = chain.get(strike, OptionType.CALL)

    from dataclasses import replace

    cheap = replace(quote, bid=0.15, ask=0.20, last=0.15)
    assert cheap.spread_pct > 25  # percentage test alone would reject it

    # Percentage-only: rejected.
    assert not chain.is_tradable(
        cheap, max_spread_pct=8.0, min_open_interest=100, min_volume=0,
        min_premium=0.0, max_spread_ticks=0.0,
    )
    # With a 2-tick absolute allowance: accepted.
    assert chain.is_tradable(
        cheap, max_spread_pct=8.0, min_open_interest=100, min_volume=0,
        min_premium=0.0, max_spread_ticks=2.0,
    )
    # The escape is narrow - a genuinely wide market is still rejected.
    wide = replace(quote, bid=0.15, ask=0.90, last=0.15)
    assert not chain.is_tradable(
        wide, max_spread_pct=8.0, min_open_interest=100, min_volume=0,
        min_premium=0.0, max_spread_ticks=2.0,
    )


def test_liquidity_filter_rejects_thin_open_interest(chain_factory):
    chain = chain_factory(open_interest=5)
    quote = chain.get(chain.atm_strike, OptionType.CALL)
    assert not chain.is_tradable(quote, max_spread_pct=8.0, min_open_interest=100, min_volume=0, min_premium=1.0)


def test_pcr_and_max_pain_are_sane(chain):
    assert chain.pcr() == pytest.approx(1.0, abs=0.3)
    assert abs(chain.max_pain() - chain.underlying_value) < 500
