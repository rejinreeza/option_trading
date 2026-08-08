"""Strategy construction and the entry gates."""

from __future__ import annotations

import pytest

from option_trading.config import ExecutionConfig, FilterConfig
from option_trading.models import OptionType, Side
from option_trading.strategies import (
    IronCondor,
    LongStraddle,
    LongStrangle,
    ShortStraddle,
    StrategyContext,
)


def context(chain, iv_rank=None):
    return StrategyContext(
        chain=chain,
        atm_iv=chain.atm_iv(0.065),
        iv_rank=iv_rank,
        risk_free_rate=0.065,
        execution=ExecutionConfig(slippage_pct=0.0),
    )


# ---- long straddle -------------------------------------------------------


def test_long_straddle_structure(chain_factory):
    chain = chain_factory(vol=0.15, dte=7)
    proposal = LongStraddle(filters=FilterConfig()).evaluate(context(chain))

    assert proposal is not None
    assert len(proposal.legs) == 2
    assert {leg.option_type for leg in proposal.legs} == {OptionType.CALL, OptionType.PUT}
    assert all(leg.side is Side.BUY for leg in proposal.legs)
    # Both legs sit on the same, at-the-money strike.
    assert len({leg.strike for leg in proposal.legs}) == 1
    assert proposal.legs[0].strike == chain.atm_strike


def test_long_straddle_risk_is_the_debit(chain_factory):
    chain = chain_factory(vol=0.15, dte=7)
    proposal = LongStraddle(filters=FilterConfig()).evaluate(context(chain))

    assert proposal.net_debit > 0
    assert proposal.max_loss == pytest.approx(proposal.net_debit, rel=1e-3)
    assert proposal.max_profit is None  # unbounded upside
    assert len(proposal.breakevens) == 2
    # Breakevens straddle the spot symmetrically.
    lower, upper = proposal.breakevens
    assert lower < chain.underlying_value < upper


def test_long_straddle_skipped_when_vol_is_expensive(chain_factory):
    """Buying premium at high IV is the mistake the gate exists to prevent."""
    chain = chain_factory(vol=0.45, dte=7)
    assert LongStraddle(filters=FilterConfig()).evaluate(context(chain)) is None


def test_long_straddle_uses_iv_rank_when_history_exists(chain_factory):
    chain = chain_factory(vol=0.45, dte=7)
    strategy = LongStraddle(filters=FilterConfig())

    # Absolute IV is high, but rank says it is cheap for this underlying.
    assert strategy.evaluate(context(chain, iv_rank=10.0)) is not None
    # Rank says expensive - rejected despite identical prices.
    assert strategy.evaluate(context(chain, iv_rank=90.0)) is None


def test_long_straddle_respects_dte_window(chain_factory):
    strategy = LongStraddle(filters=FilterConfig())
    assert strategy.evaluate(context(chain_factory(vol=0.15, dte=1))) is None
    assert strategy.evaluate(context(chain_factory(vol=0.15, dte=90))) is None
    assert strategy.evaluate(context(chain_factory(vol=0.15, dte=10))) is not None


def test_long_straddle_rejects_wide_markets(chain_factory):
    chain = chain_factory(vol=0.15, dte=7, spread_pct=40.0)
    assert LongStraddle(filters=FilterConfig()).evaluate(context(chain)) is None


def test_gate_explains_rejection(chain_factory):
    chain = chain_factory(vol=0.15, dte=1)
    reason = LongStraddle(filters=FilterConfig()).gate(context(chain))
    assert reason and "expiry" in reason


# ---- short straddle ------------------------------------------------------


def test_short_straddle_is_a_credit_with_undefined_risk(chain_factory):
    chain = chain_factory(vol=0.45, dte=7)
    proposal = ShortStraddle(filters=FilterConfig()).evaluate(context(chain))

    assert proposal is not None
    assert all(leg.side is Side.SELL for leg in proposal.legs)
    assert proposal.net_debit < 0  # credit received
    assert proposal.max_loss is None  # unbounded
    assert proposal.max_profit == pytest.approx(-proposal.net_debit, rel=1e-3)


def test_short_straddle_skipped_when_vol_is_cheap(chain_factory):
    chain = chain_factory(vol=0.12, dte=7)
    assert ShortStraddle(filters=FilterConfig()).evaluate(context(chain)) is None


# ---- strangle ------------------------------------------------------------


def test_long_strangle_legs_straddle_the_spot(chain_factory):
    chain = chain_factory(vol=0.15, dte=20, n_strikes=61)
    proposal = LongStrangle(filters=FilterConfig()).evaluate(context(chain))

    assert proposal is not None
    call = next(l for l in proposal.legs if l.option_type is OptionType.CALL)
    put = next(l for l in proposal.legs if l.option_type is OptionType.PUT)
    assert put.strike < chain.underlying_value < call.strike
    # A strangle is cheaper than the straddle it is derived from.
    straddle = LongStraddle(filters=FilterConfig()).evaluate(context(chain))
    assert proposal.net_debit < straddle.net_debit


# ---- iron condor ---------------------------------------------------------


def test_iron_condor_is_a_defined_risk_credit(chain_factory):
    chain = chain_factory(vol=0.40, dte=20, n_strikes=81, step=50)
    proposal = IronCondor(
        params={"min_credit_to_width": 0.0}, filters=FilterConfig()
    ).evaluate(context(chain))

    assert proposal is not None
    assert len(proposal.legs) == 4
    assert proposal.net_debit < 0  # credit
    assert proposal.max_loss is not None and proposal.max_loss > 0
    assert proposal.max_profit == pytest.approx(-proposal.net_debit, rel=1e-3)

    shorts = [l for l in proposal.legs if l.side is Side.SELL]
    longs = [l for l in proposal.legs if l.side is Side.BUY]
    assert len(shorts) == 2 and len(longs) == 2

    # Wings sit outside the short strikes on both sides.
    short_call = next(l for l in shorts if l.option_type is OptionType.CALL)
    long_call = next(l for l in longs if l.option_type is OptionType.CALL)
    short_put = next(l for l in shorts if l.option_type is OptionType.PUT)
    long_put = next(l for l in longs if l.option_type is OptionType.PUT)
    assert long_call.strike > short_call.strike
    assert long_put.strike < short_put.strike


def test_iron_condor_buys_cheap_wings(chain_factory):
    """Wings priced below min_premium must not block the structure - being
    cheap is the entire point of a protective wing."""
    chain = chain_factory(vol=0.40, dte=20, n_strikes=81, step=50)
    base = {"min_credit_to_width": 0.0}

    reference = IronCondor(params=base, filters=FilterConfig()).evaluate(context(chain))
    assert reference is not None

    wing_price = min(l.entry_price for l in reference.legs if l.side is Side.BUY)
    short_price = min(l.entry_price for l in reference.legs if l.side is Side.SELL)
    assert wing_price < short_price  # wings are the cheap legs

    # A threshold that the shorts clear but the wings do not.
    threshold = (wing_price + short_price) / 2
    strategy = IronCondor(params={**base, "min_premium": threshold}, filters=FilterConfig())

    # The structure still forms, because wings are exempt from min_premium.
    proposal = strategy.evaluate(context(chain))
    assert proposal is not None
    assert min(l.entry_price for l in proposal.legs if l.side is Side.BUY) < threshold

    # Without the exemption, that same threshold rejects the wing outright.
    ctx = context(chain)
    wing_strike = min(l.strike for l in reference.legs if l.side is Side.BUY)
    assert strategy.quote_for(ctx, wing_strike, OptionType.PUT, protective=False) is None
    assert strategy.quote_for(ctx, wing_strike, OptionType.PUT, protective=True) is not None


def test_iron_condor_rejects_thin_credit(chain_factory):
    chain = chain_factory(vol=0.40, dte=20, n_strikes=81)
    strategy = IronCondor(params={"min_credit_to_width": 0.95}, filters=FilterConfig())
    assert strategy.evaluate(context(chain)) is None
