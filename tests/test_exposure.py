"""Portfolio greeks, the diversification limit, and physical settlement.

These are the two ways the engine could lose real money that position counting
cannot see: a book that is secretly one big bet, and a stock short that turns
into a delivery obligation.
"""

from __future__ import annotations

from datetime import date, datetime, time as time_of_day, timedelta

import pytest
from conftest import make_chain
from test_engine import FakeClient, make_config, make_engine

from option_trading.brokers.paper import PaperBroker
from option_trading.config import StrategyConfig
from option_trading.engine.exposure import book_exposure, legs_exposure
from option_trading.engine.risk import RiskManager
from option_trading.engine.runner import Engine
from option_trading.models import Leg, OptionType, Side

CHAIN = None


def straddle_legs(chain, side=Side.BUY, lots=1):
    return [
        Leg("TEST", chain.expiry, chain.atm_strike, right, side, lots, 50, 400.0)
        for right in (OptionType.CALL, OptionType.PUT)
    ]


# ---- the greeks themselves ----------------------------------------------


def test_long_and_short_are_exact_mirrors():
    chain = make_chain(vol=0.20, dte=10)
    long = legs_exposure(straddle_legs(chain, Side.BUY), chain)
    short = legs_exposure(straddle_legs(chain, Side.SELL), chain)

    assert long.vega == pytest.approx(-short.vega)
    assert long.theta == pytest.approx(-short.theta)
    assert long.gamma == pytest.approx(-short.gamma)


def test_long_options_pay_to_wait():
    """Long vega, negative theta - the trade-off a straddle buyer accepts."""
    chain = make_chain(vol=0.20, dte=10)
    exposure = legs_exposure(straddle_legs(chain), chain)

    assert exposure.vega > 0
    assert exposure.theta < 0


def test_a_straddle_is_roughly_delta_neutral():
    chain = make_chain(vol=0.20, dte=10)
    exposure = legs_exposure(straddle_legs(chain), chain)
    # ATM call and put deltas nearly cancel; what is left is the forward drift.
    assert abs(exposure.delta) < 0.05 * chain.underlying_value * 50


def test_exposure_scales_with_size():
    chain = make_chain(vol=0.20, dte=10)
    one = legs_exposure(straddle_legs(chain, lots=1), chain)
    five = legs_exposure(straddle_legs(chain, lots=5), chain)
    assert five.vega == pytest.approx(one.vega * 5)


def test_exposures_add():
    chain = make_chain(vol=0.20, dte=10)
    long = legs_exposure(straddle_legs(chain, Side.BUY), chain)
    short = legs_exposure(straddle_legs(chain, Side.SELL), chain)
    combined = long + short

    assert combined.vega == pytest.approx(0.0, abs=1e-6)
    assert combined.positions == 2


def test_unpriceable_position_is_counted_not_ignored(tmp_path):
    """A book that looks smaller than it is would be the worst kind of wrong."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    position = engine.portfolio.open_positions[0]
    position.underlying = "GONE"

    total = book_exposure([position], lambda p: None)
    assert total.unpriced == 1
    assert total.vega == 0.0


# ---- the diversification limit -------------------------------------------


def test_repeated_long_vol_trades_hit_the_vega_cap(tmp_path):
    """The 2026-08-03 failure: five slots, five long-vega trades, one tick.

    Every chain here is a different underlying, so nothing a position counter
    or a per-underlying limit can see would stop this.
    """
    chains = {
        name: make_chain(underlying=name, vol=0.15, dte=7)
        for name in ("AAA", "BBB", "CCC", "DDD", "EEE")
    }
    config = make_config(tmp_path)
    config.underlyings = list(chains)
    config.risk.max_positions = 5
    config.risk.max_net_vega_pct = 1.5
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    engine = Engine(config, client=FakeClient(chains), broker=broker)

    engine.tick()

    opened = len(engine.portfolio.open_positions)
    assert 0 < opened < 5, "vega cap should stop the book before it fills"

    limit = config.risk.capital * config.risk.max_net_vega_pct / 100.0
    assert abs(engine.book_exposure().vega) <= limit


def test_a_generous_cap_lets_them_all_through(tmp_path):
    """Proves the previous test measures the cap, not some other refusal."""
    chains = {
        name: make_chain(underlying=name, vol=0.15, dte=7)
        for name in ("AAA", "BBB", "CCC", "DDD", "EEE")
    }
    config = make_config(tmp_path)
    config.underlyings = list(chains)
    config.risk.max_positions = 5
    config.risk.max_net_vega_pct = 100.0
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    engine = Engine(config, client=FakeClient(chains), broker=broker)

    engine.tick()
    assert len(engine.portfolio.open_positions) == 5


def test_opposing_exposure_is_not_penalised(tmp_path):
    """Net, not gross: a short-vol trade against a long-vol book reduces risk."""
    chain = make_chain(vol=0.20, dte=10)
    manager = RiskManager(make_config(tmp_path).risk)

    long = legs_exposure(straddle_legs(chain, Side.BUY, lots=20), chain)
    short = legs_exposure(straddle_legs(chain, Side.SELL, lots=20), chain)

    assert manager.check_exposure(long, long) is not None
    assert manager.check_exposure(long, short) is None


def test_the_reason_names_the_direction(tmp_path):
    chain = make_chain(vol=0.20, dte=10)
    manager = RiskManager(make_config(tmp_path).risk)
    big = legs_exposure(straddle_legs(chain, Side.BUY, lots=20), chain)

    reason = manager.check_exposure(big, big)
    assert "vega" in reason and "long vol" in reason


def test_zero_limit_disables_the_check(tmp_path):
    chain = make_chain(vol=0.20, dte=10)
    config = make_config(tmp_path)
    config.risk.max_net_vega_pct = 0.0
    config.risk.max_net_delta_pct = 0.0
    manager = RiskManager(config.risk)

    huge = legs_exposure(straddle_legs(chain, Side.BUY, lots=20), chain)
    assert manager.check_exposure(huge, huge) is None


# ---- physical settlement -------------------------------------------------


def stock_engine(tmp_path, dte, **overrides):
    chain = make_chain(underlying="TEST", vol=0.15, dte=dte)
    chain.is_index = False
    engine = make_engine(tmp_path, chain, **overrides)
    return engine, chain


def test_stock_option_is_closed_before_settlement(tmp_path):
    """A short leg finishing ITM on a stock is a delivery obligation."""
    engine, chain = stock_engine(tmp_path, dte=10)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Roll the position to within the buffer.
    position = engine.portfolio.open_positions[0]
    position.expiry = date.today() + timedelta(days=2)
    engine._chains.clear()
    engine._chains[f"TEST:{position.expiry.isoformat()}"] = chain

    closed = engine.manage_exits()
    assert len(closed) == 1
    assert "physical settlement" in closed[0].exit_reason


def test_index_options_are_exempt(tmp_path):
    """Index options are cash settled; forcing them out would cost money."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=10))
    engine.tick()

    position = engine.portfolio.open_positions[0]
    position.expiry = date.today() + timedelta(days=2)
    engine._chains.clear()
    engine._chains[f"TEST:{position.expiry.isoformat()}"] = engine.client.chains["TEST"]

    closed = engine.manage_exits()
    assert not any("physical settlement" in p.exit_reason for p in closed)


def test_stock_option_outside_the_buffer_is_left_alone(tmp_path):
    engine, chain = stock_engine(tmp_path, dte=10)
    engine.tick()
    closed = engine.manage_exits()
    assert not any("physical settlement" in p.exit_reason for p in closed)


def test_settlement_beats_the_strategy_exit_rule(tmp_path):
    """Not overridable: exit_dte is pushed out of the way and it still fires."""
    engine, chain = stock_engine(
        tmp_path, dte=10, strategies=[StrategyConfig(name="long_straddle", params={"exit_dte": -999})]
    )
    engine.tick()
    position = engine.portfolio.open_positions[0]
    position.expiry = date.today() + timedelta(days=1)
    engine._chains.clear()
    engine._chains[f"TEST:{position.expiry.isoformat()}"] = chain

    closed = engine.manage_exits()
    assert len(closed) == 1
    assert "physical settlement" in closed[0].exit_reason


def test_is_index_is_stamped_at_entry(tmp_path):
    """The exit rule must know a stock is a stock even if a later fetch cannot say."""
    engine, _ = stock_engine(tmp_path, dte=10)
    engine.tick()
    assert engine.portfolio.open_positions[0].meta["is_index"] is False


def test_buffer_of_zero_disables_it(tmp_path):
    engine, chain = stock_engine(tmp_path, dte=10)
    engine.config.risk.stock_expiry_buffer_days = 0
    engine.tick()

    position = engine.portfolio.open_positions[0]
    position.expiry = date.today() + timedelta(days=1)
    engine._chains.clear()
    engine._chains[f"TEST:{position.expiry.isoformat()}"] = chain

    closed = engine.manage_exits()
    assert not any("physical settlement" in p.exit_reason for p in closed)
