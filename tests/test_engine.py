"""End-to-end engine behaviour, driven by a stub data client (no network)."""

from __future__ import annotations

from datetime import date, timedelta
from datetime import time as time_of_day

import pytest

from conftest import make_chain
from option_trading.analytics.probability import evaluate as evaluate_outcome
from option_trading.brokers.paper import PaperBroker
from option_trading.config import (
    AppConfig,
    DataConfig,
    ExecutionConfig,
    FilterConfig,
    MarketHours,
    RiskConfig,
    StrategyConfig,
)
from option_trading.data.nse import NSEError
from option_trading.engine.runner import Engine


class FakeClient:
    """Stands in for NSEClient, serving synthetic chains."""

    def __init__(self, chains: dict[str, object], is_open: bool = True):
        self.chains = chains
        self._is_open = is_open
        self.lot_sizes = None

    def chain(self, symbol, expiry):
        self._require(symbol)
        return self.chains[symbol]

    def expiries(self, symbol):
        self._require(symbol)
        return [self.chains[symbol].expiry]

    def _require(self, symbol):
        # Match NSEClient, which raises NSEError (not KeyError) for a symbol it
        # cannot serve. The engine is written to handle that.
        if symbol not in self.chains:
            raise NSEError(f"no data for {symbol}")

    def nearest_expiry(self, symbol, min_days=0, max_days=60, reference=None):
        self._require(symbol)
        expiry = self.chains[symbol].expiry
        days = (expiry - (reference or date.today())).days
        return expiry if min_days <= days <= max_days else None

    def market_status(self):
        return {"status": "Open" if self._is_open else "Close", "is_open": self._is_open}

    def clear_cache(self):
        pass


def make_config(tmp_path, **overrides):
    config = AppConfig(
        underlyings=["TEST"],
        risk=RiskConfig(
            capital=2_000_000.0,
            max_positions=5,
            max_positions_per_underlying=1,
            max_risk_per_trade_pct=2.0,
            max_deployed_pct=80.0,
        ),
        execution=ExecutionConfig(slippage_pct=0.0),
        # recordings_dir too, or every test engine archives chains into the
        # real project directory.
        data=DataConfig(
            state_dir=str(tmp_path), recordings_dir=str(tmp_path / "recordings")
        ),
        filters=FilterConfig(),
        # Tests run at arbitrary wall-clock times, so the square-off window is
        # pushed to the last second of the day. The square-off test overrides it.
        market=MarketHours(
            open_time=time_of_day(0, 0),
            close_time=time_of_day(23, 59, 59),
            square_off_time=time_of_day(23, 59, 59),
        ),
        strategies=[StrategyConfig(name="long_straddle", enabled=True)],
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def make_engine(tmp_path, chain, **overrides):
    config = make_config(tmp_path, **overrides)
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    return Engine(config, client=FakeClient({"TEST": chain}), broker=broker)


def test_scan_finds_a_candidate(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    results = engine.scan()

    assert len(results) == 1
    assert results[0].proposal.strategy == "long_straddle"
    assert results[0].decision.approved


def test_tick_opens_a_position(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    summary = engine.tick()

    assert len(summary["opened"]) == 1
    assert len(engine.portfolio.open_positions) == 1

    position = engine.portfolio.open_positions[0]
    assert position.strategy == "long_straddle"
    assert len(position.legs) == 2
    assert position.net_debit > 0
    assert position.entry_costs > 0


def test_position_is_not_reopened_next_tick(tmp_path):
    """The per-underlying limit must survive across ticks."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1


def test_target_triggers_an_exit(tmp_path):
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Volatility doubles: the straddle is worth far more than the target.
    engine.client.chains["TEST"] = make_chain(vol=0.35, dte=7)
    summary = engine.tick()

    assert len(summary["closed"]) == 1
    assert "target" in summary["closed"][0].exit_reason
    assert summary["closed"][0].realized_pnl > 0
    assert engine.portfolio.open_positions == []


def test_stop_triggers_an_exit(tmp_path):
    chain = make_chain(vol=0.20, dte=10)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Volatility collapses; the straddle loses most of its value.
    engine.client.chains["TEST"] = make_chain(vol=0.07, dte=10)
    summary = engine.tick()

    assert len(summary["closed"]) == 1
    assert "stop" in summary["closed"][0].exit_reason
    assert summary["closed"][0].realized_pnl < 0


def test_square_off_closes_everything(tmp_path):
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Widen the square-off window so this tick falls inside it.
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=time_of_day(0, 0),
    )
    summary = engine.tick()

    assert len(summary["closed"]) == 1
    assert summary["closed"][0].exit_reason == "intraday square-off"
    assert engine.portfolio.open_positions == []


def test_expired_position_is_closed(tmp_path):
    """The expiry safety net, isolated.

    `exit_dte` is pushed out of the way so the strategy's own time-based rule
    cannot fire; only the engine's unconditional expiry check can close this.
    """
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(
        tmp_path,
        chain,
        strategies=[
            StrategyConfig(name="long_straddle", params={"exit_dte": -999})
        ],
    )
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Roll the position past its expiry.
    position = engine.portfolio.open_positions[0]
    expired_id = position.id
    position.expiry = date.today() - timedelta(days=1)
    engine._chains.clear()
    engine._chains[f"TEST:{position.expiry.isoformat()}"] = chain

    summary = engine.tick()
    assert len(summary["closed"]) == 1
    assert summary["closed"][0].id == expired_id
    assert summary["closed"][0].exit_reason == "expiry reached"
    # The expired position is gone. A replacement opening in the same tick is
    # expected: exits run before entries precisely so freed capital is reusable.
    assert expired_id not in {p.id for p in engine.portfolio.open_positions}


def test_state_survives_a_restart(tmp_path):
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    original = engine.portfolio.open_positions[0]

    # A brand new Engine over the same state directory.
    revived = make_engine(tmp_path, chain)
    assert len(revived.portfolio.open_positions) == 1
    assert revived.portfolio.open_positions[0].id == original.id
    assert revived.portfolio.open_positions[0].legs[0].entry_price == pytest.approx(
        original.legs[0].entry_price
    )


def test_paper_cash_is_rebuilt_on_restart(tmp_path):
    """A restart must not hand the engine back its full starting capital while
    positions are still open - it would over-allocate on the next tick."""
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()

    position = engine.portfolio.open_positions[0]
    cash_after_open = engine.broker.cash
    assert cash_after_open < engine.broker.starting_cash

    revived = make_engine(tmp_path, chain)
    assert revived.broker.cash == pytest.approx(cash_after_open)
    assert revived.broker.available_funds() == pytest.approx(
        engine.broker.available_funds()
    )
    assert revived.broker.cash == pytest.approx(
        revived.broker.starting_cash - position.net_debit - position.entry_costs
    )


def test_restored_cash_accounts_for_realized_pnl(tmp_path):
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()

    # Volatility doubles: the position hits its target and closes. No
    # replacement opens, because 35% IV is above what long_straddle will buy.
    engine.client.chains["TEST"] = make_chain(vol=0.35, dte=7)
    engine.tick()
    assert engine.portfolio.open_positions == []

    realized = engine.portfolio.realized_pnl_total()
    assert realized > 0

    revived = make_engine(tmp_path, engine.client.chains["TEST"])
    assert revived.broker.blocked_margin == pytest.approx(0.0)
    assert revived.broker.cash == pytest.approx(
        revived.broker.starting_cash + realized
    )
    # The profit is reflected in what the engine may deploy next.
    assert revived.broker.available_funds() > revived.broker.starting_cash


def test_iv_history_accumulates(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.scan()

    stats = engine.iv_history.stats("TEST")
    assert stats is not None
    assert stats["count"] >= 1
    assert stats["latest"] == pytest.approx(0.15, abs=0.01)
    # One sample is nowhere near enough to rank against.
    assert not stats["ready"]
    assert engine.iv_history.rank("TEST", 0.15) is None


def test_disabled_strategy_still_manages_its_open_position(tmp_path):
    """Turning a strategy off must not strand positions it already opened."""
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    revived = make_engine(
        tmp_path,
        make_chain(vol=0.35, dte=7),
        strategies=[StrategyConfig(name="long_straddle", enabled=False)],
    )
    assert revived.strategies == []

    summary = revived.tick()
    assert len(summary["closed"]) == 1


def test_universe_tokens_expand(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.client.universe = lambda: {
        "indices": ["NIFTY", "BANKNIFTY"],
        "stocks": ["RELIANCE", "TCS"],
    }

    engine.config.underlyings = ["@indices"]
    assert engine.resolve_underlyings() == ["NIFTY", "BANKNIFTY"]

    engine.config.underlyings = ["@all"]
    assert engine.resolve_underlyings() == ["NIFTY", "BANKNIFTY", "RELIANCE", "TCS"]

    # Literals mix with tokens, and duplicates collapse.
    engine.config.underlyings = ["INFY", "@stocks", "reliance"]
    assert engine.resolve_underlyings() == ["INFY", "RELIANCE", "TCS"]


def test_rotation_covers_the_universe_across_ticks(tmp_path):
    """No symbol may be starved: rotating must eventually reach all of them."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.config.data.symbols_per_tick = 3
    universe = [f"SYM{i}" for i in range(10)]

    seen: set[str] = set()
    for _ in range(4):
        seen.update(engine._rotate(universe))
    assert seen == set(universe)


def test_rotation_is_a_noop_below_budget(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.config.data.symbols_per_tick = 40
    assert engine._rotate(["NIFTY", "BANKNIFTY"]) == ["NIFTY", "BANKNIFTY"]


def test_open_positions_are_managed_outside_the_rotation(tmp_path):
    """A position must not go unmanaged just because its symbol is not in this
    tick's slice - that would strand it until the rotation came back around."""
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # Rotate the scan away from TEST entirely, and make the position exitable.
    engine.config.underlyings = ["SOMETHING_ELSE"]
    engine.client.chains["TEST"] = make_chain(vol=0.35, dte=7)

    summary = engine.tick()
    assert len(summary["closed"]) == 1
    assert "target" in summary["closed"][0].exit_reason


def test_stale_data_produces_no_trades(tmp_path):
    """NSE's status flag can read Open before the session starts, while the API
    still serves the previous close. Age of the snapshot is the real check."""
    from datetime import datetime, timedelta as td

    chain = make_chain(vol=0.15, dte=7)
    chain.timestamp = datetime.now() - td(hours=60)  # last Friday's close

    engine = make_engine(tmp_path, chain)
    assert engine.is_stale(chain)
    assert engine.scan() == []

    summary = engine.tick()
    assert summary["opened"] == []
    assert engine.portfolio.open_positions == []


def test_ignore_market_hours_permits_stale_data(tmp_path):
    """The out-of-hours dry run has to keep working against the last snapshot."""
    from datetime import datetime, timedelta as td

    chain = make_chain(vol=0.15, dte=7)
    chain.timestamp = datetime.now() - td(hours=60)

    engine = make_engine(tmp_path, chain)
    engine.allow_stale = True
    assert not engine.is_stale(chain)
    assert len(engine.scan()) == 1


def test_nse_open_flag_alone_does_not_mean_tradable(tmp_path):
    """NSE reads Open before the session starts, so the clock has to agree."""
    from datetime import datetime

    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.client._is_open = True  # NSE says Open

    # A session window that cannot contain the current moment.
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(0, 1),
        square_off_time=time_of_day(0, 1),
    )
    assert engine.market_is_open() is False

    # A window that does contain it - now both signals agree.
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=time_of_day(23, 59, 59),
    )
    is_weekday = datetime.now().weekday() < 5
    assert engine.market_is_open() is is_weekday

    # And the clock alone is not enough either.
    engine.client._is_open = False
    assert engine.market_is_open() is False


def test_no_trade_when_market_is_closed(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.client._is_open = False

    engine.run(once=True)
    assert engine.portfolio.open_positions == []


# ---- candidate ranking ---------------------------------------------------


def test_scan_attaches_an_outcome(tmp_path):
    """Every candidate carries a probability view, not just a size."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    result = engine.scan()[0]

    assert result.outcome is not None
    assert 0.0 < result.outcome.win_probability < 1.0
    # A long straddle bought at the ask needs a move to pay; it is the
    # minority outcome.
    assert result.outcome.win_probability < 0.5


def test_outcome_is_measured_on_the_sized_trade(tmp_path):
    """Rupee figures must reflect the lots the engine would actually place."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    result = engine.scan()[0]

    assert result.decision.lots > 1
    one_lot = evaluate_outcome(
        result.proposal,
        spot=result.proposal.legs[0].strike,
        vol=0.15,
        risk_free_rate=engine.config.risk_free_rate,
    )
    assert abs(result.outcome.expected_value) > abs(one_lot.expected_value)


def test_better_edge_is_funded_first(tmp_path):
    """With one slot free, the better-priced candidate wins it.

    Both chains are identical apart from the spread, so the only thing that can
    separate them is execution quality. Under the old risk_amount ordering the
    cheaper trade won regardless, which is what this pins down.
    """
    tight = make_chain(underlying="TIGHT", vol=0.15, dte=7, spread_pct=0.5)
    wide = make_chain(underlying="WIDE", vol=0.15, dte=7, spread_pct=6.0)

    config = make_config(tmp_path)
    config.underlyings = ["WIDE", "TIGHT"]
    config.risk.max_positions = 1
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    engine = Engine(
        config,
        client=FakeClient({"TIGHT": tight, "WIDE": wide}),
        broker=broker,
    )

    summary = engine.tick()

    assert len(summary["opened"]) == 1
    assert summary["opened"][0].underlying == "TIGHT"


def test_one_tick_cannot_exceed_max_positions(tmp_path):
    """Position limits are enforced per entry, not per scan.

    Every candidate in a tick is scored against the same starting portfolio, so
    a scan producing three approvals used to open three positions even with the
    cap set to two - the limit was only ever measured before the first entry.
    """
    chains = {
        name: make_chain(underlying=name, vol=0.15, dte=7)
        for name in ("AAA", "BBB", "CCC")
    }

    config = make_config(tmp_path)
    config.underlyings = list(chains)
    config.risk.max_positions = 2
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    engine = Engine(config, client=FakeClient(chains), broker=broker)

    summary = engine.tick()

    assert len(summary["opened"]) == 2
    assert len(engine.portfolio.open_positions) == 2


def test_entry_probability_is_recorded_on_the_position(tmp_path):
    """The odds accepted at entry must survive the fill.

    Without this the number that justified the trade is discarded the moment it
    opens, leaving nothing to compare the position against later.
    """
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()

    position = engine.portfolio.open_positions[0]
    assert 0.0 < position.meta["entry_pop"] < 1.0
    assert "entry_ev" in position.meta
    assert position.meta["entry_expected_win"] > 0
    assert position.meta["entry_expected_loss"] < 0


def test_entry_probability_survives_a_restart(tmp_path):
    """It has to reach positions.json, not just live in memory."""
    chain = make_chain(vol=0.15, dte=7)
    engine = make_engine(tmp_path, chain)
    engine.tick()
    original = engine.portfolio.open_positions[0].meta["entry_pop"]

    revived = make_engine(tmp_path, chain)
    assert revived.portfolio.open_positions[0].meta["entry_pop"] == pytest.approx(original)


def test_entry_probability_matches_the_sized_trade(tmp_path):
    """Recorded POP describes the position as filled, not a one-lot template."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    result = engine.scan()[0]
    engine.tick()

    position = engine.portfolio.open_positions[0]
    assert position.legs[0].lots == result.decision.lots
    # Probability is scale-free, so sizing must not move it.
    assert position.meta["entry_pop"] == pytest.approx(
        result.outcome.win_probability, abs=0.02
    )


def test_probability_drifts_as_the_market_moves(tmp_path):
    """A long straddle loses probability when volatility collapses."""
    engine = make_engine(tmp_path, make_chain(vol=0.20, dte=10))
    engine.tick()
    position = engine.portfolio.open_positions[0]
    at_entry = position.meta["entry_pop"]

    engine.client.chains["TEST"] = make_chain(vol=0.10, dte=10)
    engine._chains.clear()
    engine._contexts.clear()

    later = engine.outcome_now(position)
    assert later is not None
    assert later.win_probability < at_entry


def test_outcome_now_returns_none_without_a_chain(tmp_path):
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    position = engine.portfolio.open_positions[0]
    position.underlying = "GONE"
    assert engine.outcome_now(position) is None


def test_square_off_window_blocks_entries_on_an_empty_book(tmp_path):
    """The window is a no-trading window, not just a close-everything trigger.

    Guarding the branch on `and self.portfolio.open_positions` let an empty
    book fall straight through to the entry path. Live on 2026-08-10 that
    opened three straddles at 15:16, squared them off at 15:17, reopened at
    15:18, and churned every two minutes until the close.
    """
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=time_of_day(0, 0),
    )

    summary = engine.tick()

    assert summary["note"] == "square-off window"
    assert summary["opened"] == []
    assert engine.portfolio.open_positions == []


def test_square_off_still_closes_a_populated_book(tmp_path):
    """The fix must not stop the window doing its actual job."""
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=time_of_day(0, 0),
    )
    summary = engine.tick()

    assert len(summary["closed"]) == 1
    assert summary["closed"][0].exit_reason == "intraday square-off"
    # And having closed it, the same tick must not reopen anything.
    assert summary["opened"] == []
    assert engine.portfolio.open_positions == []


def test_square_off_can_be_disabled(tmp_path):
    """`null` means hold across sessions, which is what these strategies need.

    Every strategy shipped here is a multi-day structure: a condor earns by
    time passing, and `target_pct: 50` is unreachable by anything closed the
    same afternoon. Daily square-off pays four spread crossings and STT for
    each day the position would otherwise simply have been held.
    """
    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    # A window that would certainly be "now" if square-off were enabled.
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=None,
    )
    summary = engine.tick()

    assert summary["note"] != "square-off window"
    assert summary["closed"] == []
    assert len(engine.portfolio.open_positions) == 1


def test_square_off_is_off_by_default():
    assert MarketHours().square_off_time is None


def test_an_explicit_square_off_time_still_parses(tmp_path):
    """The default is None, so parsing cannot key off the current value."""
    path = tmp_path / "config.yaml"
    path.write_text('market:\n  square_off_time: "15:15"\n', encoding="utf-8")
    assert AppConfig.load(path).market.square_off_time == time_of_day(15, 15)

    path.write_text("market:\n  square_off_time: null\n", encoding="utf-8")
    assert AppConfig.load(path).market.square_off_time is None
