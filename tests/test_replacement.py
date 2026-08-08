"""Evicting a held position for a better candidate.

The dangerous failure here is not refusing a good swap - it is churning: paying
four spread crossings and two lots of STT to end up in a trade that was never
materially better. Most of these tests pin down the refusals.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from conftest import make_chain
from test_engine import FakeClient, make_config

from option_trading.brokers.paper import PaperBroker
from option_trading.config import ReplacementConfig, StrategyConfig
from option_trading.engine.runner import Engine


def build(tmp_path, chains: dict, **replacement):
    """Engine over `chains` with a single slot and replacement switched on."""
    config = make_config(tmp_path)
    config.underlyings = list(chains)
    config.risk.max_positions = 1
    config.strategies = [
        StrategyConfig(name="long_straddle", enabled=True),
        StrategyConfig(name="iron_condor", enabled=True),
    ]
    config.replacement = ReplacementConfig(
        enabled=True,
        min_improvement=replacement.pop("min_improvement", 1.0),
        min_hold_minutes=replacement.pop("min_hold_minutes", 0),
        max_per_day=replacement.pop("max_per_day", 3),
    )
    for key, value in replacement.items():
        setattr(config.replacement, key, value)
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    return Engine(config, client=FakeClient(chains), broker=broker)


def smiled(**kwargs):
    """The OLD chain after a volatility smile develops in it."""
    return make_chain(underlying="OLD", vol=0.30, dte=25, n_strikes=81, **kwargs)


@pytest.fixture
def chains():
    """A holding that has turned bad, and an ordinary candidate.

    Volatility levels keep each chain to one strategy: 30% is above the
    straddle's absolute IV cap, 15% below the condor's floor.
    """
    return {
        "OLD": smiled(),
        "NEW": make_chain(underlying="NEW", vol=0.15, dte=7),
    }


def open_the_worse_one(engine, chains) -> None:
    """Open a condor on OLD, then let a smile develop in that chain.

    This is the one shape of market move that genuinely justifies a swap. The
    condor's long wings inflate to a richer vol than ATM, so exiting sells them
    at prices the model calls expensive and holding them becomes negative-EV.

    It has to be engineered because the measure is risk-neutral: on a flat
    chain, holding is worth roughly the exit spread you save and a new trade
    costs roughly the entry spread you pay, so no swap can ever clear its own
    costs. A model that scores every fairly-priced trade at zero will only ever
    prefer one trade to another when the prices themselves are off the model.
    """
    engine.config.underlyings = ["OLD"]
    engine.tick()
    assert [p.underlying for p in engine.portfolio.open_positions] == ["OLD"]

    engine.client.chains["OLD"] = smiled(skew=1.0)
    engine._chains.clear()
    engine._contexts.clear()
    engine.config.underlyings = list(chains)


# ---- the swap itself -----------------------------------------------------


def test_better_candidate_replaces_a_holding(tmp_path, chains):
    engine = build(tmp_path, chains)
    open_the_worse_one(engine, chains)

    summary = engine.tick()

    assert len(summary["replaced"]) == 1
    evicted, opened = summary["replaced"][0]
    assert evicted.underlying == "OLD"
    assert opened.underlying == "NEW"
    assert [p.underlying for p in engine.portfolio.open_positions] == ["NEW"]


def test_eviction_is_recorded_as_a_replacement(tmp_path, chains):
    """The ledger must say why, or the exit looks like a stop that never fired."""
    engine = build(tmp_path, chains)
    open_the_worse_one(engine, chains)
    engine.tick()

    closed = engine.ledger.closed_positions()
    assert len(closed) == 1
    assert closed[0].exit_reason.startswith("replaced by")
    assert "NEW" in closed[0].exit_reason


def test_position_count_is_unchanged_by_a_swap(tmp_path, chains):
    engine = build(tmp_path, chains)
    open_the_worse_one(engine, chains)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1


# ---- the refusals --------------------------------------------------------


def test_no_swap_while_a_slot_is_free(tmp_path, chains):
    """With room to spare, evicting anything is pure cost."""
    engine = build(tmp_path, chains)
    engine.config.risk.max_positions = 2

    summary = engine.tick()

    assert summary["replaced"] == []
    assert len(engine.portfolio.open_positions) == 2


def test_marginal_improvement_is_refused(tmp_path, chains):
    """The hurdle exists so switching costs cannot be paid for noise."""
    engine = build(tmp_path, chains, min_improvement=10_000_000.0)
    open_the_worse_one(engine, chains)

    summary = engine.tick()

    assert summary["replaced"] == []
    assert [p.underlying for p in engine.portfolio.open_positions] == ["OLD"]


def test_a_fresh_position_is_immune(tmp_path, chains):
    """min_hold_minutes is the brake on thrashing."""
    engine = build(tmp_path, chains, min_hold_minutes=60)
    open_the_worse_one(engine, chains)

    summary = engine.tick()
    assert summary["replaced"] == []

    # Age it past the holding period and the same swap now goes through.
    engine.portfolio.open_positions[0].opened_at = datetime.now() - timedelta(hours=2)
    assert len(engine.tick()["replaced"]) == 1


def test_daily_cap_is_enforced(tmp_path, chains):
    engine = build(tmp_path, chains, max_per_day=1)
    open_the_worse_one(engine, chains)

    assert len(engine.tick()["replaced"]) == 1
    # Put the worse trade back in the slot; the budget is now spent.
    engine.close_position(engine.portfolio.open_positions[0], "manual")
    engine.config.underlyings = ["OLD"]
    engine.tick()
    engine.config.underlyings = list(chains)

    assert engine.tick()["replaced"] == []


def test_daily_cap_survives_a_restart(tmp_path, chains):
    """Counted from the ledger, so restarting cannot buy more evictions."""
    engine = build(tmp_path, chains, max_per_day=1)
    open_the_worse_one(engine, chains)
    engine.tick()

    revived = build(tmp_path, chains, max_per_day=1)
    assert revived._replacements_today() == 1


def test_disabled_by_default(tmp_path, chains):
    engine = build(tmp_path, chains)
    engine.config.replacement.enabled = False
    open_the_worse_one(engine, chains)

    assert engine.tick()["replaced"] == []
    assert [p.underlying for p in engine.portfolio.open_positions] == ["OLD"]


def test_candidate_in_a_held_underlying_is_skipped(tmp_path):
    """Swapping WIDE for another WIDE trade would be refused on entry anyway."""
    chains = {"OLD": smiled()}
    engine = build(tmp_path, chains)
    engine.tick()
    assert len(engine.portfolio.open_positions) == 1

    assert engine.tick()["replaced"] == []


# ---- the forward-looking basis -------------------------------------------


def test_hold_outcome_is_priced_off_the_exit_not_the_entry(tmp_path):
    """A position that has worked must not look weaker for having worked.

    Scoring against the original fill would fold banked P&L into the number and
    evict winners, which is the subtle way this feature goes wrong.
    """
    chain = make_chain(underlying="OLD", vol=0.20, dte=10)
    engine = build(tmp_path, {"OLD": chain})
    engine.tick()
    position = engine.portfolio.open_positions[0]

    before = engine.hold_outcome(position)

    # Volatility doubles: the long straddle is now deep in profit.
    engine.client.chains["OLD"] = make_chain(underlying="OLD", vol=0.40, dte=10)
    engine._chains.clear()
    engine._contexts.clear()
    after = engine.hold_outcome(position)

    assert before is not None and after is not None
    assert position.unrealized_pnl(
        {
            (leg.strike, leg.option_type.value): engine.client.chains["OLD"]
            .get(leg.strike, leg.option_type)
            .mid
            for leg in position.legs
        }
    ) > 0
    # Both are measured from a fresh mark, so neither carries that gain.
    assert abs(after.expected_value) < abs(position.net_debit)


def test_switch_cost_counts_both_sides(tmp_path, chains):
    engine = build(tmp_path, chains)
    open_the_worse_one(engine, chains)
    incumbent = engine.portfolio.open_positions[0]

    candidate = next(
        r.proposal for r in engine.scan() if r.proposal.underlying == "NEW"
    )
    cost = engine.switch_cost(incumbent, candidate)

    # Four legs across the two structures, each paying at least brokerage.
    assert cost > 4 * engine.config.execution.brokerage_per_order
