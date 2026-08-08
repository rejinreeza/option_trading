"""Position sizing and the portfolio-level risk gates."""

from __future__ import annotations

from datetime import datetime

import pytest

from option_trading.brokers.paper import PaperBroker
from option_trading.config import ExecutionConfig, FilterConfig, RiskConfig
from option_trading.engine.portfolio import Portfolio
from option_trading.engine.risk import RiskManager, scale_proposal
from option_trading.models import Position, PositionStatus
from option_trading.store.ledger import Ledger
from option_trading.strategies import LongStraddle, ShortStraddle, StrategyContext


def context(chain):
    return StrategyContext(
        chain=chain,
        atm_iv=chain.atm_iv(0.065),
        risk_free_rate=0.065,
        execution=ExecutionConfig(slippage_pct=0.0),
    )


def straddle(chain):
    return LongStraddle(filters=FilterConfig()).evaluate(context(chain))


def portfolio(tmp_path, capital=2_000_000.0):
    return Portfolio(Ledger(tmp_path), capital)


def risk_config(**overrides):
    defaults = dict(
        capital=2_000_000.0,
        max_positions=5,
        max_positions_per_underlying=1,
        max_risk_per_trade_pct=2.0,
        max_daily_loss_pct=4.0,
        max_deployed_pct=50.0,
        max_lots_per_leg=10,
        allow_naked_short=False,
    )
    defaults.update(overrides)
    return RiskConfig(**defaults)


# ---- sizing --------------------------------------------------------------


def test_sizing_respects_the_per_trade_budget(tmp_path, chain):
    proposal = straddle(chain)
    manager = RiskManager(risk_config())
    decision = manager.evaluate(proposal, portfolio(tmp_path), 10_000_000)

    assert decision.approved
    budget = 2_000_000 * 0.02
    assert decision.risk_amount <= budget

    # One more lot would breach the budget.
    per_lot = decision.risk_amount / decision.lots
    assert (decision.lots + 1) * per_lot > budget


def test_sizing_measures_risk_to_the_stop(tmp_path, chain):
    """Risk is the distance to the enforced stop, not the full debit.

    Sizing a straddle as if it would be held to zero makes almost every trade
    look unaffordable on a retail account.
    """
    proposal = straddle(chain)
    assert proposal.stop_pct == 35.0

    decision = RiskManager(risk_config()).evaluate(
        proposal, portfolio(tmp_path), 10_000_000
    )
    debit_per_lot = proposal.net_debit / proposal.legs[0].lots
    expected_per_lot = debit_per_lot * 0.35

    assert decision.risk_amount / decision.lots == pytest.approx(expected_per_lot, rel=1e-6)
    # And that is strictly less than assuming a total loss.
    assert decision.risk_amount < proposal.max_loss * decision.lots


def test_a_tighter_stop_allows_more_lots(tmp_path, chain):
    proposal = straddle(chain)
    manager = RiskManager(risk_config(max_lots_per_leg=1000))

    proposal.stop_pct = 20.0
    tight = manager.evaluate(proposal, portfolio(tmp_path), 10_000_000)
    proposal.stop_pct = 80.0
    loose = manager.evaluate(proposal, portfolio(tmp_path), 10_000_000)

    assert tight.lots > loose.lots


def test_risk_never_exceeds_the_structures_worst_case(tmp_path, chain):
    """A stop wider than the position can lose must not inflate measured risk."""
    proposal = straddle(chain)
    proposal.stop_pct = 500.0

    decision = RiskManager(risk_config()).evaluate(
        proposal, portfolio(tmp_path), 10_000_000
    )
    per_lot_worst_case = proposal.max_loss / proposal.legs[0].lots
    assert decision.risk_amount / decision.lots == pytest.approx(per_lot_worst_case, rel=1e-6)


def test_more_capital_buys_more_lots(tmp_path, chain):
    proposal = straddle(chain)
    small = RiskManager(risk_config(capital=2_000_000)).evaluate(
        proposal, portfolio(tmp_path, 2_000_000), 10_000_000
    )
    large = RiskManager(risk_config(capital=8_000_000)).evaluate(
        proposal, portfolio(tmp_path, 8_000_000), 10_000_000
    )
    assert large.lots > small.lots


def test_rejects_when_one_lot_is_too_expensive(tmp_path, chain):
    proposal = straddle(chain)
    manager = RiskManager(risk_config(capital=50_000))
    decision = manager.evaluate(proposal, portfolio(tmp_path, 50_000), 50_000)

    assert not decision.approved
    assert "budget" in decision.reason


def test_lots_are_capped(tmp_path, chain):
    proposal = straddle(chain)
    manager = RiskManager(risk_config(capital=500_000_000, max_lots_per_leg=3))
    decision = manager.evaluate(proposal, portfolio(tmp_path, 500_000_000), 10**9)
    assert decision.lots == 3


def test_sizing_shrinks_to_available_funds(tmp_path, chain):
    """A smaller version of a good trade beats rejecting it outright."""
    proposal = straddle(chain)
    manager = RiskManager(risk_config())

    generous = manager.evaluate(proposal, portfolio(tmp_path), 10_000_000)
    per_lot_debit = proposal.net_debit / proposal.legs[0].lots
    tight = manager.evaluate(proposal, portfolio(tmp_path), per_lot_debit * 1.5)

    assert tight.approved
    assert 1 <= tight.lots < generous.lots


def test_scale_proposal_scales_legs_and_risk(chain):
    proposal = straddle(chain)
    scaled = scale_proposal(proposal, 4)

    assert all(leg.lots == 4 for leg in scaled.legs)
    assert scaled.net_debit == pytest.approx(proposal.net_debit * 4)
    assert scaled.max_loss == pytest.approx(proposal.max_loss * 4)
    # The original is untouched.
    assert all(leg.lots == 1 for leg in proposal.legs)


# ---- portfolio gates -----------------------------------------------------


def open_one(book, chain, broker):
    proposal = straddle(chain)
    result = broker.execute_legs(proposal.legs, chain, opening=True)
    assert result.ok
    return book.open_position(proposal, result, chain.underlying_value)


def test_max_positions_is_enforced(tmp_path, chain_factory):
    book = portfolio(tmp_path)
    broker = PaperBroker(10_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    manager = RiskManager(risk_config(max_positions=2, max_positions_per_underlying=5))

    chain = chain_factory(vol=0.15, dte=7)
    open_one(book, chain, broker)
    open_one(book, chain, broker)

    decision = manager.evaluate(straddle(chain), book, 10_000_000)
    assert not decision.approved
    assert "open positions" in decision.reason


def test_per_underlying_limit_is_enforced(tmp_path, chain_factory):
    book = portfolio(tmp_path)
    broker = PaperBroker(10_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    manager = RiskManager(risk_config(max_positions_per_underlying=1))

    chain = chain_factory(underlying="NIFTY", vol=0.15, dte=7)
    open_one(book, chain, broker)

    decision = manager.evaluate(straddle(chain), book, 10_000_000)
    assert not decision.approved
    assert "NIFTY" in decision.reason

    # A different underlying is still allowed.
    other = chain_factory(underlying="BANKNIFTY", vol=0.15, dte=7)
    assert manager.evaluate(straddle(other), book, 10_000_000).approved


def test_naked_shorts_are_blocked_by_default(tmp_path, chain_factory):
    chain = chain_factory(vol=0.45, dte=7)
    proposal = ShortStraddle(filters=FilterConfig()).evaluate(context(chain))
    assert proposal is not None

    blocked = RiskManager(risk_config(allow_naked_short=False)).evaluate(
        proposal, portfolio(tmp_path), 10_000_000
    )
    assert not blocked.approved
    assert "naked" in blocked.reason

    allowed = RiskManager(
        risk_config(allow_naked_short=True, max_risk_per_trade_pct=100.0)
    ).evaluate(proposal, portfolio(tmp_path), 10_000_000)
    assert allowed.approved


def test_daily_loss_limit_halts_new_entries(tmp_path, chain):
    ledger = Ledger(tmp_path)
    book = Portfolio(ledger, 2_000_000)
    manager = RiskManager(risk_config(max_daily_loss_pct=4.0))

    assert manager.check_halt(book) is None

    # Book a loss past the 4% limit (Rs 80,000).
    loser = Position(
        strategy="long_straddle",
        underlying="NIFTY",
        expiry=chain.expiry,
        legs=[],
        opened_at=datetime.now(),
        entry_underlying=20_000,
        net_debit=0.0,
        status=PositionStatus.CLOSED,
        closed_at=datetime.now(),
        realized_pnl=-90_000.0,
    )
    ledger.record_close(loser)

    halt = manager.check_halt(Portfolio(ledger, 2_000_000))
    assert halt and "daily loss" in halt

    decision = manager.evaluate(straddle(chain), Portfolio(ledger, 2_000_000), 10_000_000)
    assert not decision.approved


def test_unrealized_loss_counts_toward_the_daily_limit(tmp_path):
    book = portfolio(tmp_path)
    manager = RiskManager(risk_config(max_daily_loss_pct=4.0))

    assert manager.check_halt(book, unrealized=-50_000) is None
    assert manager.check_halt(book, unrealized=-90_000) is not None


def test_deployed_cap_limits_total_exposure(tmp_path, chain_factory):
    book = portfolio(tmp_path)
    broker = PaperBroker(10_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    manager = RiskManager(
        risk_config(max_deployed_pct=1.0, max_positions_per_underlying=5)
    )

    chain = chain_factory(vol=0.15, dte=7)
    open_one(book, chain, broker)

    # 1% of 2M is Rs 20,000 of headroom, most of it already used.
    decision = manager.evaluate(straddle(chain), book, 10_000_000)
    assert decision.lots <= 1


def test_closing_a_position_records_pnl(tmp_path, chain_factory):
    book = portfolio(tmp_path)
    broker = PaperBroker(10_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    chain = chain_factory(vol=0.15, dte=7)

    position = open_one(book, chain, broker)
    assert len(book.open_positions) == 1

    result = broker.execute_legs(position.legs, chain, opening=False)
    closed = book.close_position(position, result, "test exit")

    assert book.open_positions == []
    assert closed.status is PositionStatus.CLOSED
    assert closed.exit_reason == "test exit"
    # Round-tripping a flat market loses the spread and the charges.
    assert closed.realized_pnl < 0
    assert book.realized_pnl_today() == pytest.approx(closed.realized_pnl)
