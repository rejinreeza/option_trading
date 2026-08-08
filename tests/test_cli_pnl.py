"""The realized P&L statement.

The trap this guards is the same one `positions` has: `realized_pnl` is stored
net of charges, so a "gross" column has to add them back rather than read a
field that does not exist.
"""

from __future__ import annotations

from datetime import date, datetime

import pytest
from test_cli_trades import make_position

from option_trading.cli import main
from option_trading.models import PositionStatus
from option_trading.store.ledger import Ledger


def settle(ledger, pid, underlying, when, pnl, strategy="long_straddle", costs=50.0):
    position = make_position(pid, underlying, strategy=strategy)
    ledger.record_open(position)
    position.status = PositionStatus.CLOSED
    position.closed_at = when
    position.entry_costs = costs
    position.exit_costs = costs
    position.realized_pnl = pnl
    position.exit_reason = "target" if pnl > 0 else "stop"
    ledger.record_close(position)
    return position


@pytest.fixture
def book(tmp_path):
    """Two months, two strategies, one winner and one loser in each."""
    ledger = Ledger(tmp_path / "state")
    settle(ledger, "a1", "NIFTY", datetime(2026, 3, 4, 11, 0), 1000.0)
    settle(ledger, "a2", "RELIANCE", datetime(2026, 3, 20, 11, 0), -400.0)
    settle(ledger, "b1", "NIFTY", datetime(2026, 4, 2, 11, 0), 600.0, "iron_condor")
    settle(ledger, "b2", "SBIN", datetime(2026, 4, 18, 11, 0), -200.0, "iron_condor")
    settle(ledger, "c1", "NIFTY", datetime(2025, 12, 9, 11, 0), 300.0)

    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'state').as_posix()}\n", encoding="utf-8"
    )
    return config


def run(config, *args) -> str:
    from option_trading import cli

    with cli.console.capture() as captured:
        assert main(["-c", str(config), "pnl", *args]) == 0
    return captured.get()


def test_monthly_is_the_default(book):
    out = run(book)
    assert "2026-03" in out
    assert "2026-04" in out


def test_months_total_to_the_all_row(book):
    """1000 - 400 + 600 - 200 + 300 across five settled trades."""
    out = run(book)
    assert "+1,300" in out
    assert " 5 " in out


def test_gross_adds_charges_back(book):
    """Net is stored after charges; gross has to reconstruct them.

    March: +1000 and -400 net, on four charge events of 50 = 200.
    """
    out = run(book)
    march = next(line for line in out.splitlines() if "2026-03" in line)
    assert "800" in march  # net
    assert "1,000" in march  # gross = 800 + 200
    assert "200" in march  # costs


def test_grouping_by_year(book):
    out = run(book, "--by", "year")
    assert "2025" in out and "2026" in out


def test_grouping_by_strategy(book):
    out = run(book, "--by", "strategy")
    assert "long_straddle" in out
    assert "iron_condor" in out


def test_grouping_by_underlying(book):
    out = run(book, "--by", "underlying")
    assert "NIFTY" in out and "SBIN" in out


def test_year_filter(book):
    out = run(book, "--year", "2025")
    assert "2025-12" in out
    assert "2026" not in out


def test_underlying_filter(book):
    out = run(book, "-u", "SBIN")
    assert "SBIN" in run(book, "--by", "underlying", "-u", "SBIN")
    assert "1 " in out


def test_win_rate_counts_only_winners(book):
    out = run(book, "--by", "year")
    line_2026 = next(line for line in out.splitlines() if line.strip().startswith("2026"))
    # Two of four 2026 trades were profitable.
    assert "50%" in line_2026


def test_open_positions_are_excluded_but_flagged(tmp_path, book):
    """A mark is not money; folding it in would let a closed month change."""
    ledger = Ledger(tmp_path / "state")
    ledger.save_positions([make_position("open1", "TCS")])

    out = run(book)
    assert "TCS" not in out
    assert "still open and not counted" in out


def test_empty_ledger_explains_itself(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'none').as_posix()}\n", encoding="utf-8"
    )
    out = run(config)
    assert "No closed trades" in out
    assert "realized-only" in out
