"""The `trades` command reads history from the ledger, not the open book.

A trade that has been closed is gone from positions.json but must still be
visible, which is the whole reason the event log is append-only.
"""

from __future__ import annotations

import json
from datetime import date, datetime

import pytest

from option_trading.cli import main
from option_trading.models import Leg, OptionType, Position, PositionStatus, Side
from option_trading.store.ledger import Ledger


def make_position(pid: str, underlying: str, strategy: str = "long_straddle") -> Position:
    expiry = date(2026, 8, 25)
    legs = [
        Leg(underlying, expiry, 100.0, OptionType.CALL, Side.BUY, 1, 50, entry_price=5.0),
        Leg(underlying, expiry, 100.0, OptionType.PUT, Side.BUY, 1, 50, entry_price=4.0),
    ]
    return Position(
        id=pid,
        strategy=strategy,
        underlying=underlying,
        expiry=expiry,
        legs=legs,
        opened_at=datetime(2026, 8, 3, 9, 30),
        entry_underlying=100.0,
        net_debit=450.0,
    )


@pytest.fixture
def ledger_dir(tmp_path):
    """A state dir holding one open trade and one closed winner."""
    ledger = Ledger(tmp_path / "state")

    still_open = make_position("aaaa1111", "NIFTY")
    ledger.record_open(still_open)

    closed = make_position("bbbb2222", "RELIANCE", strategy="iron_condor")
    ledger.record_open(closed)
    closed.status = PositionStatus.CLOSED
    closed.closed_at = datetime(2026, 8, 3, 14, 0)
    closed.exit_reason = "target"
    closed.realized_pnl = 1234.0
    ledger.record_close(closed)

    ledger.save_positions([still_open])
    return tmp_path


@pytest.fixture
def config_file(ledger_dir):
    path = ledger_dir / "config.yaml"
    path.write_text(
        f"data:\n  state_dir: {(ledger_dir / 'state').as_posix()}\n",
        encoding="utf-8",
    )
    return path


def run_cli(config_file, *args) -> str:
    from option_trading import cli

    with cli.console.capture() as captured:
        code = main(["-c", str(config_file), "trades", *args])
    assert code == 0
    return captured.get()


def test_shows_both_open_and_closed_trades(config_file):
    out = run_cli(config_file)
    assert "NIFTY" in out
    # Closed trades leave positions.json but stay in the ledger.
    assert "RELIANCE" in out
    assert "1 open | 1 closed" in out


def test_open_and_close_of_one_trade_is_a_single_row(config_file):
    """The closed trade was written twice - once opening, once closing.

    Asserted against --json because the table truncates cells to the terminal
    width, which would make the count depend on how wide the console happens
    to be.
    """
    rows = json.loads(run_cli(config_file, "--json"))
    assert [r["id"] for r in rows].count("bbbb2222") == 1
    closed = next(r for r in rows if r["id"] == "bbbb2222")
    # The CLOSE record wins, so the final state is what shows.
    assert closed["status"] == "CLOSED"
    assert closed["exit_reason"] == "target"


def test_realized_pnl_counts_only_closed_trades(config_file):
    out = run_cli(config_file)
    assert "+1,234" in out
    assert "win rate 100%" in out


def test_status_filter(config_file):
    assert "RELIANCE" not in run_cli(config_file, "--status", "open")
    assert "NIFTY" not in run_cli(config_file, "--status", "closed")


def test_underlying_filter_is_case_insensitive(config_file):
    out = run_cli(config_file, "-u", "reliance")
    assert "RELIANCE" in out
    assert "NIFTY" not in out


def test_legs_expand(config_file):
    out = run_cli(config_file, "-u", "NIFTY", "--legs")
    assert "100 CE" in out
    assert "100 PE" in out


def test_events_view_shows_every_event(config_file):
    out = run_cli(config_file, "--events")
    assert out.count("OPEN") == 2
    assert out.count("CLOSE") == 1


def test_empty_ledger_says_so_rather_than_printing_nothing(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'empty').as_posix()}\n", encoding="utf-8"
    )
    assert "No trades recorded yet" in run_cli(config)


# ---- lookup by id --------------------------------------------------------


def test_full_id_shows_one_trade(config_file):
    out = run_cli(config_file, "bbbb2222")
    assert "RELIANCE" in out
    assert "iron_condor" in out
    # The other trade must not leak into a single-trade view.
    assert "NIFTY" not in out


def test_unique_prefix_is_enough(config_file):
    """Ids are 12 hex chars copied off a terminal by eye."""
    assert "RELIANCE" in run_cli(config_file, "bbbb")
    assert "RELIANCE" in run_cli(config_file, "b")


def test_closed_trade_shows_its_settlement(config_file):
    out = run_cli(config_file, "bbbb2222")
    assert "target" in out
    assert "+1,234" in out
    assert "closed" in out


def test_legs_are_listed(config_file):
    out = run_cli(config_file, "aaaa1111")
    assert "100" in out
    assert "CE" in out and "PE" in out


def test_ledger_history_is_shown(config_file):
    """Both records for the closed trade, in the order they happened."""
    out = run_cli(config_file, "bbbb2222")
    assert out.index("OPEN") < out.index("CLOSE")


def test_unknown_id_fails_loudly(config_file):
    from option_trading import cli

    with cli.console.capture() as captured:
        code = main(["-c", str(config_file), "trades", "nosuchtrade"])
    assert code == 1
    assert "No trade with id" in captured.get()


def test_ambiguous_prefix_lists_the_matches_rather_than_guessing(config_file):
    """Silently picking one of two trades is the worst available answer."""
    from option_trading import cli

    ledger = Ledger(config_file.parent / "state")
    ledger.record_open(make_position("bbbb3333", "INFY"))

    with cli.console.capture() as captured:
        code = main(["-c", str(config_file), "trades", "bbbb"])
    out = captured.get()

    assert code == 1
    assert "matches 2 trades" in out
    assert "bbbb2222" in out and "bbbb3333" in out


def test_id_lookup_as_json(config_file):
    row = json.loads(run_cli(config_file, "bbbb2222", "--json"))
    assert row["id"] == "bbbb2222"
    assert row["realized_pnl"] == 1234.0


# ---- totals on `positions` ----------------------------------------------


def positions_output(config_file) -> str:
    from option_trading import cli

    with cli.console.capture() as captured:
        assert main(["-c", str(config_file), "positions"]) == 0
    return captured.get()


def test_totals_are_shown(tmp_path):
    """An open book must total up, not just list."""
    ledger = Ledger(tmp_path / "state")
    ledger.save_positions([make_position("aaaa1111", "NIFTY")])
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'state').as_posix()}\n", encoding="utf-8"
    )

    out = positions_output(config)
    assert "Total P&L" in out
    assert "1 open" in out
    assert "% of capital" in out


def test_realized_and_unrealized_are_not_naively_added(tmp_path):
    """Realized P&L is net of costs; a mark is gross. Mixing them flatters the book.

    Here nothing can be marked (no chain), so the open side contributes only
    its already-paid entry costs - and the total must be the realized figure
    reduced by them, never the realized figure alone.
    """
    ledger = Ledger(tmp_path / "state")

    position = make_position("aaaa1111", "NIFTY")
    position.entry_costs = 500.0
    ledger.save_positions([position])

    closed = make_position("bbbb2222", "RELIANCE")
    closed.status = PositionStatus.CLOSED
    closed.closed_at = datetime(2026, 8, 3, 14, 0)
    closed.realized_pnl = 1000.0
    ledger.record_close(closed)

    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'state').as_posix()}\n", encoding="utf-8"
    )

    out = positions_output(config)
    assert "realized +1,000" in out
    # 1000 realized less the 500 already spent opening the live position.
    assert "Total P&L +500" in out


def test_empty_book_still_totals(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  state_dir: {(tmp_path / 'none').as_posix()}\n", encoding="utf-8"
    )
    out = positions_output(config)
    assert "No open positions" in out
    assert "Total P&L +0" in out
