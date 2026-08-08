"""Chain recording and replay.

The thing that matters here is fidelity: a recorded chain must come back
identical enough to drive the same decisions, or the archive is worthless as a
backtest input. Most of these tests are round-trips.
"""

from __future__ import annotations

import gzip
from datetime import date, datetime, timedelta

import pytest
from conftest import make_chain

from option_trading.analytics.greeks import year_fraction
from option_trading.models import OptionType
from option_trading.store.recorder import ChainRecorder, chain_from_dict, chain_to_dict, iter_chains


@pytest.fixture
def recorder(tmp_path):
    return ChainRecorder(tmp_path / "recordings")


# ---- fidelity ------------------------------------------------------------


def test_round_trip_preserves_every_quote():
    chain = make_chain(underlying="NIFTY", vol=0.18, dte=9)
    restored = chain_from_dict(chain_to_dict(chain))

    assert restored.underlying == chain.underlying
    assert restored.underlying_value == chain.underlying_value
    assert restored.expiry == chain.expiry
    assert restored.timestamp == chain.timestamp
    assert restored.lot_size == chain.lot_size
    assert restored.is_index == chain.is_index
    assert len(restored) == len(chain)

    for key, original in chain.quotes.items():
        copy = restored.quotes[key]
        assert copy.bid == original.bid
        assert copy.ask == original.ask
        assert copy.last == original.last
        assert copy.open_interest == original.open_interest
        assert copy.volume == original.volume


def test_restored_chain_solves_to_the_same_iv():
    """The point of the archive: analytics must reproduce off it."""
    chain = make_chain(vol=0.22, dte=14)
    restored = chain_from_dict(chain_to_dict(chain))
    assert restored.atm_iv(0.065) == pytest.approx(chain.atm_iv(0.065), abs=1e-6)


def test_restored_chain_picks_the_same_strikes():
    chain = make_chain(vol=0.20, dte=10)
    restored = chain_from_dict(chain_to_dict(chain))

    assert restored.atm_strike == chain.atm_strike
    assert restored.strike_step == chain.strike_step
    assert restored.strike_by_delta(0.20, OptionType.CALL, 0.065) == chain.strike_by_delta(
        0.20, OptionType.CALL, 0.065
    )


def test_derived_values_are_not_stored():
    """Freezing today's model into the archive would make it untestable later.

    Greeks, solved IV and the forward all recompute on read, so improving the
    pricing code stays checkable against history.
    """
    payload = chain_to_dict(make_chain())
    serialised = str(payload)
    for derived in ("greek", "delta", "gamma", "vega", "forward", "solved"):
        assert derived not in serialised.lower()


# ---- writing -------------------------------------------------------------


def test_records_and_reads_back(recorder):
    chains = [make_chain(underlying="NIFTY"), make_chain(underlying="SBIN")]
    assert recorder.record(chains) == 2

    replayed = list(iter_chains(recorder.dir))
    assert {c.underlying for c in replayed} == {"NIFTY", "SBIN"}


def test_unchanged_snapshot_is_not_written_twice(recorder):
    """NSE's timestamp only advances on a new snapshot, so polling faster
    than it updates must cost nothing."""
    chain = make_chain(underlying="NIFTY")
    assert recorder.record([chain]) == 1
    assert recorder.record([chain]) == 0
    assert recorder.record([chain]) == 0

    assert len(list(iter_chains(recorder.dir))) == 1


def test_a_new_snapshot_of_the_same_chain_is_written(recorder):
    first = make_chain(underlying="NIFTY")
    recorder.record([first])

    later = make_chain(underlying="NIFTY")
    later.timestamp = first.timestamp + timedelta(minutes=3)
    assert recorder.record([later]) == 1

    assert len(list(iter_chains(recorder.dir))) == 2


def test_same_underlying_different_expiry_is_a_separate_series(recorder):
    near = make_chain(underlying="NIFTY", dte=7)
    far = make_chain(underlying="NIFTY", dte=30)
    assert recorder.record([near, far]) == 2


def test_empty_chains_are_skipped(recorder):
    empty = make_chain()
    empty.quotes = {}
    assert recorder.record([empty, None]) == 0


def test_disabled_recorder_writes_nothing(tmp_path):
    off = ChainRecorder(tmp_path / "recordings", enabled=False)
    assert off.record([make_chain()]) == 0
    assert not (tmp_path / "recordings").exists()


def test_appends_across_sessions(tmp_path):
    """A restart mid-session must not truncate the day's history."""
    first = ChainRecorder(tmp_path / "recordings")
    first.record([make_chain(underlying="NIFTY")])

    second = ChainRecorder(tmp_path / "recordings")
    second.record([make_chain(underlying="SBIN")])

    assert len(list(iter_chains(tmp_path / "recordings"))) == 2


def test_file_is_actually_compressed(recorder):
    recorder.record([make_chain()])
    path = recorder.path_for(date.today())
    assert path.suffix == ".gz"
    # Readable as gzip, and smaller than the JSON it holds.
    raw = gzip.open(path, "rt", encoding="utf-8").read()
    assert path.stat().st_size < len(raw)


# ---- robustness ----------------------------------------------------------


def test_a_corrupt_line_does_not_lose_the_rest_of_the_day(recorder):
    """An interrupted write should cost one snapshot, not the file."""
    recorder.record([make_chain(underlying="NIFTY")])
    with gzip.open(recorder.path_for(date.today()), "at", encoding="utf-8") as handle:
        handle.write("{not json\n")
    recorder.record([make_chain(underlying="SBIN")])

    replayed = list(iter_chains(recorder.dir))
    assert {c.underlying for c in replayed} == {"NIFTY", "SBIN"}


def test_reading_a_missing_directory_is_not_an_error(tmp_path):
    assert list(iter_chains(tmp_path / "nothing-here")) == []


def test_recording_failure_does_not_take_down_the_tick(tmp_path, monkeypatch):
    """Losing a recording is a nuisance; losing the trading loop is not."""
    recorder = ChainRecorder(tmp_path / "recordings")

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("option_trading.store.recorder.gzip.open", explode)
    assert recorder.record([make_chain()]) == 0


# ---- engine integration --------------------------------------------------


def test_engine_records_every_tick(tmp_path):
    from test_engine import make_engine

    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    summary = engine.tick()

    assert summary["recorded"] >= 1
    assert list(iter_chains(engine.recorder.dir))


def test_engine_records_even_when_it_does_not_trade(tmp_path):
    """A square-off tick still saw the market, and NSE keeps no history."""
    from datetime import time as time_of_day

    from option_trading.config import MarketHours
    from test_engine import make_engine

    engine = make_engine(tmp_path, make_chain(vol=0.15, dte=7))
    engine.tick()
    engine.config.market = MarketHours(
        open_time=time_of_day(0, 0),
        close_time=time_of_day(23, 59, 59),
        square_off_time=time_of_day(0, 0),
    )

    # The square-off path returns before the scan, so this only passes if the
    # recorder runs on the way out rather than at the end of the happy path.
    # It needs a genuinely new snapshot, since an unchanged one is deduped.
    moved = make_chain(vol=0.15, dte=7)
    moved.timestamp = moved.timestamp + timedelta(minutes=5)
    engine.client.chains["TEST"] = moved

    summary = engine.tick()

    assert summary["note"] == "square-off window"
    assert summary["recorded"] >= 1
