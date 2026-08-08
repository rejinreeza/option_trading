"""Parallel chain fetching.

Speed is the point, but correctness is the risk. The tests that matter here are
the ones proving a parallel tick decides exactly what a serial one would: if
concurrency could reorder or drop a candidate, it would be trading a real bug
for a saved second.
"""

from __future__ import annotations

import threading
from datetime import date

import pytest
from conftest import make_chain
from test_engine import FakeClient, make_config

from option_trading.brokers.paper import PaperBroker
from option_trading.config import StrategyConfig
from option_trading.data.nse import NSEError
from option_trading.engine.runner import Engine


class CountingClient(FakeClient):
    """Records how many fetches happened, and from how many threads."""

    def __init__(self, chains, delay: float = 0.0):
        super().__init__(chains)
        self.fetches = 0
        self.threads: set[int] = set()
        self.delay = delay
        self._lock = threading.Lock()

    def chain(self, symbol, expiry):
        with self._lock:
            self.fetches += 1
            self.threads.add(threading.get_ident())
        if self.delay:
            threading.Event().wait(self.delay)
        return super().chain(symbol, expiry)


def build(tmp_path, chains, workers=6, client=None):
    config = make_config(tmp_path)
    config.underlyings = list(chains)
    config.data.max_workers = workers
    config.risk.max_positions = 20
    config.risk.max_net_vega_pct = 1000.0
    config.risk.max_net_delta_pct = 1000.0
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    return Engine(config, client=client or FakeClient(chains), broker=broker)


@pytest.fixture
def chains():
    return {
        name: make_chain(underlying=name, vol=0.15, dte=7)
        for name in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
    }


# ---- correctness ---------------------------------------------------------


def test_parallel_and_serial_scan_agree(tmp_path, chains):
    """The decisive test: concurrency must not change what the engine sees."""
    serial = build(tmp_path / "serial", chains, workers=1).scan()
    parallel = build(tmp_path / "parallel", chains, workers=6).scan()

    def summarise(results):
        return sorted(
            (r.proposal.underlying, r.proposal.strategy, round(r.proposal.net_debit, 2))
            for r in results
        )

    assert summarise(serial) == summarise(parallel)
    assert len(serial) == len(chains)


def test_parallel_and_serial_ticks_open_the_same_book(tmp_path, chains):
    serial = build(tmp_path / "serial", chains, workers=1)
    parallel = build(tmp_path / "parallel", chains, workers=6)

    serial.tick()
    parallel.tick()

    assert sorted(p.underlying for p in serial.portfolio.open_positions) == sorted(
        p.underlying for p in parallel.portfolio.open_positions
    )


def test_prefetch_actually_uses_several_threads(tmp_path, chains):
    client = CountingClient(chains, delay=0.01)
    engine = build(tmp_path, chains, workers=6, client=client)

    engine.prefetch_for_scan(list(chains))
    assert len(client.threads) > 1


def test_one_worker_stays_on_the_calling_thread(tmp_path, chains):
    """workers=1 is the documented escape hatch; it must not spawn a pool."""
    client = CountingClient(chains)
    engine = build(tmp_path, chains, workers=1, client=client)

    engine.prefetch_for_scan(list(chains))
    assert client.threads == {threading.get_ident()}


# ---- the memo ------------------------------------------------------------


def test_each_chain_is_fetched_once_per_tick(tmp_path, chains):
    client = CountingClient(chains)
    engine = build(tmp_path, chains, workers=6, client=client)

    engine.scan()
    # One chain per symbol: a single strategy, all sharing an expiry window.
    assert client.fetches == len(chains)


def test_prefetch_skips_what_is_already_memoised(tmp_path, chains):
    client = CountingClient(chains)
    engine = build(tmp_path, chains, workers=6, client=client)

    first = engine.prefetch([(name, chains[name].expiry) for name in chains])
    assert first == len(chains)

    again = engine.prefetch([(name, chains[name].expiry) for name in chains])
    assert again == 0
    assert client.fetches == len(chains)


def test_prefetch_of_nothing_is_free(tmp_path, chains):
    engine = build(tmp_path, chains)
    assert engine.prefetch([]) == 0
    assert engine.prefetch_for_scan([]) == 0


# ---- failures ------------------------------------------------------------


def test_one_bad_symbol_does_not_sink_the_batch(tmp_path, chains):
    """A symbol NSE cannot serve is skipped, not fatal."""
    engine = build(tmp_path, chains, workers=6)
    pairs = [(name, chains[name].expiry) for name in chains]
    pairs.append(("MISSING", date.today()))

    fetched = engine.prefetch(pairs)
    assert fetched == len(chains)
    assert len(engine.scan()) == len(chains)


def test_expiry_lookup_failure_is_survivable(tmp_path, chains):
    class NoExpiries(FakeClient):
        def expiries(self, symbol):
            if symbol == "CCC":
                raise NSEError("no expiries")
            return super().expiries(symbol)

    engine = build(tmp_path, chains, workers=6, client=NoExpiries(chains))
    results = engine.scan()
    assert {r.proposal.underlying for r in results} == set(chains) - {"CCC"}


def test_open_positions_are_prefetched_for_exits(tmp_path, chains):
    """Marking the book is the one set of fetches a tick can never skip."""
    engine = build(tmp_path, chains, workers=6)
    engine.tick()
    assert len(engine.portfolio.open_positions) == len(chains)

    # A delay, or the first worker finishes every fetch before the pool has
    # spun up the rest and the test proves nothing.
    client = CountingClient(chains, delay=0.01)
    engine.client = client
    engine._chains.clear()
    engine.manage_exits()

    assert len(client.threads) > 1
