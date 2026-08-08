"""Volatility term structure and the slope gate.

The signal this adds is availability: IV rank needs 90 days of history before it
says anything, and a fresh install spends that month on crude absolute bounds.
Slope is readable on the first tick.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from conftest import make_chain

from option_trading.analytics.termstructure import Point, TermStructure, build
from option_trading.config import FilterConfig
from option_trading.strategies import REGISTRY
from option_trading.strategies.base import StrategyContext

RATE = 0.065


def structure_of(*specs) -> TermStructure:
    """Build from (dte, vol) pairs."""
    chains = [make_chain(underlying="TEST", vol=vol, dte=dte) for dte, vol in specs]
    return build("TEST", chains, RATE)


# ---- measurement ---------------------------------------------------------


def test_recovers_the_vol_each_chain_was_priced_at():
    structure = structure_of((7, 0.15), (35, 0.20))
    assert structure.front.iv == pytest.approx(0.15, abs=0.01)
    assert structure.back.iv == pytest.approx(0.20, abs=0.01)


def test_points_are_ordered_by_expiry_not_by_input():
    structure = structure_of((35, 0.20), (7, 0.15))
    assert [p.days for p in structure.points] == sorted(p.days for p in structure.points)


def test_contango_is_a_positive_slope():
    structure = structure_of((7, 0.15), (35, 0.20))
    assert structure.slope == pytest.approx(5.0, abs=0.5)
    assert structure.shape() == "contango"
    assert not structure.is_inverted


def test_backwardation_is_a_negative_slope():
    structure = structure_of((7, 0.30), (35, 0.20))
    assert structure.slope < 0
    assert structure.shape() == "backwardation"
    assert structure.is_inverted


def test_a_flat_curve_is_neither():
    structure = structure_of((7, 0.20), (35, 0.20))
    assert structure.shape() == "flat"
    assert not structure.is_inverted


def test_ratio_is_scale_free():
    """A 2-point inversion means more on a quiet name than a jumpy one."""
    quiet = structure_of((7, 0.14), (35, 0.12))
    jumpy = structure_of((7, 0.42), (35, 0.40))

    assert quiet.slope == pytest.approx(jumpy.slope, abs=0.3)
    assert quiet.ratio > jumpy.ratio


def test_unsolvable_chains_are_dropped_not_interpolated():
    """A made-up point would be indistinguishable from a measured one."""
    good = make_chain(underlying="TEST", vol=0.20, dte=7)
    blank = make_chain(underlying="TEST", vol=0.20, dte=35)
    blank.quotes = {}

    structure = build("TEST", [good, blank], RATE)
    assert len(structure.points) == 1
    assert structure.slope is None


def test_a_single_expiry_has_no_slope():
    structure = structure_of((7, 0.20))
    assert structure.back is None
    assert structure.slope is None
    assert structure.shape() == "unknown"


def test_no_chains_at_all_is_survivable():
    structure = build("TEST", [], RATE)
    assert structure.points == []
    assert structure.slope is None
    assert "no term structure" in str(structure)


# ---- the gate ------------------------------------------------------------


def context(vol, dte, slope_source=None, iv_rank=None):
    chain = make_chain(underlying="TEST", vol=vol, dte=dte)
    return StrategyContext(
        chain=chain,
        atm_iv=chain.atm_iv(RATE),
        iv_rank=iv_rank,
        term_structure=slope_source,
        risk_free_rate=RATE,
    )


def condor(**params):
    return REGISTRY["iron_condor"](params=params, filters=FilterConfig())


def test_premium_selling_refuses_a_sharp_inversion():
    inverted = structure_of((7, 0.35), (35, 0.25))
    ctx = context(0.35, 7, lambda: inverted, iv_rank=80)

    reason = condor().term_structure_gate(ctx)
    assert reason is not None
    assert "inverted" in reason


def test_premium_selling_accepts_contango():
    normal = structure_of((7, 0.30), (35, 0.35))
    ctx = context(0.30, 7, lambda: normal, iv_rank=80)
    assert condor().term_structure_gate(ctx) is None


def test_a_mild_inversion_is_tolerated():
    """The floor is -1.0pt, not zero: noise should not block a trade."""
    mild = structure_of((7, 0.302), (35, 0.30))
    ctx = context(0.30, 7, lambda: mild, iv_rank=80)
    assert condor().term_structure_gate(ctx) is None


def test_the_gate_is_off_without_a_threshold():
    inverted = structure_of((7, 0.35), (35, 0.25))
    ctx = context(0.35, 7, lambda: inverted)

    strategy = condor(min_slope=None)
    assert strategy.term_structure_gate(ctx) is None


def test_a_missing_measurement_does_not_block_a_trade():
    """One expiry, or unsolvable IV, is not evidence against the trade."""
    ctx = context(0.30, 7, lambda: None, iv_rank=80)
    assert condor().term_structure_gate(ctx) is None

    no_source = context(0.30, 7, None, iv_rank=80)
    assert condor().term_structure_gate(no_source) is None


def test_max_slope_rejects_steep_contango():
    steep = structure_of((7, 0.20), (35, 0.40))
    ctx = context(0.20, 7, lambda: steep, iv_rank=80)

    reason = condor(min_slope=None, max_slope=5.0).term_structure_gate(ctx)
    assert reason is not None
    assert "above" in reason


def test_the_volatility_gate_runs_first(monkeypatch):
    """Slope costs a chain fetch per expiry, so a rejected trade must not pay.

    `gate` short-circuits, and this pins that: an IV rank failure has to return
    before the term structure is ever asked for.
    """
    measured = []

    def source():
        measured.append(1)
        return structure_of((7, 0.35), (35, 0.25))

    # IV rank of 10 is far below the condor's floor of 55.
    ctx = context(0.30, 7, source, iv_rank=10)
    reason = condor().gate(ctx)

    assert "IV rank" in reason
    assert measured == []


def test_the_slope_is_measured_when_the_earlier_gates_pass():
    measured = []

    def source():
        measured.append(1)
        return structure_of((7, 0.35), (35, 0.25))

    ctx = context(0.30, 7, source, iv_rank=80)
    condor().gate(ctx)
    assert measured == [1]


# ---- engine integration --------------------------------------------------


def test_engine_measures_across_expiries(tmp_path):
    from test_engine import FakeClient, make_config
    from option_trading.brokers.paper import PaperBroker
    from option_trading.engine.runner import Engine

    near = make_chain(underlying="TEST", vol=0.30, dte=7)
    far = make_chain(underlying="TEST", vol=0.20, dte=35)

    class MultiExpiry(FakeClient):
        def expiries(self, symbol):
            return [near.expiry, far.expiry]

        def chain(self, symbol, expiry):
            return near if expiry == near.expiry else far

    config = make_config(tmp_path)
    broker = PaperBroker(config.risk.capital, config.execution, config.filters)
    engine = Engine(config, client=MultiExpiry({"TEST": near}), broker=broker)

    structure = engine.term_structure("TEST")
    assert structure is not None
    assert structure.is_inverted
    # Memoised for the tick: a second call must not refetch.
    assert engine.term_structure("TEST") is structure
