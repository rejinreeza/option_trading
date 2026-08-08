"""ATM implied volatility across expiries: the volatility term structure.

The existing volatility gate compares today's IV against its own trailing
90-day range. That is a good signal and a slow one - a fresh install has no
history, falls back to crude absolute IV bounds, and stays there for a month.
This project's own IV history was still reporting "not enough for IV rank yet"
on most symbols after a week.

Term structure needs no history at all. It reads several expiries of the same
underlying at one moment and asks whether near-dated volatility is rich or
cheap relative to far-dated. That is available on the very first tick.

The normal shape is **contango**: further expiries carry higher IV, because
more can happen in more time. When that inverts - **backwardation**, near-dated
IV above far-dated - the market is pricing something soon: earnings, a policy
decision, an event with a date on it. Selling front-month premium into
backwardation is selling exactly the risk that is elevated for a reason, which
is a different trade from harvesting a quiet market, however similar the IV
rank looks.

This is also the measurement calendar spreads need, since a calendar is a bet
on the slope between two expiries rather than on the level of either.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

log = logging.getLogger(__name__)

FLAT_BAND = 1.0
"""Volatility points within which a curve counts as flat rather than sloped."""


@dataclass(frozen=True)
class Point:
    expiry: date
    days: int
    iv: float
    """Annualised ATM implied volatility, 0.15 == 15%."""


@dataclass(frozen=True)
class TermStructure:
    underlying: str
    points: list[Point]

    @property
    def front(self) -> Point | None:
        return self.points[0] if self.points else None

    @property
    def back(self) -> Point | None:
        return self.points[-1] if len(self.points) > 1 else None

    @property
    def slope(self) -> float | None:
        """Back IV minus front IV, in volatility points.

        Positive is contango, the ordinary state. Negative is backwardation.
        """
        if self.front is None or self.back is None:
            return None
        return (self.back.iv - self.front.iv) * 100.0

    @property
    def ratio(self) -> float | None:
        """Front IV as a multiple of back IV.

        Scale-free, so a 2-point inversion on a 12% name and on a 40% name are
        not treated as the same thing - on the quiet name it is a much larger
        relative distortion.
        """
        if self.front is None or self.back is None or self.back.iv <= 0:
            return None
        return self.front.iv / self.back.iv

    @property
    def is_inverted(self) -> bool:
        """True when the front month is priced meaningfully above the back.

        Uses the same band as `shape`, deliberately. A bare `slope < 0` treats
        the IV solver's own convergence noise as an inversion - two chains
        priced at an identical vol can differ by a millionth of a point, which
        is not a market signal.
        """
        return self.shape() == "backwardation"

    def shape(self) -> str:
        slope = self.slope
        if slope is None:
            return "unknown"
        if slope < -FLAT_BAND:
            return "backwardation"
        if slope > FLAT_BAND:
            return "contango"
        return "flat"

    def __str__(self) -> str:
        if not self.points:
            return f"{self.underlying}: no term structure"
        legs = "  ".join(f"{p.days}d {p.iv * 100:.1f}%" for p in self.points)
        slope = self.slope
        tail = f" | {self.shape()} {slope:+.1f}pt" if slope is not None else ""
        return f"{self.underlying}: {legs}{tail}"


def build(underlying: str, chains, risk_free_rate: float = 0.065) -> TermStructure:
    """Measure ATM IV for each chain, ordered by expiry.

    Chains that cannot be solved are dropped rather than interpolated: a made-up
    point in the middle of a term structure would be indistinguishable from a
    measured one, and the whole value here is knowing which is which.
    """
    points: list[Point] = []
    today = date.today()

    for chain in chains:
        if chain is None:
            continue
        iv = chain.atm_iv(risk_free_rate)
        if not iv:
            log.debug("No solvable ATM IV for %s %s", underlying, chain.expiry)
            continue
        points.append(
            Point(expiry=chain.expiry, days=(chain.expiry - today).days, iv=iv)
        )

    points.sort(key=lambda p: p.expiry)
    return TermStructure(underlying=underlying, points=points)
