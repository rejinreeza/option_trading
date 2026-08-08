"""Portfolio-level greeks: what the book is actually betting on.

`max_positions` caps the *count* of trades, not the exposure, and those are
very different things. A book of five long straddles is five bets that
volatility rises - one quiet week hurts all of them identically - but it looks
diversified to a position counter. That is exactly what happened here on
2026-08-03: five slots, five long-vega trades, opened in a single tick.

True correlation would need a covariance matrix estimated from price history,
which this project does not have and would not be able to trust if it did.
Aggregate greeks are the better answer anyway: they measure the shared exposure
directly rather than inferring it. Five straddles on five different underlyings
have no correlation the counter can see, but they add up to one large net vega,
and net vega is the thing that actually loses money together.

Signs follow the position: long options are positive vega and negative theta,
short options the reverse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..analytics.greeks import compute_greeks, year_fraction
from ..data.chain import OptionChain
from ..models import Position

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Exposure:
    """Aggregate greeks, in rupees where that makes sense."""

    delta: float
    """Delta-equivalent notional, in rupees: the value of underlying the book is
    effectively long or short. Comparable across underlyings and against
    capital, which raw share-delta is not. Zero is direction-neutral."""
    gamma: float
    """Change in that notional per 1 rupee move in the underlying."""
    theta: float
    """Rupees per calendar day. Negative means the book pays to wait."""
    vega: float
    """Rupees per 1 volatility point. The number that makes a straddle book
    correlated: every long-vol trade adds to it."""
    positions: int = 0
    unpriced: int = 0
    """Positions whose chain could not be fetched, so they are missing here."""

    def __add__(self, other: "Exposure") -> "Exposure":
        return Exposure(
            delta=self.delta + other.delta,
            gamma=self.gamma + other.gamma,
            theta=self.theta + other.theta,
            vega=self.vega + other.vega,
            positions=self.positions + other.positions,
            unpriced=self.unpriced + other.unpriced,
        )

    def __str__(self) -> str:
        return (
            f"delta {self.delta:+,.0f} gamma {self.gamma:+,.2f} "
            f"theta {self.theta:+,.0f}/day vega {self.vega:+,.0f}/pt"
        )


EMPTY = Exposure(delta=0.0, gamma=0.0, theta=0.0, vega=0.0)


def legs_exposure(
    legs, chain: OptionChain, risk_free_rate: float = 0.065, now=None
) -> Exposure | None:
    """Greeks for a set of legs against a chain. None when IV cannot be solved.

    Priced off the forward like everything else here - feeding spot in would
    push the basis into the volatility term and quietly distort every greek.
    """
    if not legs:
        return EMPTY

    spot = chain._pricing_spot(risk_free_rate)
    if spot is None or spot <= 0:
        return None

    t = year_fraction(chain.expiry, now)
    delta = gamma = theta = vega = 0.0

    for leg in legs:
        quote = chain.get(leg.strike, leg.option_type)
        if quote is None:
            return None
        iv = chain.solve_iv(quote, risk_free_rate)
        if not iv:
            return None

        greeks = compute_greeks(spot, leg.strike, t, iv, leg.option_type, risk_free_rate)
        quantity = leg.side.sign * leg.quantity

        # Delta is per-share; multiplying by spot puts it in rupees, so it can
        # be compared against capital rather than against a share count.
        delta += greeks.delta * quantity * chain.underlying_value
        gamma += greeks.gamma * quantity * chain.underlying_value
        theta += greeks.theta * quantity
        vega += greeks.vega * quantity

    return Exposure(delta=delta, gamma=gamma, theta=theta, vega=vega, positions=1)


def book_exposure(
    positions: list[Position],
    chain_for,
    risk_free_rate: float = 0.065,
) -> Exposure:
    """Sum exposure across open positions.

    `chain_for(position)` supplies the chain, or None. A position that cannot
    be priced is counted in `unpriced` rather than silently treated as flat -
    a book that looks smaller than it is would be the worst kind of wrong here.
    """
    total = EMPTY
    for position in positions:
        chain = chain_for(position)
        exposure = legs_exposure(position.legs, chain, risk_free_rate) if chain else None
        if exposure is None:
            total = total + Exposure(0.0, 0.0, 0.0, 0.0, positions=1, unpriced=1)
            continue
        total = total + exposure
    return total
