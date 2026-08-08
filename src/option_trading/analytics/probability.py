"""Probability of profit and expected value for a whole structure.

Without this the engine treats every proposal that clears its gates as equally
worth doing, which is badly wrong: a 0.20-delta iron condor wins most of the
time for a small credit, while a long straddle loses most of the time and pays
for it with the occasional large win. Both can be good trades; they are not the
same trade, and ranking them by size alone funds the cheapest rather than the
best.

The model is deliberately the same one used to price the legs - lognormal
terminal spot under Black-Scholes. That is a real assumption and it understates
tail risk, since actual index returns have fatter tails than lognormal. The
numbers here are therefore comparative, not predictive: useful for ranking two
candidates against each other, not for promising a win rate.

Everything is measured at expiry. A position closed early at its target exits
sooner and more often than these numbers imply, which makes them conservative
for the long structures and optimistic for the short ones.

**What the expected value actually measures.** The distribution is risk-neutral,
so a structure transacted at fair value scores exactly zero by construction -
this cannot and does not forecast profit. What moves it away from zero is the
difference between what we paid and what the model thinks the legs are worth,
which is two real and separable things:

  * the spread we crossed to get filled, always a subtraction, and
  * volatility skew, since a single ATM vol is used across all strikes while
    each leg was quoted on its own. Selling OTM wings at a richer IV than ATM
    scores positive here, and that is the volatility risk premium showing up
    rather than an artefact.

So read EV as execution and skew edge measured against the market's own pricing,
not as expected profit. Ranking by it prefers the trade that gives away least at
entry. `win_probability` needs none of these caveats - it is just the mass of
the terminal distribution that lands beyond the breakevens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..models import Proposal
from .greeks import _norm_cdf, year_fraction


@dataclass(frozen=True)
class Outcome:
    """Expiry-distribution summary of one proposal."""

    win_probability: float
    """Chance the payoff at expiry is above zero, 0-1."""
    expected_value: float
    """Probability-weighted P&L in rupees, before costs."""
    expected_win: float
    """Mean P&L across the profitable region."""
    expected_loss: float
    """Mean P&L across the losing region. Negative."""

    @property
    def edge_ratio(self) -> float:
        """Expected value per rupee of expected loss.

        Scale-free, so a NIFTY structure and a small-cap one can be compared
        without the bigger notional automatically winning.
        """
        if self.expected_loss >= 0:
            return 0.0
        return self.expected_value / abs(self.expected_loss)

    def __str__(self) -> str:
        return (
            f"POP {self.win_probability * 100:.0f}% "
            f"EV {self.expected_value:+,.0f} "
            f"(win {self.expected_win:+,.0f} / loss {self.expected_loss:+,.0f})"
        )


def terminal_probability(spot: float, level: float, t: float, vol: float, r: float) -> float:
    """Risk-neutral probability that spot at expiry lands below `level`.

    This is N(-d2) in Black-Scholes terms - the same quantity that prices the
    option, which is why an option's delta approximates its chance of finishing
    in the money.
    """
    if spot <= 0 or level <= 0 or t <= 0 or vol <= 0:
        return 1.0 if spot < level else 0.0
    d2 = (math.log(spot / level) + (r - 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    return _norm_cdf(-d2)


def _quantile(spot: float, p: float, t: float, vol: float, r: float) -> float:
    """Inverse of `terminal_probability`, by bisection.

    Bisection rather than an inverse-normal approximation for the same reason
    the IV solver uses it: it is slower but cannot silently return a wrong
    answer in the tails, and this runs a few dozen times per tick, not
    per quote.
    """
    lo, hi = spot * 1e-3, spot * 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if terminal_probability(spot, mid, t, vol, r) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate(
    proposal: Proposal,
    spot: float,
    vol: float,
    now=None,
    risk_free_rate: float = 0.065,
    steps: int = 400,
) -> Outcome | None:
    """Probability and expected value of `proposal`, measured at expiry.

    Integrates the payoff over the terminal distribution in equal-probability
    slices rather than equal-price ones. Equal price steps would spend most of
    their samples in tails that carry almost no probability mass while stepping
    straight over a narrow condor body, which is exactly where the payoff
    changes fastest.
    """
    if not proposal.legs or vol <= 0 or spot <= 0:
        return None

    t = year_fraction(proposal.expiry, now)
    if t <= 0:
        return None

    win_prob = 0.0
    expected = 0.0
    win_mass = win_sum = 0.0
    loss_mass = loss_sum = 0.0

    slice_mass = 1.0 / steps
    for i in range(steps):
        # Midpoint of the slice, so each sample carries identical probability.
        price = _quantile(spot, (i + 0.5) * slice_mass, t, vol, risk_free_rate)
        payoff = proposal.payoff_at(price)

        expected += payoff * slice_mass
        if payoff > 0:
            win_prob += slice_mass
            win_mass += slice_mass
            win_sum += payoff * slice_mass
        else:
            loss_mass += slice_mass
            loss_sum += payoff * slice_mass

    return Outcome(
        win_probability=win_prob,
        expected_value=expected,
        expected_win=win_sum / win_mass if win_mass else 0.0,
        expected_loss=loss_sum / loss_mass if loss_mass else 0.0,
    )
