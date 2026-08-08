"""Margin estimation for multi-leg option positions.

This is an approximation, not a SPAN replica. NSE margins come from the SPAN
risk-array file plus an exposure margin, and brokers apply their own haircuts.
The point here is to stop the paper engine from doing something the real market
would never let it do - selling twenty naked straddles on a Rs 5 lakh account -
so the estimate deliberately errs high.

Two regimes:
  * Defined-risk (every short is covered by a long of the same right): margin is
    the worst-case loss at expiry, which is what exchanges actually charge for a
    recognised spread.
  * Naked short: a percentage of contract notional, since the loss is unbounded
    on the call side and merely enormous on the put side.
"""

from __future__ import annotations

from .models import Leg, OptionType

NAKED_MARGIN_PCT = 0.12
"""Approximate SPAN + exposure for a naked index option short, as % of notional."""


def net_quantity(legs: list[Leg], option_type: OptionType) -> int:
    """Signed quantity for one right. Negative means net short."""
    return sum(
        leg.side.sign * leg.quantity for leg in legs if leg.option_type is option_type
    )


def is_defined_risk(legs: list[Leg]) -> bool:
    """True when no right is left net short, so the payoff is bounded below."""
    return (
        net_quantity(legs, OptionType.CALL) >= 0
        and net_quantity(legs, OptionType.PUT) >= 0
    )


def payoff_at(legs: list[Leg], spot: float) -> float:
    return sum(leg.payoff_at(spot) for leg in legs)


def worst_case_loss(legs: list[Leg]) -> float:
    """Largest loss at expiry, as a positive number.

    The expiry payoff is piecewise linear with kinks only at strikes, so
    evaluating every strike plus the two outer regions finds the true minimum
    without scanning a grid.
    """
    if not legs:
        return 0.0

    strikes = sorted({leg.strike for leg in legs})
    probes = [0.0] + strikes + [strikes[-1] * 2.0]
    # Midpoints catch the case where the minimum sits between two strikes.
    probes += [(a + b) / 2.0 for a, b in zip(probes, probes[1:])]

    worst = min(payoff_at(legs, spot) for spot in probes)
    return max(0.0, -worst)


def net_debit(legs: list[Leg]) -> float:
    """Premium paid, net of premium received. Negative means a net credit."""
    return sum(leg.side.sign * leg.entry_price * leg.quantity for leg in legs)


def estimate_margin(legs: list[Leg]) -> float:
    """Approximate margin blocked by a position, over and above premium paid.

    Margin covers only the loss that premium already paid does not. A debit
    spread is fully funded by its debit and attracts no margin; an iron condor
    is a credit structure, so the whole width-minus-credit is margin. Callers
    charge debit and margin separately, so counting a loss in both would
    reserve the same rupees twice.
    """
    if not legs:
        return 0.0

    if is_defined_risk(legs):
        paid = max(0.0, net_debit(legs))
        return max(0.0, worst_case_loss(legs) - paid)

    # Unbounded risk: worst_case_loss is meaningless here, since its value is
    # set by whatever upper bound the probe happens to use. Fall back to a
    # percentage of the *net* short notional, so partial hedges still count.
    total = 0.0
    for option_type in (OptionType.CALL, OptionType.PUT):
        net = net_quantity(legs, option_type)
        if net >= 0:
            continue
        shorts = [
            leg
            for leg in legs
            if leg.option_type is option_type and leg.side.value == "SELL"
        ]
        short_qty = sum(leg.quantity for leg in shorts)
        if not short_qty:
            continue
        avg_strike = sum(leg.strike * leg.quantity for leg in shorts) / short_qty
        total += NAKED_MARGIN_PCT * avg_strike * abs(net)

    return total
