"""Strategy interface, shared entry filters, and default exit rules."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable
from datetime import date, datetime

from ..config import ExecutionConfig, FilterConfig
from ..data.chain import OptionChain
from ..models import Leg, OptionQuote, OptionType, Position, Proposal, Side
from ..pricing import fill_price

log = logging.getLogger(__name__)


@dataclass
class StrategyContext:
    """Everything a strategy needs to make one decision."""

    chain: OptionChain
    now: datetime = field(default_factory=datetime.now)
    atm_iv: float | None = None
    iv_rank: float | None = None
    iv_percentile: float | None = None
    risk_free_rate: float = 0.065
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    term_structure: Callable[[], object] | None = None
    """Supplied lazily, because measuring it costs a chain fetch per expiry.

    Only strategies that actually gate on the slope should pay for it, so this
    is a callable rather than a value.
    """

    def slope(self) -> float | None:
        """Back-month ATM IV minus front, in vol points. None when unavailable."""
        if self.term_structure is None:
            return None
        structure = self.term_structure()
        return structure.slope if structure else None

    @property
    def spot(self) -> float:
        return self.chain.underlying_value

    @property
    def days_to_expiry(self) -> int:
        return (self.chain.expiry - self.now.date()).days

    def expected_move(self, sigmas: float = 1.0) -> float | None:
        """Spot move implied by ATM IV over the remaining life, in points.

        This is the market's own forecast of how far the underlying travels by
        expiry. A long straddle is only worth owning if it breaks even inside
        that distance; a short straddle is only safe if its breakevens sit
        outside it.
        """
        if not self.atm_iv:
            return None
        t = self.chain.time_to_expiry(self.now)
        return self.spot * self.atm_iv * math.sqrt(t) * sigmas


class Strategy(ABC):
    """Base class for option strategies.

    Subclasses declare `default_params`, implement `build`, and inherit the
    liquidity filtering, leg construction, and exit logic.
    """

    name: str = "strategy"
    description: str = ""
    default_params: dict = {}

    def __init__(
        self,
        params: dict | None = None,
        filters: FilterConfig | None = None,
    ) -> None:
        self.params = {**self.default_params, **(params or {})}
        self.filters = filters or FilterConfig()

    def param(self, key: str, default=None):
        return self.params.get(key, default)

    # ---- entry ---------------------------------------------------------

    def evaluate(self, ctx: StrategyContext) -> Proposal | None:
        """Run shared gates, then delegate to the subclass."""
        reason = self.gate(ctx)
        if reason:
            log.debug("%s %s: %s", self.name, ctx.chain.underlying, reason)
            return None
        return self.build(ctx)

    def gate(self, ctx: StrategyContext) -> str | None:
        """Filters every strategy shares. Returns a rejection reason, or None."""
        dte = ctx.days_to_expiry
        if dte < self.param("min_dte", self.filters.min_days_to_expiry):
            return f"only {dte}d to expiry"
        if dte > self.param("max_dte", self.filters.max_days_to_expiry):
            return f"{dte}d to expiry is too far out"
        if ctx.chain.lot_size <= 0:
            return "unknown lot size"
        if ctx.atm_iv is None:
            return "could not determine ATM IV"
        return self.volatility_gate(ctx) or self.term_structure_gate(ctx)

    def term_structure_gate(self, ctx: StrategyContext) -> str | None:
        """Optional check on the shape of the volatility curve.

        Off unless `min_slope` or `max_slope` is set, because it costs a chain
        fetch per expiry to measure and most strategies do not need it.

        Where it earns its keep is premium selling. IV rank says how high
        volatility is against its own history; slope says *why*. Front-month IV
        above back-month - backwardation - means the market has priced a dated
        event, and selling into that is selling the risk that is elevated for a
        reason. A rich IV rank looks identical in both cases.
        """
        min_slope = self.param("min_slope")
        max_slope = self.param("max_slope")
        if min_slope is None and max_slope is None:
            return None

        slope = ctx.slope()
        if slope is None:
            # Only one expiry, or IV unsolvable on the others. Not a reason to
            # refuse a trade that every other gate has accepted.
            return None

        if min_slope is not None and slope < min_slope:
            return f"term structure {slope:+.1f}pt, below {min_slope:+.1f} (inverted)"
        if max_slope is not None and slope > max_slope:
            return f"term structure {slope:+.1f}pt, above {max_slope:+.1f}"
        return None

    def volatility_gate(self, ctx: StrategyContext) -> str | None:
        """Volatility regime check, common to all premium-buying/selling logic.

        IV rank is preferred, but a fresh install has no history to rank
        against. Rather than refusing to trade for the first month, it falls
        back to absolute IV bounds, which are coarser but always available.
        """
        min_rank = self.param("min_iv_rank")
        max_rank = self.param("max_iv_rank")

        if ctx.iv_rank is not None:
            if min_rank is not None and ctx.iv_rank < min_rank:
                return f"IV rank {ctx.iv_rank:.0f} below {min_rank}"
            if max_rank is not None and ctx.iv_rank > max_rank:
                return f"IV rank {ctx.iv_rank:.0f} above {max_rank}"
            return None

        iv_pct = (ctx.atm_iv or 0.0) * 100.0
        min_abs = self.param("min_iv_abs")
        max_abs = self.param("max_iv_abs")
        if min_abs is not None and iv_pct < min_abs:
            return f"IV {iv_pct:.1f}% below absolute floor {min_abs}% (no IV history yet)"
        if max_abs is not None and iv_pct > max_abs:
            return f"IV {iv_pct:.1f}% above absolute cap {max_abs}% (no IV history yet)"
        return None

    @abstractmethod
    def build(self, ctx: StrategyContext) -> Proposal | None:
        """Construct the proposal, or return None if no acceptable strikes exist."""

    # ---- leg helpers ---------------------------------------------------

    def quote_for(
        self,
        ctx: StrategyContext,
        strike: float | None,
        option_type: OptionType,
        protective: bool = False,
    ) -> OptionQuote | None:
        """Fetch a quote and apply liquidity filters. None means unusable.

        `protective` marks a far-OTM wing bought to cap risk. Such a leg is
        meant to be cheap - rejecting it for trading below `min_premium` would
        rule out every defined-risk structure on exactly the underlyings where
        the wings are most affordable.
        """
        if strike is None:
            return None
        quote = ctx.chain.get(strike, option_type)
        if quote is None:
            return None

        min_premium = 0.0 if protective else self.param(
            "min_premium", self.filters.min_premium
        )

        if not ctx.chain.is_tradable(
            quote,
            max_spread_pct=self.param("max_spread_pct", self.filters.max_spread_pct),
            min_open_interest=self.param("min_oi", self.filters.min_open_interest),
            min_volume=self.param("min_volume", self.filters.min_volume),
            min_premium=min_premium,
            max_spread_ticks=self.param(
                "max_spread_ticks", self.filters.max_spread_ticks
            ),
        ):
            return None
        return quote

    def make_leg(
        self,
        ctx: StrategyContext,
        quote: OptionQuote,
        side: Side,
        lots: int = 1,
    ) -> Leg | None:
        """Build a leg priced at what execution is actually expected to cost."""
        price = fill_price(
            quote,
            side,
            fill_model=ctx.execution.fill_model,
            slippage_pct=ctx.execution.slippage_pct,
        )
        if price is None:
            return None
        return Leg(
            underlying=ctx.chain.underlying,
            expiry=ctx.chain.expiry,
            strike=quote.strike,
            option_type=quote.option_type,
            side=side,
            lots=lots,
            lot_size=ctx.chain.lot_size,
            entry_price=price,
        )

    # ---- exit ----------------------------------------------------------

    def exit_signal(
        self,
        position: Position,
        chain: OptionChain,
        now: datetime | None = None,
    ) -> str | None:
        """Reason to close, or None to hold.

        Target and stop are expressed as a percentage of the premium at risk,
        so they mean the same thing whether the position is a debit or credit.
        """
        now = now or datetime.now()

        prices = {}
        for leg in position.legs:
            quote = chain.get(leg.strike, leg.option_type)
            if quote is not None:
                prices[(leg.strike, leg.option_type.value)] = quote.mid

        if len(prices) < len(position.legs):
            return None  # Incomplete marks - do not act on a partial picture.

        pnl = position.unrealized_pnl(prices)
        basis = position.risk_basis
        pnl_pct = 100.0 * pnl / basis

        if pnl_pct >= position.target_pct:
            return f"target hit ({pnl_pct:+.0f}% of premium)"
        if pnl_pct <= -position.stop_pct:
            return f"stop hit ({pnl_pct:+.0f}% of premium)"

        exit_dte = self.param("exit_dte", 0)
        if (position.expiry - now.date()).days <= exit_dte:
            return f"within {exit_dte}d of expiry"

        return None

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


def annotate_payoff(proposal: Proposal, spot: float) -> Proposal:
    """Fill in max profit, max loss, and breakevens from the leg payoff.

    Computed from the actual legs rather than from a per-strategy formula, so
    it stays correct for any combination and cannot drift out of sync.
    """
    legs = proposal.legs
    strikes = sorted({leg.strike for leg in legs})
    if not strikes:
        return proposal

    lo = max(0.0, strikes[0] * 0.5)
    hi = strikes[-1] * 1.5
    probes = [lo, hi] + strikes
    probes += [(a + b) / 2.0 for a, b in zip(sorted(probes), sorted(probes)[1:])]

    payoffs = [(s, proposal.payoff_at(s)) for s in sorted(probes)]
    best = max(p for _, p in payoffs)
    worst = min(p for _, p in payoffs)

    from ..margin import is_defined_risk

    proposal.max_profit = None if not _bounded_above(legs) else best
    proposal.max_loss = abs(worst) if is_defined_risk(legs) else None

    breakevens = []
    for (s1, p1), (s2, p2) in zip(payoffs, payoffs[1:]):
        if p1 == 0:
            breakevens.append(s1)
        elif (p1 < 0 < p2) or (p2 < 0 < p1):
            breakevens.append(s1 + (s2 - s1) * abs(p1) / (abs(p1) + abs(p2)))
    proposal.breakevens = sorted(set(round(b, 2) for b in breakevens))

    return proposal


def _bounded_above(legs: list[Leg]) -> bool:
    """True when profit is capped, i.e. no net long call and no net long put."""
    from ..margin import net_quantity

    return (
        net_quantity(legs, OptionType.CALL) <= 0
        and net_quantity(legs, OptionType.PUT) <= 0
    )
