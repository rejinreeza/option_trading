"""Paper broker: simulated fills against real live quotes.

Fills are deliberately pessimistic. The default model crosses the spread (buy at
the ask, sell at the bid) and then applies additional slippage on top. Backtests
and paper runs that fill at mid are the single most common reason a strategy
looks profitable on paper and loses money live - on a NIFTY straddle the round
trip crosses four spreads, which is most of the edge.
"""

from __future__ import annotations

import logging
from datetime import datetime

from ..config import ExecutionConfig, FilterConfig
from ..costs import leg_costs
from ..data.chain import OptionChain
from ..margin import estimate_margin
from ..models import Fill, Leg, Side
from ..pricing import fill_price
from .base import Broker, ExecutionResult, InsufficientLiquidityError

log = logging.getLogger(__name__)


class PaperBroker(Broker):
    name = "paper"

    def __init__(
        self,
        starting_cash: float,
        execution: ExecutionConfig | None = None,
        filters: FilterConfig | None = None,
    ) -> None:
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.execution = execution or ExecutionConfig()
        self.filters = filters or FilterConfig()
        self.blocked_margin = 0.0
        self.fills: list[Fill] = []

    # ---- Broker interface ---------------------------------------------

    def is_connected(self) -> bool:
        return True

    def available_funds(self) -> float:
        return self.cash - self.blocked_margin

    def sync_from_portfolio(self, realized_pnl: float, open_positions: list) -> None:
        """Recompute cash and blocked margin from the persisted book.

        Realised P&L is already net of its own charges, so it is applied whole;
        open positions still hold their debit and entry costs out of cash.
        """
        self.cash = self.starting_cash + realized_pnl
        self.blocked_margin = 0.0
        for position in open_positions:
            self.cash -= position.net_debit + position.entry_costs
            self.blocked_margin += estimate_margin(position.legs)

    def execute_legs(
        self,
        legs: list[Leg],
        chain: OptionChain,
        opening: bool = True,
    ) -> ExecutionResult:
        """Price every leg first, then commit. No partial fills."""
        if not legs:
            return ExecutionResult(fills=[], ok=False, message="no legs")

        priced: list[tuple[Leg, float, Side]] = []
        for leg in legs:
            # Closing reverses each leg: a long call is closed by selling it.
            side = leg.side if opening else leg.side.opposite
            try:
                price = self._fill_price(leg, side, chain, opening)
            except InsufficientLiquidityError as exc:
                return ExecutionResult(fills=[], ok=False, message=str(exc))
            priced.append((leg, price, side))

        if opening:
            shortfall = self._check_funds(legs, priced)
            if shortfall:
                return ExecutionResult(fills=[], ok=False, message=shortfall)

        now = datetime.now()
        fills: list[Fill] = []
        for leg, price, side in priced:
            costs = leg_costs(
                price, leg.quantity, side, self.execution.brokerage_per_order
            ).total
            # Premium: money leaves on a buy, arrives on a sell.
            self.cash += -side.sign * price * leg.quantity - costs
            fills.append(
                Fill(
                    leg=leg,
                    price=price,
                    quantity=leg.quantity,
                    costs=costs,
                    timestamp=now,
                )
            )

        margin = estimate_margin(legs)
        self.blocked_margin += margin if opening else -margin
        self.blocked_margin = max(0.0, self.blocked_margin)

        self.fills.extend(fills)
        result = ExecutionResult(fills=fills, ok=True)
        log.info(
            "%s %d leg(s) on %s: cash flow %.2f (costs %.2f)",
            "OPEN" if opening else "CLOSE",
            len(fills),
            chain.underlying,
            result.net_cash_flow,
            result.total_costs,
        )
        return result

    # ---- pricing -------------------------------------------------------

    def _fill_price(
        self, leg: Leg, side: Side, chain: OptionChain, opening: bool
    ) -> float:
        quote = chain.get(leg.strike, leg.option_type)
        if quote is None:
            raise InsufficientLiquidityError(
                f"No quote for {leg.underlying} {leg.strike:g} {leg.option_type.value}"
            )

        # An entry into a one-sided market is refused; an exit still has to
        # happen, so it marks against last traded and accepts the estimate.
        allow_one_sided = not opening or not self.execution.require_two_sided_quote

        price = fill_price(
            quote,
            side,
            fill_model=self.execution.fill_model,
            slippage_pct=self.execution.slippage_pct,
            allow_one_sided=allow_one_sided,
        )
        if price is None:
            raise InsufficientLiquidityError(
                f"No usable price for {quote.label()} (bid={quote.bid} ask={quote.ask})"
            )
        return price

    def _check_funds(
        self, legs: list[Leg], priced: list[tuple[Leg, float, Side]]
    ) -> str | None:
        """Return an error message when the position cannot be afforded."""
        net_debit = sum(side.sign * price * leg.quantity for leg, price, side in priced)
        est_costs = sum(
            leg_costs(price, leg.quantity, side, self.execution.brokerage_per_order).total
            for leg, price, side in priced
        )
        margin = estimate_margin(legs)
        required = max(0.0, net_debit) + est_costs + margin

        if required > self.available_funds():
            return (
                f"insufficient funds: need {required:,.0f} "
                f"(debit {max(0.0, net_debit):,.0f} + costs {est_costs:,.0f} "
                f"+ margin {margin:,.0f}), have {self.available_funds():,.0f}"
            )
        return None

    # ---- reporting -----------------------------------------------------

    def summary(self) -> dict:
        return {
            "starting_cash": self.starting_cash,
            "cash": self.cash,
            "blocked_margin": self.blocked_margin,
            "available": self.available_funds(),
            "realized_change": self.cash - self.starting_cash,
            "fill_count": len(self.fills),
        }
