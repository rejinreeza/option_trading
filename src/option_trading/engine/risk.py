"""Risk gate and position sizing.

Strategies decide *what* to trade; this decides *whether* and *how much*. It is
the only place that knows the account's capital, so it is the only place that
can size a trade or refuse one. Every proposal passes through here before it
reaches a broker.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from ..config import RiskConfig
from ..margin import estimate_margin, is_defined_risk
from ..models import Proposal
from .portfolio import Portfolio

log = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    approved: bool
    lots: int = 0
    reason: str = ""
    risk_amount: float = 0.0
    margin: float = 0.0

    def __str__(self) -> str:
        if self.approved:
            return f"approved {self.lots} lot(s), risk {self.risk_amount:,.0f}"
        return f"rejected: {self.reason}"


def scale_proposal(proposal: Proposal, lots: int) -> Proposal:
    """Return a copy of the proposal with every leg resized to `lots`."""
    scaled = replace(
        proposal,
        legs=[replace(leg, lots=lots) for leg in proposal.legs],
    )
    # Payoff figures were computed for the original size; rescale them.
    factor = lots / proposal.legs[0].lots if proposal.legs and proposal.legs[0].lots else lots
    if proposal.max_loss is not None:
        scaled.max_loss = proposal.max_loss * factor
    if proposal.max_profit is not None:
        scaled.max_profit = proposal.max_profit * factor
    return scaled


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self._halted_reason: str | None = None

    # ---- portfolio-level gates -----------------------------------------

    def check_halt(self, portfolio: Portfolio, unrealized: float = 0.0) -> str | None:
        """Stop opening new positions once the day's loss limit is breached.

        Unrealised loss counts toward the limit: a book already deep underwater
        should not be adding risk just because nothing has been booked yet.
        """
        limit = self.config.capital * self.config.max_daily_loss_pct / 100.0
        day_pnl = portfolio.realized_pnl_today() + unrealized
        if day_pnl <= -limit:
            return (
                f"daily loss limit hit: {day_pnl:,.0f} against a limit of {-limit:,.0f}"
            )
        return None

    # ---- per-trade evaluation -------------------------------------------

    def evaluate(
        self,
        proposal: Proposal,
        portfolio: Portfolio,
        available_funds: float,
        unrealized: float = 0.0,
    ) -> RiskDecision:
        halt = self.check_halt(portfolio, unrealized)
        if halt:
            return RiskDecision(approved=False, reason=halt)

        if len(portfolio.open_positions) >= self.config.max_positions:
            return RiskDecision(
                approved=False,
                reason=f"already at {self.config.max_positions} open positions",
            )

        held = portfolio.count_for(proposal.underlying)
        if held >= self.config.max_positions_per_underlying:
            return RiskDecision(
                approved=False,
                reason=f"already holding {held} position(s) in {proposal.underlying}",
            )

        if not is_defined_risk(proposal.legs) and not self.config.allow_naked_short:
            return RiskDecision(
                approved=False,
                reason="naked short legs are disabled (risk.allow_naked_short)",
            )

        return self._size(proposal, portfolio, available_funds)

    def check_exposure(self, book, candidate) -> str | None:
        """Whether adding `candidate` keeps the book inside its greek limits.

        Both arguments are `Exposure`. Returns a rejection reason, or None.

        This is the diversification gate, and it is checked in greek units
        rather than by counting correlated names because that is where the
        shared risk actually lives - five long straddles are one large vega
        bet however many different underlyings they span.
        """
        capital = self.config.capital
        if capital <= 0:
            return None

        combined_vega = book.vega + candidate.vega
        vega_limit = capital * self.config.max_net_vega_pct / 100.0
        if vega_limit > 0 and abs(combined_vega) > vega_limit:
            direction = "long" if combined_vega > 0 else "short"
            return (
                f"net vega would reach {combined_vega:+,.0f}/pt ({direction} vol), "
                f"over the {vega_limit:,.0f} limit"
            )

        combined_delta = book.delta + candidate.delta
        delta_limit = capital * self.config.max_net_delta_pct / 100.0
        if delta_limit > 0 and abs(combined_delta) > delta_limit:
            return (
                f"net delta would reach {combined_delta:+,.0f}, "
                f"over the {delta_limit:,.0f} limit"
            )

        return None

    def _size(
        self, proposal: Proposal, portfolio: Portfolio, available_funds: float
    ) -> RiskDecision:
        base_lots = proposal.legs[0].lots if proposal.legs else 1
        if base_lots <= 0:
            return RiskDecision(approved=False, reason="proposal has no size")

        risk_per_lot = self._risk_per_lot(proposal, base_lots)
        if risk_per_lot <= 0:
            return RiskDecision(approved=False, reason="could not quantify risk")

        budget = self.config.capital * self.config.max_risk_per_trade_pct / 100.0
        lots = int(budget // risk_per_lot)

        if lots < 1:
            return RiskDecision(
                approved=False,
                reason=(
                    f"one lot risks {risk_per_lot:,.0f}, over the per-trade "
                    f"budget of {budget:,.0f}"
                ),
            )

        lots = min(lots, self.config.max_lots_per_leg)

        # Shrink to fit the remaining deployment headroom and cash, rather than
        # rejecting outright - a smaller version of a good trade is still good.
        lots = self._fit_to_capacity(proposal, portfolio, available_funds, base_lots, lots)
        if lots < 1:
            return RiskDecision(
                approved=False,
                reason="no capital headroom for even one lot",
            )

        sized = scale_proposal(proposal, lots)
        return RiskDecision(
            approved=True,
            lots=lots,
            risk_amount=risk_per_lot * lots,
            margin=estimate_margin(sized.legs),
            reason=f"{lots} lot(s), risking {risk_per_lot * lots:,.0f}",
        )

    def _risk_per_lot(self, proposal: Proposal, base_lots: int) -> float:
        """Rupees at risk for a single lot of this structure.

        Risk is measured to the stop, not to the theoretical worst case, because
        the engine actively enforces that stop on every tick. Sizing a straddle
        as though it will be held to zero would make almost every trade look
        unaffordable on a retail account, and would systematically under-size
        the ones that did pass.

        The caveat is real and worth stating: a stop is not a guarantee. An
        overnight gap or a frozen market can carry the position through it, and
        the loss is then bounded only by `max_loss` (or by nothing at all, for a
        naked short). `max_deployed_pct` is the backstop for that case, since it
        limits total premium and margin at risk regardless of stops.
        """
        if proposal.max_loss is not None:
            worst_case_per_lot = proposal.max_loss / base_lots
            stop_fraction = min(1.0, max(0.0, proposal.stop_pct / 100.0))
            risk_basis = abs(proposal.net_debit) / base_lots
            # Never claim less risk than the stop implies, nor more than the
            # structure can actually lose.
            return min(worst_case_per_lot, max(risk_basis * stop_fraction, 0.0)) or worst_case_per_lot

        # Undefined risk: no worst case exists, so the margin blocked is the
        # closest available measure of what the position can cost.
        return estimate_margin(proposal.legs) / base_lots

    def _fit_to_capacity(
        self,
        proposal: Proposal,
        portfolio: Portfolio,
        available_funds: float,
        base_lots: int,
        lots: int,
    ) -> int:
        deploy_cap = self.config.capital * self.config.max_deployed_pct / 100.0
        headroom = deploy_cap - portfolio.deployed_capital()

        while lots >= 1:
            sized = scale_proposal(proposal, lots)
            debit = max(0.0, sized.net_debit)
            margin = estimate_margin(sized.legs)
            required = debit + margin

            if required <= headroom and required <= available_funds:
                return lots
            lots -= 1

        return 0
