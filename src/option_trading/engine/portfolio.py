"""Open book, realised P&L, and deployed-capital accounting."""

from __future__ import annotations

import logging
from datetime import date, datetime

from ..brokers.base import ExecutionResult
from ..data.chain import OptionChain
from ..margin import estimate_margin
from ..models import Position, PositionStatus, Proposal
from ..store.ledger import Ledger

log = logging.getLogger(__name__)


class Portfolio:
    def __init__(self, ledger: Ledger, capital: float) -> None:
        self.ledger = ledger
        self.capital = capital
        self.positions: list[Position] = ledger.load_positions()
        if self.positions:
            log.info("Resumed %d open position(s) from disk", len(self.positions))

    # ---- book ----------------------------------------------------------

    @property
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.status is PositionStatus.OPEN]

    def count_for(self, underlying: str) -> int:
        return sum(1 for p in self.open_positions if p.underlying == underlying)

    def find(self, position_id: str) -> Position | None:
        return next((p for p in self.positions if p.id == position_id), None)

    def open_position(
        self, proposal: Proposal, result: ExecutionResult, spot: float
    ) -> Position:
        """Record a filled proposal, using actual fill prices rather than quotes."""
        filled_legs = []
        for fill in result.fills:
            filled_legs.append(
                type(fill.leg)(
                    underlying=fill.leg.underlying,
                    expiry=fill.leg.expiry,
                    strike=fill.leg.strike,
                    option_type=fill.leg.option_type,
                    side=fill.leg.side,
                    lots=fill.leg.lots,
                    lot_size=fill.leg.lot_size,
                    entry_price=fill.price,
                )
            )

        net_debit = sum(leg.side.sign * leg.entry_price * leg.quantity for leg in filled_legs)

        position = Position(
            strategy=proposal.strategy,
            underlying=proposal.underlying,
            expiry=proposal.expiry,
            legs=filled_legs,
            opened_at=datetime.now(),
            entry_underlying=spot,
            net_debit=net_debit,
            target_pct=proposal.target_pct,
            stop_pct=proposal.stop_pct,
            entry_costs=result.total_costs,
            meta=dict(proposal.meta, rationale=proposal.rationale),
        )

        self.positions.append(position)
        self.ledger.record_open(position)
        self._persist()
        log.info(
            "OPENED %s | net %s %.0f | costs %.0f",
            position.label(),
            "debit" if net_debit > 0 else "credit",
            abs(net_debit),
            result.total_costs,
        )
        return position

    def close_position(
        self, position: Position, result: ExecutionResult, reason: str
    ) -> Position:
        """Settle a position against its exit fills."""
        exit_prices = {
            (fill.leg.strike, fill.leg.option_type.value): fill.price
            for fill in result.fills
        }

        gross = sum(
            leg.side.sign * (exit_prices.get((leg.strike, leg.option_type.value), 0.0) - leg.entry_price)
            * leg.quantity
            for leg in position.legs
        )

        position.legs = [
            type(leg)(
                underlying=leg.underlying,
                expiry=leg.expiry,
                strike=leg.strike,
                option_type=leg.option_type,
                side=leg.side,
                lots=leg.lots,
                lot_size=leg.lot_size,
                entry_price=leg.entry_price,
                exit_price=exit_prices.get((leg.strike, leg.option_type.value), 0.0),
            )
            for leg in position.legs
        ]

        position.exit_costs = result.total_costs
        position.realized_pnl = gross - position.entry_costs - position.exit_costs
        position.status = PositionStatus.CLOSED
        position.closed_at = datetime.now()
        position.exit_reason = reason

        self.positions = [p for p in self.positions if p.id != position.id]
        self.ledger.record_close(position)
        self._persist()
        log.info(
            "CLOSED %s | %s | net P&L %+.0f",
            position.label(),
            reason,
            position.realized_pnl,
        )
        return position

    def _persist(self) -> None:
        self.ledger.save_positions(self.open_positions)

    # ---- exposure ------------------------------------------------------

    def deployed_capital(self) -> float:
        """Premium paid plus margin blocked across the open book."""
        total = 0.0
        for position in self.open_positions:
            total += max(0.0, position.net_debit)
            total += estimate_margin(position.legs)
        return total

    def unrealized_pnl(self, chains: dict[str, OptionChain]) -> float:
        """Mark-to-market across the book, for chains that are available."""
        total = 0.0
        for position in self.open_positions:
            chain = chains.get(self._chain_key(position))
            if chain is None:
                continue
            marks = {}
            for leg in position.legs:
                quote = chain.get(leg.strike, leg.option_type)
                if quote is not None:
                    marks[(leg.strike, leg.option_type.value)] = quote.mid
            total += position.unrealized_pnl(marks)
        return total

    @staticmethod
    def _chain_key(position: Position) -> str:
        return f"{position.underlying}:{position.expiry.isoformat()}"

    def realized_pnl_today(self, today: date | None = None) -> float:
        today = today or date.today()
        return sum(
            p.realized_pnl
            for p in self.ledger.closed_positions()
            if p.closed_at and p.closed_at.date() == today
        )

    def realized_pnl_total(self) -> float:
        return sum(p.realized_pnl for p in self.ledger.closed_positions())

    def stats(self) -> dict:
        closed = self.ledger.closed_positions()
        wins = [p for p in closed if p.realized_pnl > 0]
        losses = [p for p in closed if p.realized_pnl <= 0]
        total = sum(p.realized_pnl for p in closed)
        return {
            "open": len(self.open_positions),
            "closed": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": (100.0 * len(wins) / len(closed)) if closed else 0.0,
            "realized_pnl": total,
            "avg_win": (sum(p.realized_pnl for p in wins) / len(wins)) if wins else 0.0,
            "avg_loss": (sum(p.realized_pnl for p in losses) / len(losses)) if losses else 0.0,
            "deployed": self.deployed_capital(),
        }
