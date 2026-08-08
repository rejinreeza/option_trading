"""Broker abstraction.

Every broker-specific detail lives behind this interface so the engine, the
strategies, and the risk manager never import a broker SDK. Adding Zerodha Kite
or Angel One SmartAPI later means implementing this class and nothing else.

The unit of execution is a `Leg`, not an order object, because option strategies
are inherently multi-leg and the engine needs all-or-nothing semantics: a
straddle with only the call filled is not a straddle, it is a naked directional
bet. `execute_legs` is therefore the primary entry point and is responsible for
unwinding partial fills.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..data.chain import OptionChain
from ..models import Fill, Leg


class BrokerError(RuntimeError):
    pass


class InsufficientLiquidityError(BrokerError):
    """Raised when a leg has no usable quote to fill against."""


@dataclass
class ExecutionResult:
    fills: list[Fill]
    ok: bool
    message: str = ""

    @property
    def total_costs(self) -> float:
        return sum(f.costs for f in self.fills)

    @property
    def net_cash_flow(self) -> float:
        """Negative = money out. Includes charges."""
        premium = sum(-f.leg.side.sign * f.price * f.quantity for f in self.fills)
        return premium - self.total_costs


class Broker(ABC):
    """Interface every broker adapter implements."""

    name: str = "broker"

    @abstractmethod
    def execute_legs(
        self,
        legs: list[Leg],
        chain: OptionChain,
        opening: bool = True,
    ) -> ExecutionResult:
        """Fill all legs atomically, or none of them.

        `opening` distinguishes entry from exit so an adapter can prioritise
        closing orders (an exit must go through even on a wide market; an entry
        can simply be declined).
        """

    @abstractmethod
    def available_funds(self) -> float:
        """Cash available for new positions."""

    @abstractmethod
    def is_connected(self) -> bool:
        ...

    def sync_from_portfolio(self, realized_pnl: float, open_positions: list) -> None:
        """Rebuild internal cash state from the persisted book after a restart.

        A no-op for real brokers, which query the actual account. Simulated
        brokers hold their balance in memory and must reconstruct it, or a
        restart would reset the account to full capital while positions are
        still open, and the engine would over-allocate.
        """

    def describe(self) -> str:
        return self.name
