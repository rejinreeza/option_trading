"""Core domain models shared across data, strategy, and execution layers."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum


class OptionType(str, Enum):
    CALL = "CE"
    PUT = "PE"

    @property
    def other(self) -> "OptionType":
        return OptionType.PUT if self is OptionType.CALL else OptionType.CALL


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        """+1 for long, -1 for short. Multiply into premium to get cash flow."""
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class PositionStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class OptionQuote:
    """A single strike/expiry/right snapshot from the option chain."""

    underlying: str
    expiry: date
    strike: float
    option_type: OptionType
    last: float
    bid: float
    ask: float
    bid_qty: int
    ask_qty: int
    open_interest: int
    oi_change: int
    volume: int
    iv_nse: float
    underlying_value: float
    timestamp: datetime

    @property
    def mid(self) -> float:
        """Mid price, falling back to last traded when a side is missing."""
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2.0
        return self.last

    @property
    def spread(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return self.ask - self.bid
        return float("inf")

    @property
    def spread_pct(self) -> float:
        """Bid-ask spread as a percentage of mid. inf when not two-sided."""
        m = self.mid
        if m <= 0 or self.spread == float("inf"):
            return float("inf")
        return 100.0 * self.spread / m

    @property
    def moneyness(self) -> float:
        """Strike / spot. >1 means strike above spot."""
        if self.underlying_value <= 0:
            return float("nan")
        return self.strike / self.underlying_value

    def is_liquid(
        self,
        max_spread_pct: float,
        min_oi: int,
        min_volume: int,
        max_spread_abs: float = 0.0,
    ) -> bool:
        """Tradability check.

        `max_spread_abs` is an escape hatch for cheap options, where percentage
        spread stops being meaningful: a single 5-paise tick on a 15-paise
        option is the tightest market that can exist, yet scores 33%. Without
        this, every far-OTM protective wing looks illiquid.
        """
        if self.bid <= 0 or self.ask <= 0 or self.mid <= 0:
            return False
        spread_ok = self.spread_pct <= max_spread_pct or (
            max_spread_abs > 0 and self.spread <= max_spread_abs
        )
        return spread_ok and self.open_interest >= min_oi and self.volume >= min_volume

    @property
    def key(self) -> tuple[float, str]:
        return (self.strike, self.option_type.value)

    def label(self) -> str:
        return f"{self.underlying} {self.expiry:%d%b%y} {self.strike:g} {self.option_type.value}"


@dataclass(frozen=True)
class Leg:
    """One leg of a multi-leg option position."""

    underlying: str
    expiry: date
    strike: float
    option_type: OptionType
    side: Side
    lots: int
    lot_size: int
    entry_price: float = 0.0
    exit_price: float = 0.0

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def entry_cash_flow(self) -> float:
        """Negative when buying (premium paid), positive when selling."""
        return -self.side.sign * self.entry_price * self.quantity

    def payoff_at(self, spot: float) -> float:
        """Intrinsic value of this leg at expiry for a given spot, net of entry premium."""
        if self.option_type is OptionType.CALL:
            intrinsic = max(0.0, spot - self.strike)
        else:
            intrinsic = max(0.0, self.strike - spot)
        return self.side.sign * (intrinsic - self.entry_price) * self.quantity

    def value_at(self, price: float) -> float:
        """Signed mark-to-market value of the leg at a given option price."""
        return self.side.sign * price * self.quantity

    def label(self) -> str:
        return (
            f"{self.side.value} {self.lots}x {self.underlying} "
            f"{self.expiry:%d%b%y} {self.strike:g} {self.option_type.value}"
        )


@dataclass
class Proposal:
    """A strategy's suggested trade, before risk checks and execution."""

    strategy: str
    underlying: str
    expiry: date
    legs: list[Leg]
    rationale: str
    max_profit: float | None = None
    max_loss: float | None = None
    breakevens: list[float] = field(default_factory=list)
    target_pct: float = 50.0
    stop_pct: float = 50.0
    meta: dict = field(default_factory=dict)

    @property
    def net_debit(self) -> float:
        """Positive = net premium paid, negative = net premium received."""
        return sum(leg.side.sign * leg.entry_price * leg.quantity for leg in self.legs)

    @property
    def is_debit(self) -> bool:
        return self.net_debit > 0

    def payoff_at(self, spot: float) -> float:
        return sum(leg.payoff_at(spot) for leg in self.legs)

    def label(self) -> str:
        return f"{self.strategy} {self.underlying} {self.expiry:%d%b%y}"


@dataclass
class Position:
    """An executed multi-leg position tracked by the portfolio."""

    strategy: str
    underlying: str
    expiry: date
    legs: list[Leg]
    opened_at: datetime
    entry_underlying: float
    net_debit: float
    target_pct: float = 50.0
    stop_pct: float = 50.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: PositionStatus = PositionStatus.OPEN
    closed_at: datetime | None = None
    exit_reason: str = ""
    realized_pnl: float = 0.0
    entry_costs: float = 0.0
    exit_costs: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def is_debit(self) -> bool:
        return self.net_debit > 0

    @property
    def risk_basis(self) -> float:
        """Absolute premium at stake, used to scale target/stop percentages."""
        return abs(self.net_debit) or 1.0

    def unrealized_pnl(self, prices: dict[tuple[float, str], float]) -> float:
        """Mark-to-market P&L given current per-leg prices keyed by (strike, right)."""
        pnl = 0.0
        for leg in self.legs:
            price = prices.get((leg.strike, leg.option_type.value))
            if price is None:
                continue
            pnl += leg.side.sign * (price - leg.entry_price) * leg.quantity
        return pnl

    def total_pnl(self, prices: dict[tuple[float, str], float]) -> float:
        return self.unrealized_pnl(prices) - self.entry_costs

    def days_to_expiry(self, ref: date | None = None) -> int:
        return (self.expiry - (ref or date.today())).days

    def label(self) -> str:
        return f"[{self.id}] {self.strategy} {self.underlying} {self.expiry:%d%b%y}"


@dataclass
class Fill:
    """Result of executing one leg."""

    leg: Leg
    price: float
    quantity: int
    costs: float
    timestamp: datetime
    order_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
