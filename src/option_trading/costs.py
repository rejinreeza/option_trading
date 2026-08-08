"""Indian option trading cost model.

Rates as of FY2025-26 for NSE F&O options. These are the dominant charges;
they matter a lot for straddles because you pay them on every leg, twice.
Adjust the constants if your broker differs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Side

STT_SELL_RATE = 0.001
"""Securities Transaction Tax: 0.1% of premium turnover, sell side only."""

EXCHANGE_TXN_RATE = 0.0003503
"""NSE transaction charge: ~0.03503% of premium turnover, both sides."""

SEBI_TURNOVER_RATE = 0.000001
"""SEBI charges: Rs 10 per crore of premium turnover."""

STAMP_DUTY_RATE = 0.00003
"""Stamp duty: 0.003% of premium turnover, buy side only."""

GST_RATE = 0.18
"""GST: 18% on (brokerage + exchange transaction + SEBI charges)."""


@dataclass(frozen=True)
class CostBreakdown:
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float

    @property
    def total(self) -> float:
        return self.brokerage + self.stt + self.exchange + self.sebi + self.stamp + self.gst

    def __str__(self) -> str:
        return (
            f"brokerage={self.brokerage:.2f} stt={self.stt:.2f} exch={self.exchange:.2f} "
            f"sebi={self.sebi:.2f} stamp={self.stamp:.2f} gst={self.gst:.2f} "
            f"total={self.total:.2f}"
        )


def leg_costs(
    price: float,
    quantity: int,
    side: Side,
    brokerage_per_order: float = 20.0,
) -> CostBreakdown:
    """Charges for executing one option leg at `price` for `quantity` units."""
    turnover = abs(price) * abs(quantity)

    brokerage = brokerage_per_order
    stt = STT_SELL_RATE * turnover if side is Side.SELL else 0.0
    exchange = EXCHANGE_TXN_RATE * turnover
    sebi = SEBI_TURNOVER_RATE * turnover
    stamp = STAMP_DUTY_RATE * turnover if side is Side.BUY else 0.0
    gst = GST_RATE * (brokerage + exchange + sebi)

    return CostBreakdown(
        brokerage=brokerage, stt=stt, exchange=exchange, sebi=sebi, stamp=stamp, gst=gst
    )


def round_trip_costs(
    entry_price: float,
    exit_price: float,
    quantity: int,
    side: Side,
    brokerage_per_order: float = 20.0,
) -> float:
    """Total charges for opening and closing one leg."""
    entry = leg_costs(entry_price, quantity, side, brokerage_per_order)
    exit_ = leg_costs(exit_price, quantity, side.opposite, brokerage_per_order)
    return entry.total + exit_.total
