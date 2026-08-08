"""Shared fill-price model.

Strategies and the broker must agree on what a leg will cost, otherwise a
proposal advertises a Rs 200 debit at mid and fills at Rs 215 crossing the
spread, and every max-loss and position-size number computed upstream is wrong.
Both sides call into here.
"""

from __future__ import annotations

from .models import OptionQuote, Side

TICK_SIZE = 0.05
"""NSE quotes options in 5-paise ticks."""


def round_to_tick(price: float) -> float:
    return max(TICK_SIZE, round(price / TICK_SIZE) * TICK_SIZE)


def fill_price(
    quote: OptionQuote,
    side: Side,
    fill_model: str = "cross",
    slippage_pct: float = 0.0,
    allow_one_sided: bool = False,
) -> float | None:
    """Expected fill price for one leg, or None when the quote is unusable.

    `cross` pays the ask and hits the bid, which is what a market order does.
    `mid` assumes a limit order rests and gets filled at the midpoint - optimistic,
    and only realistic on the most liquid ATM strikes.
    """
    two_sided = quote.bid > 0 and quote.ask > 0

    if two_sided:
        if fill_model == "mid":
            base = quote.mid
        else:
            base = quote.ask if side is Side.BUY else quote.bid
    else:
        if not allow_one_sided or quote.last <= 0:
            return None
        base = quote.last

    if base <= 0:
        return None

    slippage = slippage_pct / 100.0
    adjusted = base * (1.0 + slippage) if side is Side.BUY else base * (1.0 - slippage)
    return round_to_tick(adjusted)
