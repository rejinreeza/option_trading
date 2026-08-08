"""Synthetic option chains, so tests never depend on live NSE data."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import pytest

from option_trading.analytics.greeks import bs_price, year_fraction
from option_trading.data.chain import OptionChain
from option_trading.models import OptionQuote, OptionType
from option_trading.pricing import round_to_tick

RISK_FREE = 0.065


def make_chain(
    underlying: str = "TEST",
    spot: float = 20_000.0,
    step: float = 50.0,
    n_strikes: int = 21,
    vol: float = 0.15,
    dte: int = 7,
    lot_size: int = 50,
    spread_pct: float = 1.0,
    open_interest: int = 5_000,
    volume: int = 1_000,
    basis: float = 0.0,
    skew: float = 0.0,
) -> OptionChain:
    """Build an arbitrage-free chain priced off a known vol and forward.

    Because every quote comes from Black-Scholes at `vol`, solving for implied
    vol must recover `vol` - which is what makes the analytics testable.

    `skew` adds a volatility smile: each strike is priced at
    `vol + skew * |moneyness|`, so options away from the money carry a higher
    IV than ATM ones, as they do in a real chain. Anything measuring edge
    against a single ATM vol scores zero on a flat chain by construction, so
    tests that need a structure to have real edge need a smile to find it in.
    """
    now = datetime.now()
    expiry = date.today() + timedelta(days=dte)
    t = year_fraction(expiry, now)

    forward = spot + basis
    pricing_spot = forward * math.exp(-RISK_FREE * t)

    atm = round(spot / step) * step
    strikes = [atm + (i - n_strikes // 2) * step for i in range(n_strikes)]

    quotes: dict[tuple[float, str], OptionQuote] = {}
    for strike in strikes:
        strike_vol = vol + skew * abs(strike / forward - 1.0)
        for option_type in (OptionType.CALL, OptionType.PUT):
            mid = bs_price(pricing_spot, strike, t, strike_vol, option_type, r=RISK_FREE)
            if mid < 0.10:
                continue
            half = mid * spread_pct / 200.0
            bid = round_to_tick(max(0.05, mid - half))
            ask = round_to_tick(mid + half)
            quotes[(strike, option_type.value)] = OptionQuote(
                underlying=underlying,
                expiry=expiry,
                strike=strike,
                option_type=option_type,
                last=round_to_tick(mid),
                bid=bid,
                ask=ask,
                bid_qty=100,
                ask_qty=100,
                open_interest=open_interest,
                oi_change=0,
                volume=volume,
                iv_nse=0.0,
                underlying_value=spot,
                timestamp=now,
            )

    return OptionChain(
        underlying=underlying,
        underlying_value=spot,
        expiry=expiry,
        timestamp=now,
        lot_size=lot_size,
        quotes=quotes,
        is_index=True,
    )


@pytest.fixture
def chain() -> OptionChain:
    return make_chain()


@pytest.fixture
def chain_factory():
    return make_chain
