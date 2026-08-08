"""Black-Scholes pricing, greeks, and an implied-volatility solver.

NSE publishes an `impliedVolatility` field in the option chain but returns 0 for
many strikes (deep ITM, illiquid, or freshly listed). We therefore solve for IV
ourselves from the traded/mid price and only fall back to NSE's number when our
solver cannot bracket a root.

Indian index options are European, so plain Black-Scholes is the right model.
Stock options on NSE are also European since 2011.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

from ..models import OptionType

TRADING_DAYS_PER_YEAR = 365.0
MIN_VOL = 1e-4
MAX_VOL = 5.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def year_fraction(expiry: date, now: datetime | None = None) -> float:
    """Time to expiry in years.

    Expiry is at 15:30 IST on the expiry date. We floor at a few minutes so a
    contract in its final moments does not produce a divide-by-zero.
    """
    now = now or datetime.now()
    expiry_dt = datetime.combine(expiry, datetime.min.time()).replace(hour=15, minute=30)
    seconds = (expiry_dt - now).total_seconds()
    return max(seconds / (TRADING_DAYS_PER_YEAR * 24 * 3600), 1e-6)


def _d1_d2(spot: float, strike: float, t: float, vol: float, r: float, q: float):
    vol_sqrt_t = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * vol * vol) * t) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def intrinsic_value(spot: float, strike: float, option_type: OptionType) -> float:
    if option_type is OptionType.CALL:
        return max(0.0, spot - strike)
    return max(0.0, strike - spot)


def bs_price(
    spot: float,
    strike: float,
    t: float,
    vol: float,
    option_type: OptionType,
    r: float = 0.065,
    q: float = 0.0,
) -> float:
    """Black-Scholes(-Merton) price of a European option."""
    if t <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return intrinsic_value(spot, strike, option_type)

    d1, d2 = _d1_d2(spot, strike, t, vol, r, q)
    disc_r = math.exp(-r * t)
    disc_q = math.exp(-q * t)

    if option_type is OptionType.CALL:
        return spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
    return strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)


@dataclass(frozen=True)
class Greeks:
    price: float
    iv: float
    delta: float
    gamma: float
    theta: float
    """Per calendar day."""
    vega: float
    """Per 1 percentage point of volatility."""
    rho: float
    """Per 1 percentage point of rate."""

    def __str__(self) -> str:
        return (
            f"iv={self.iv * 100:.1f}% delta={self.delta:+.3f} gamma={self.gamma:.5f} "
            f"theta={self.theta:+.2f}/day vega={self.vega:.2f}"
        )


def compute_greeks(
    spot: float,
    strike: float,
    t: float,
    vol: float,
    option_type: OptionType,
    r: float = 0.065,
    q: float = 0.0,
) -> Greeks:
    """Full greek set. `vol` is annualised (0.15 == 15%)."""
    price = bs_price(spot, strike, t, vol, option_type, r, q)

    if t <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        # At/after expiry greeks collapse to the payoff's slope.
        itm = intrinsic_value(spot, strike, option_type) > 0
        delta = (1.0 if option_type is OptionType.CALL else -1.0) if itm else 0.0
        return Greeks(price=price, iv=vol, delta=delta, gamma=0.0, theta=0.0, vega=0.0, rho=0.0)

    d1, d2 = _d1_d2(spot, strike, t, vol, r, q)
    disc_r = math.exp(-r * t)
    disc_q = math.exp(-q * t)
    pdf_d1 = _norm_pdf(d1)
    sqrt_t = math.sqrt(t)

    gamma = disc_q * pdf_d1 / (spot * vol * sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t / 100.0

    common_theta = -(spot * disc_q * pdf_d1 * vol) / (2.0 * sqrt_t)
    if option_type is OptionType.CALL:
        delta = disc_q * _norm_cdf(d1)
        theta = (
            common_theta
            - r * strike * disc_r * _norm_cdf(d2)
            + q * spot * disc_q * _norm_cdf(d1)
        )
        rho = strike * t * disc_r * _norm_cdf(d2) / 100.0
    else:
        delta = -disc_q * _norm_cdf(-d1)
        theta = (
            common_theta
            + r * strike * disc_r * _norm_cdf(-d2)
            - q * spot * disc_q * _norm_cdf(-d1)
        )
        rho = -strike * t * disc_r * _norm_cdf(-d2) / 100.0

    return Greeks(
        price=price,
        iv=vol,
        delta=delta,
        gamma=gamma,
        theta=theta / TRADING_DAYS_PER_YEAR,
        vega=vega,
        rho=rho,
    )


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    t: float,
    option_type: OptionType,
    r: float = 0.065,
    q: float = 0.0,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> float | None:
    """Solve Black-Scholes for volatility by bisection.

    Bisection rather than Newton-Raphson: vega collapses toward zero for deep
    ITM/OTM strikes, where Newton diverges. Bisection is slower but always
    converges when a root is bracketed.

    Returns None when the price is outside the no-arbitrage band, which happens
    with stale quotes on illiquid strikes.
    """
    if market_price <= 0 or spot <= 0 or strike <= 0 or t <= 0:
        return None

    # A price at or below intrinsic implies zero (or negative) time value.
    intrinsic = intrinsic_value(spot * math.exp(-q * t), strike * math.exp(-r * t), option_type)
    if market_price < intrinsic - tolerance:
        return None

    low, high = MIN_VOL, MAX_VOL
    price_low = bs_price(spot, strike, t, low, option_type, r, q)
    price_high = bs_price(spot, strike, t, high, option_type, r, q)

    if market_price <= price_low:
        return MIN_VOL
    if market_price >= price_high:
        return None  # Beyond what 500% vol can explain - treat as a bad quote.

    for _ in range(max_iterations):
        mid = 0.5 * (low + high)
        price_mid = bs_price(spot, strike, t, mid, option_type, r, q)
        if abs(price_mid - market_price) < tolerance or (high - low) < tolerance:
            return mid
        if price_mid < market_price:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)
