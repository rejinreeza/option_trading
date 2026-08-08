"""OptionChain container plus the strike-selection helpers strategies rely on."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime

from ..analytics.greeks import compute_greeks, implied_vol, year_fraction
from ..models import OptionQuote, OptionType
from ..pricing import TICK_SIZE


@dataclass
class OptionChain:
    """One underlying, one expiry, all strikes."""

    underlying: str
    underlying_value: float
    expiry: date
    timestamp: datetime
    lot_size: int
    quotes: dict[tuple[float, str], OptionQuote] = field(default_factory=dict)
    is_index: bool = True
    _forward: float | None = field(default=None, repr=False, compare=False)

    # ---- basic access -------------------------------------------------

    @property
    def strikes(self) -> list[float]:
        return sorted({strike for strike, _ in self.quotes})

    def get(self, strike: float, option_type: OptionType) -> OptionQuote | None:
        return self.quotes.get((strike, option_type.value))

    def pair(self, strike: float) -> tuple[OptionQuote | None, OptionQuote | None]:
        """(call, put) at a strike."""
        return self.get(strike, OptionType.CALL), self.get(strike, OptionType.PUT)

    def __len__(self) -> int:
        return len(self.quotes)

    # ---- strike geometry ----------------------------------------------

    @property
    def strike_step(self) -> float:
        """Modal gap between adjacent strikes.

        The mode rather than the min: chains often thicken near the money
        (NIFTY lists 50-point strikes far out but 50/100 mixes near ATM), and a
        single irregular gap should not define the grid.
        """
        strikes = self.strikes
        if len(strikes) < 2:
            return 0.0
        gaps = Counter(
            round(b - a, 4) for a, b in zip(strikes, strikes[1:]) if b > a
        )
        return gaps.most_common(1)[0][0] if gaps else 0.0

    def nearest_strike(self, target: float) -> float | None:
        strikes = self.strikes
        if not strikes:
            return None
        return min(strikes, key=lambda s: abs(s - target))

    @property
    def atm_strike(self) -> float | None:
        """Strike closest to spot."""
        return self.nearest_strike(self.underlying_value)

    def offset_strike(self, base: float, steps: int) -> float | None:
        """Strike `steps` positions away from `base` in the listed strike ladder.

        Walks the actual ladder rather than doing base + steps * step_size, so
        gaps in the chain do not produce a strike that is not listed.
        """
        strikes = self.strikes
        if base not in strikes:
            base = self.nearest_strike(base)
            if base is None:
                return None
        index = strikes.index(base) + steps
        if index < 0 or index >= len(strikes):
            return None
        return strikes[index]

    def strikes_within(self, pct: float) -> list[float]:
        """Strikes within `pct` percent of spot."""
        band = self.underlying_value * pct / 100.0
        return [s for s in self.strikes if abs(s - self.underlying_value) <= band]

    # ---- volatility ----------------------------------------------------

    @property
    def days_to_expiry(self) -> int:
        return (self.expiry - date.today()).days

    def time_to_expiry(self, now: datetime | None = None) -> float:
        return year_fraction(self.expiry, now or self.timestamp)

    def forward_price(self, risk_free_rate: float = 0.065) -> float | None:
        """Forward price implied by put-call parity: F = K + (C - P) * e^(rT).

        Index options are priced off the futures, not spot, and the two differ
        by a basis that is often larger than it looks (NIFTY commonly trades a
        10-20 point discount to spot near expiry, from the dividend stream).

        Feeding spot into Black-Scholes pushes that basis into the volatility
        term, which shows up as a spurious call/put IV gap at the same strike -
        calls look cheap and puts look expensive, or the reverse. Using the
        parity forward removes it, so ATM call and put IV agree as they should.

        Taken as the median over the three strikes nearest the money, since any
        single strike's forward is only as good as its two quotes.
        """
        if self._forward is not None:
            return self._forward

        t = self.time_to_expiry()
        discount = math.exp(risk_free_rate * t)
        candidates: list[float] = []

        for strike in sorted(self.strikes, key=lambda s: abs(s - self.underlying_value))[:3]:
            call, put = self.pair(strike)
            if call is None or put is None:
                continue
            if call.mid <= 0 or put.mid <= 0:
                continue
            candidates.append(strike + (call.mid - put.mid) * discount)

        if not candidates:
            return None

        candidates.sort()
        self._forward = candidates[len(candidates) // 2]
        return self._forward

    def _pricing_spot(self, risk_free_rate: float) -> float:
        """Spot-equivalent input for Black-Scholes.

        Passing F * e^(-rT) as the spot with zero dividend yield turns the
        Black-Scholes formula into Black-76, which is the correct model for
        options on a forward. Falls back to raw spot if parity is unusable.
        """
        forward = self.forward_price(risk_free_rate)
        if forward is None or forward <= 0:
            return self.underlying_value
        return forward * math.exp(-risk_free_rate * self.time_to_expiry())

    def solve_iv(self, quote: OptionQuote, risk_free_rate: float = 0.065) -> float | None:
        """Implied vol from the quote's mid price, falling back to NSE's field.

        NSE reports impliedVolatility = 0 on many strikes, so its value is only
        trusted when our own solve fails and NSE's number is non-zero.
        """
        t = self.time_to_expiry()
        iv = implied_vol(
            market_price=quote.mid,
            spot=self._pricing_spot(risk_free_rate),
            strike=quote.strike,
            t=t,
            option_type=quote.option_type,
            r=risk_free_rate,
        )
        if iv is not None:
            return iv
        return quote.iv_nse / 100.0 if quote.iv_nse > 0 else None

    def atm_iv(self, risk_free_rate: float = 0.065) -> float | None:
        """Average of ATM call and put IV - the headline volatility number.

        Averaging both rights cancels most of the put-call skew and the small
        forward-price error from using spot instead of the futures price.
        """
        strike = self.atm_strike
        if strike is None:
            return None
        call, put = self.pair(strike)
        ivs = [
            iv
            for quote in (call, put)
            if quote is not None and (iv := self.solve_iv(quote, risk_free_rate)) is not None
        ]
        return sum(ivs) / len(ivs) if ivs else None

    def greeks_for(self, quote: OptionQuote, risk_free_rate: float = 0.065):
        """Greeks for a quote using its own solved IV."""
        iv = self.solve_iv(quote, risk_free_rate)
        if iv is None:
            return None
        return compute_greeks(
            spot=self._pricing_spot(risk_free_rate),
            strike=quote.strike,
            t=self.time_to_expiry(),
            vol=iv,
            option_type=quote.option_type,
            r=risk_free_rate,
        )

    def strike_by_delta(
        self,
        target_delta: float,
        option_type: OptionType,
        risk_free_rate: float = 0.065,
    ) -> float | None:
        """Strike whose delta is closest to `target_delta` (absolute value).

        Delta-based selection is what makes strangles and condors comparable
        across underlyings - a 0.20-delta strike carries the same probability
        of finishing ITM whether the underlying is NIFTY or a Rs 300 stock.
        """
        target = abs(target_delta)
        best: tuple[float, float] | None = None
        for strike in self.strikes:
            quote = self.get(strike, option_type)
            if quote is None or quote.mid <= 0:
                continue
            greeks = self.greeks_for(quote, risk_free_rate)
            if greeks is None:
                continue
            distance = abs(abs(greeks.delta) - target)
            if best is None or distance < best[1]:
                best = (strike, distance)
        return best[0] if best else None

    # ---- liquidity -----------------------------------------------------

    def is_tradable(
        self,
        quote: OptionQuote | None,
        max_spread_pct: float,
        min_open_interest: int,
        min_volume: int,
        min_premium: float,
        max_spread_ticks: float = 0.0,
    ) -> bool:
        if quote is None:
            return False
        if quote.mid < min_premium:
            return False
        return quote.is_liquid(
            max_spread_pct,
            min_open_interest,
            min_volume,
            max_spread_abs=max_spread_ticks * TICK_SIZE,
        )

    def total_open_interest(self) -> tuple[int, int]:
        """(call OI, put OI) across the chain."""
        call_oi = sum(q.open_interest for q in self.quotes.values() if q.option_type is OptionType.CALL)
        put_oi = sum(q.open_interest for q in self.quotes.values() if q.option_type is OptionType.PUT)
        return call_oi, put_oi

    def pcr(self) -> float | None:
        """Put-call ratio by open interest. A rough sentiment gauge."""
        call_oi, put_oi = self.total_open_interest()
        return put_oi / call_oi if call_oi > 0 else None

    def max_pain(self) -> float | None:
        """Strike where total option-writer payout is smallest.

        Computed over strikes that have quotes on both sides; a common (if
        loosely evidenced) reference for where price gravitates into expiry.
        """
        strikes = self.strikes
        if not strikes:
            return None

        best: tuple[float, float] | None = None
        for candidate in strikes:
            pain = 0.0
            for strike in strikes:
                call, put = self.pair(strike)
                if call is not None and candidate > strike:
                    pain += (candidate - strike) * call.open_interest
                if put is not None and candidate < strike:
                    pain += (strike - candidate) * put.open_interest
            if best is None or pain < best[1]:
                best = (candidate, pain)
        return best[0] if best else None
