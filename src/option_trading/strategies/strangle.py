"""Strangles: OTM call + OTM put, selected by delta.

Same volatility exposure as a straddle but cheaper and wider. Strikes are chosen
by delta rather than by a fixed strike offset, because 0.25 delta means the same
probability of finishing in the money on NIFTY, on BANKNIFTY, and on a Rs 300
stock, whereas "three strikes out" does not.
"""

from __future__ import annotations

from ..models import OptionType, Proposal, Side
from .base import Strategy, StrategyContext, annotate_payoff


class _StrangleBase(Strategy):
    side: Side = Side.BUY

    def build(self, ctx: StrategyContext) -> Proposal | None:
        target_delta = self.param("target_delta")

        call_strike = ctx.chain.strike_by_delta(
            target_delta, OptionType.CALL, ctx.risk_free_rate
        )
        put_strike = ctx.chain.strike_by_delta(
            target_delta, OptionType.PUT, ctx.risk_free_rate
        )
        if call_strike is None or put_strike is None:
            return None
        if call_strike <= put_strike:
            # Degenerate selection - the two legs must straddle the spot.
            return None

        call = self.quote_for(ctx, call_strike, OptionType.CALL)
        put = self.quote_for(ctx, put_strike, OptionType.PUT)
        if call is None or put is None:
            return None

        legs = []
        for quote in (call, put):
            leg = self.make_leg(ctx, quote, self.side)
            if leg is None:
                return None
            legs.append(leg)

        premium = sum(leg.entry_price for leg in legs)
        expected = ctx.expected_move()
        if expected is None or expected <= 0:
            return None

        # Distance from spot to the nearer breakeven, in expected-move units.
        upper_be = call_strike + premium
        lower_be = put_strike - premium
        nearest_be = min(upper_be - ctx.spot, ctx.spot - lower_be)
        be_ratio = nearest_be / expected

        if not self.accept(be_ratio):
            return None

        verb = "Buy" if self.side is Side.BUY else "Sell"
        proposal = Proposal(
            strategy=self.name,
            underlying=ctx.chain.underlying,
            expiry=ctx.chain.expiry,
            legs=legs,
            rationale=(
                f"{verb} {put_strike:g}P / {call_strike:g}C strangle "
                f"({target_delta:.2f}d) for {premium:.2f} pts; breakevens "
                f"{lower_be:.0f}-{upper_be:.0f} = {be_ratio:.2f}x expected move, "
                f"IV {ctx.atm_iv * 100:.1f}%"
            ),
            target_pct=self.param("target_pct"),
            stop_pct=self.param("stop_pct"),
            meta={
                "call_strike": call_strike,
                "put_strike": put_strike,
                "premium_points": premium,
                "expected_move": expected,
                "breakeven_ratio": be_ratio,
                "iv": ctx.atm_iv,
                "iv_rank": ctx.iv_rank,
            },
        )
        return annotate_payoff(proposal, ctx.spot)

    def accept(self, breakeven_ratio: float) -> bool:
        raise NotImplementedError


class LongStrangle(_StrangleBase):
    name = "long_strangle"
    description = "Buy OTM call + OTM put. Cheaper than a straddle, needs a bigger move."
    side = Side.BUY

    default_params = {
        "target_delta": 0.25,
        "max_iv_rank": 30.0,
        "max_iv_abs": 20.0,
        "min_dte": 5,
        "max_dte": 45,
        "exit_dte": 2,
        "target_pct": 60.0,
        "stop_pct": 40.0,
        # Breakeven must sit inside this many expected moves to be reachable.
        "max_breakeven_ratio": 1.5,
    }

    def accept(self, breakeven_ratio: float) -> bool:
        return breakeven_ratio <= self.param("max_breakeven_ratio")


class ShortStrangle(_StrangleBase):
    name = "short_strangle"
    description = "Sell OTM call + OTM put. Collects premium; loss is unbounded."
    side = Side.SELL

    default_params = {
        "target_delta": 0.20,
        "min_iv_rank": 65.0,
        "min_slope": -1.0,
        "min_iv_abs": 28.0,
        "min_dte": 3,
        "max_dte": 30,
        "exit_dte": 1,
        "target_pct": 40.0,
        "stop_pct": 100.0,
        # Breakevens must sit at least this far out, so a normal move is survivable.
        "min_breakeven_ratio": 1.25,
    }

    def accept(self, breakeven_ratio: float) -> bool:
        return breakeven_ratio >= self.param("min_breakeven_ratio")
