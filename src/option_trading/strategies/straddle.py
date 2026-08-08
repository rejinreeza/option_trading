"""Straddles: same strike, both rights, pure volatility exposure.

A long straddle wins when the underlying moves further than the combined
premium, in either direction. A short straddle wins when it does not. Neither
expresses a directional view, which is why they are driven by the volatility
regime rather than by price signals.

Strategies always propose one lot. Position sizing belongs to the risk manager,
which is the only component that knows the account's capital and exposure.
"""

from __future__ import annotations

from ..models import OptionType, Proposal, Side
from .base import Strategy, StrategyContext, annotate_payoff


class LongStraddle(Strategy):
    name = "long_straddle"
    description = "Buy ATM call + ATM put. Profits from a large move either way."

    default_params = {
        # Buy volatility only when it is cheap relative to its own history.
        "max_iv_rank": 35.0,
        # Fallback while IV history is still being collected.
        "max_iv_abs": 22.0,
        "min_dte": 3,
        "max_dte": 30,
        "exit_dte": 1,
        "target_pct": 50.0,
        "stop_pct": 35.0,
        # Debit as a multiple of the 1-sigma expected move. Fair value for an
        # ATM straddle is ~0.80; anything materially above that is the bid-ask
        # spread being paid away, so this is an execution-quality filter.
        "max_breakeven_ratio": 0.95,
    }

    def build(self, ctx: StrategyContext) -> Proposal | None:
        strike = ctx.chain.atm_strike
        call = self.quote_for(ctx, strike, OptionType.CALL)
        put = self.quote_for(ctx, strike, OptionType.PUT)
        if call is None or put is None:
            return None

        legs = []
        for quote in (call, put):
            leg = self.make_leg(ctx, quote, Side.BUY)
            if leg is None:
                return None
            legs.append(leg)

        debit_points = sum(leg.entry_price for leg in legs)
        expected = ctx.expected_move()
        if expected is None or expected <= 0:
            return None

        ratio = debit_points / expected
        if ratio > self.param("max_breakeven_ratio"):
            return None

        proposal = Proposal(
            strategy=self.name,
            underlying=ctx.chain.underlying,
            expiry=ctx.chain.expiry,
            legs=legs,
            rationale=(
                f"ATM {strike:g} straddle for {debit_points:.2f} pts "
                f"({ratio:.2f}x the {expected:.0f}pt expected move), "
                f"IV {ctx.atm_iv * 100:.1f}%"
                + (f", IV rank {ctx.iv_rank:.0f}" if ctx.iv_rank is not None else "")
            ),
            target_pct=self.param("target_pct"),
            stop_pct=self.param("stop_pct"),
            meta={
                "atm_strike": strike,
                "debit_points": debit_points,
                "expected_move": expected,
                "breakeven_ratio": ratio,
                "iv": ctx.atm_iv,
                "iv_rank": ctx.iv_rank,
            },
        )
        return annotate_payoff(proposal, ctx.spot)


class ShortStraddle(Strategy):
    name = "short_straddle"
    description = "Sell ATM call + ATM put. Collects premium; loss is unbounded."

    default_params = {
        # Sell volatility only when it is expensive.
        "min_iv_rank": 70.0,
        "min_slope": -1.0,
        "min_iv_abs": 30.0,
        "min_dte": 2,
        "max_dte": 21,
        "exit_dte": 1,
        # Take profit early and cut fast - the payoff is a small, capped gain
        # against an uncapped loss, so the stop is what makes it survivable.
        "target_pct": 30.0,
        "stop_pct": 75.0,
        "min_breakeven_ratio": 0.70,
    }

    def build(self, ctx: StrategyContext) -> Proposal | None:
        strike = ctx.chain.atm_strike
        call = self.quote_for(ctx, strike, OptionType.CALL)
        put = self.quote_for(ctx, strike, OptionType.PUT)
        if call is None or put is None:
            return None

        legs = []
        for quote in (call, put):
            leg = self.make_leg(ctx, quote, Side.SELL)
            if leg is None:
                return None
            legs.append(leg)

        credit_points = sum(leg.entry_price for leg in legs)
        expected = ctx.expected_move()
        if expected is None or expected <= 0:
            return None

        ratio = credit_points / expected
        if ratio < self.param("min_breakeven_ratio"):
            return None

        proposal = Proposal(
            strategy=self.name,
            underlying=ctx.chain.underlying,
            expiry=ctx.chain.expiry,
            legs=legs,
            rationale=(
                f"Sell ATM {strike:g} straddle for {credit_points:.2f} pts "
                f"({ratio:.2f}x the {expected:.0f}pt expected move), "
                f"IV {ctx.atm_iv * 100:.1f}%"
                + (f", IV rank {ctx.iv_rank:.0f}" if ctx.iv_rank is not None else "")
            ),
            target_pct=self.param("target_pct"),
            stop_pct=self.param("stop_pct"),
            meta={
                "atm_strike": strike,
                "credit_points": credit_points,
                "expected_move": expected,
                "breakeven_ratio": ratio,
                "iv": ctx.atm_iv,
                "iv_rank": ctx.iv_rank,
                "naked": True,
            },
        )
        return annotate_payoff(proposal, ctx.spot)
