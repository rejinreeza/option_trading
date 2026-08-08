"""Defined-risk premium selling: iron condor and iron butterfly.

Both are short-volatility structures with the tails bought back. That caps the
loss, which matters for two reasons: the margin drops from a percentage of
notional to the width of the spread, and a gap opening cannot wipe out the
account. The cost is a smaller credit.
"""

from __future__ import annotations

from ..models import OptionType, Proposal, Side
from .base import Strategy, StrategyContext, annotate_payoff


class IronCondor(Strategy):
    name = "iron_condor"
    description = "Sell OTM strangle, buy further-OTM wings. Defined risk, short vol."

    default_params = {
        "short_delta": 0.20,
        # Wing distance in strike steps beyond each short leg.
        "wing_steps": 5,
        "min_iv_rank": 55.0,
        "min_iv_abs": 25.0,
        # Refuse to sell into a sharply inverted term structure. A rich IV rank
        # looks identical whether volatility is high because the market is
        # jumpy or because a dated event is priced into the front month; the
        # slope is what tells them apart, and the second is not the trade this
        # strategy is trying to make.
        "min_slope": -1.0,
        "min_dte": 5,
        "max_dte": 45,
        "exit_dte": 2,
        "target_pct": 50.0,
        "stop_pct": 100.0,
        # Credit as a fraction of the spread width. Below ~15% the structure
        # risks several rupees to make one, and a single loss erases many wins.
        "min_credit_to_width": 0.15,
    }

    def build(self, ctx: StrategyContext) -> Proposal | None:
        chain = ctx.chain
        delta = self.param("short_delta")
        wing_steps = int(self.param("wing_steps"))

        short_call_strike = chain.strike_by_delta(delta, OptionType.CALL, ctx.risk_free_rate)
        short_put_strike = chain.strike_by_delta(delta, OptionType.PUT, ctx.risk_free_rate)
        if short_call_strike is None or short_put_strike is None:
            return None
        if short_call_strike <= short_put_strike:
            return None

        long_call_strike = chain.offset_strike(short_call_strike, wing_steps)
        long_put_strike = chain.offset_strike(short_put_strike, -wing_steps)
        if long_call_strike is None or long_put_strike is None:
            return None

        # The two BUY legs are the wings - cheap by design, so exempt from the
        # minimum-premium filter.
        wanted = [
            (short_call_strike, OptionType.CALL, Side.SELL),
            (long_call_strike, OptionType.CALL, Side.BUY),
            (short_put_strike, OptionType.PUT, Side.SELL),
            (long_put_strike, OptionType.PUT, Side.BUY),
        ]

        legs = []
        for strike, option_type, side in wanted:
            quote = self.quote_for(ctx, strike, option_type, protective=side is Side.BUY)
            if quote is None:
                return None
            leg = self.make_leg(ctx, quote, side)
            if leg is None:
                return None
            legs.append(leg)

        # Negative net debit == credit received.
        credit_points = -sum(leg.side.sign * leg.entry_price for leg in legs)
        if credit_points <= 0:
            return None

        width_points = max(
            long_call_strike - short_call_strike,
            short_put_strike - long_put_strike,
        )
        if width_points <= 0:
            return None

        credit_to_width = credit_points / width_points
        if credit_to_width < self.param("min_credit_to_width"):
            return None

        proposal = Proposal(
            strategy=self.name,
            underlying=chain.underlying,
            expiry=chain.expiry,
            legs=legs,
            rationale=(
                f"{long_put_strike:g}/{short_put_strike:g}P - "
                f"{short_call_strike:g}/{long_call_strike:g}C condor "
                f"for {credit_points:.2f} pts credit on {width_points:g} wide "
                f"({credit_to_width:.0%} of width), IV {ctx.atm_iv * 100:.1f}%"
            ),
            target_pct=self.param("target_pct"),
            stop_pct=self.param("stop_pct"),
            meta={
                "short_call": short_call_strike,
                "long_call": long_call_strike,
                "short_put": short_put_strike,
                "long_put": long_put_strike,
                "credit_points": credit_points,
                "width_points": width_points,
                "credit_to_width": credit_to_width,
                "iv": ctx.atm_iv,
                "iv_rank": ctx.iv_rank,
            },
        )
        return annotate_payoff(proposal, ctx.spot)


class IronButterfly(Strategy):
    name = "iron_butterfly"
    description = "Sell ATM straddle, buy wings. Defined-risk short vol, pinned to ATM."

    default_params = {
        "wing_steps": 6,
        "min_iv_rank": 60.0,
        "min_iv_abs": 28.0,
        "min_dte": 3,
        "max_dte": 30,
        "exit_dte": 1,
        "target_pct": 40.0,
        "stop_pct": 100.0,
        "min_credit_to_width": 0.25,
    }

    def build(self, ctx: StrategyContext) -> Proposal | None:
        chain = ctx.chain
        body = chain.atm_strike
        if body is None:
            return None

        wing_steps = int(self.param("wing_steps"))
        upper_wing = chain.offset_strike(body, wing_steps)
        lower_wing = chain.offset_strike(body, -wing_steps)
        if upper_wing is None or lower_wing is None:
            return None

        wanted = [
            (body, OptionType.CALL, Side.SELL),
            (body, OptionType.PUT, Side.SELL),
            (upper_wing, OptionType.CALL, Side.BUY),
            (lower_wing, OptionType.PUT, Side.BUY),
        ]

        legs = []
        for strike, option_type, side in wanted:
            quote = self.quote_for(ctx, strike, option_type, protective=side is Side.BUY)
            if quote is None:
                return None
            leg = self.make_leg(ctx, quote, side)
            if leg is None:
                return None
            legs.append(leg)

        credit_points = -sum(leg.side.sign * leg.entry_price for leg in legs)
        if credit_points <= 0:
            return None

        width_points = max(upper_wing - body, body - lower_wing)
        credit_to_width = credit_points / width_points if width_points else 0.0
        if credit_to_width < self.param("min_credit_to_width"):
            return None

        proposal = Proposal(
            strategy=self.name,
            underlying=chain.underlying,
            expiry=chain.expiry,
            legs=legs,
            rationale=(
                f"{lower_wing:g}/{body:g}/{upper_wing:g} iron butterfly "
                f"for {credit_points:.2f} pts credit on {width_points:g} wide "
                f"({credit_to_width:.0%} of width), IV {ctx.atm_iv * 100:.1f}%"
            ),
            target_pct=self.param("target_pct"),
            stop_pct=self.param("stop_pct"),
            meta={
                "body": body,
                "upper_wing": upper_wing,
                "lower_wing": lower_wing,
                "credit_points": credit_points,
                "width_points": width_points,
                "credit_to_width": credit_to_width,
                "iv": ctx.atm_iv,
                "iv_rank": ctx.iv_rank,
            },
        )
        return annotate_payoff(proposal, ctx.spot)
