"""Strategy registry.

Config refers to strategies by name; this maps those names to classes so new
strategies become available by adding one entry here.
"""

from __future__ import annotations

from ..config import FilterConfig, StrategyConfig
from .base import Strategy, StrategyContext, annotate_payoff
from .spreads import IronButterfly, IronCondor
from .straddle import LongStraddle, ShortStraddle
from .strangle import LongStrangle, ShortStrangle

REGISTRY: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        LongStraddle,
        ShortStraddle,
        LongStrangle,
        ShortStrangle,
        IronCondor,
        IronButterfly,
    )
}


def build_strategy(
    config: StrategyConfig, filters: FilterConfig | None = None
) -> Strategy:
    cls = REGISTRY.get(config.name)
    if cls is None:
        known = ", ".join(sorted(REGISTRY))
        raise ValueError(f"Unknown strategy {config.name!r}. Available: {known}")
    return cls(params=config.params, filters=filters)


def build_strategies(
    configs: list[StrategyConfig], filters: FilterConfig | None = None
) -> list[Strategy]:
    return [build_strategy(c, filters) for c in configs if c.enabled]


__all__ = [
    "REGISTRY",
    "Strategy",
    "StrategyContext",
    "annotate_payoff",
    "build_strategy",
    "build_strategies",
    "LongStraddle",
    "ShortStraddle",
    "LongStrangle",
    "ShortStrangle",
    "IronCondor",
    "IronButterfly",
]
