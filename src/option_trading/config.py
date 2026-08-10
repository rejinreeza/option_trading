"""Configuration loading. Defaults live here; config.yaml overrides them."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import time
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RiskConfig:
    capital: float = 500_000.0
    """Notional trading capital the engine is allowed to work with."""

    max_positions: int = 5
    """Maximum concurrent open positions across all underlyings."""

    max_positions_per_underlying: int = 1
    max_risk_per_trade_pct: float = 2.0
    """Cap on expected loss of a single trade, as % of capital."""

    max_daily_loss_pct: float = 4.0
    """Engine halts new entries for the day once realized+unrealized loss hits this."""

    max_deployed_pct: float = 50.0
    """Cap on total premium at risk across open positions, as % of capital."""

    max_lots_per_leg: int = 10
    allow_naked_short: bool = False
    """Short straddles/strangles have undefined risk. Off by default."""

    max_net_vega_pct: float = 1.5
    """Cap on the book's net vega, as % of capital per volatility point.

    This is the diversification limit. `max_positions` counts trades, which
    says nothing about whether they are the same bet: five long straddles on
    five underlyings look diversified to a counter but move together, because
    they are all long volatility. Vega measures that directly. At 1.5% of a
    5L account, a 10-point IV move is worth ~7,500 either way.
    """

    max_net_delta_pct: float = 20.0
    """Cap on the book's net rupee delta, as % of capital.

    These are volatility strategies, so a large directional exposure means
    something has drifted rather than been chosen - a straddle whose underlying
    has run is no longer delta-neutral.
    """

    stock_expiry_buffer_days: int = 3
    """Close stock-option positions this many days before expiry.

    NSE stock F&O is *physically settled*: a short leg finishing in the money
    is a share delivery obligation, which on a mid-cap can exceed the whole
    account. Index options are cash-settled and are not subject to this.
    """


@dataclass
class ReplacementConfig:
    """Evicting a held position in favour of a better candidate.

    Off by default, and deliberately so. This actively trades the book against
    a model whose EV measures execution edge rather than forecast profit: it
    raises turnover and costs with certainty, and improves outcomes only if
    that edge signal is real. Run it in paper across a full expiry cycle before
    trusting it.
    """

    enabled: bool = False

    min_improvement: float = 2_000.0
    """Rupees the candidate must beat the incumbent by, *after* both sides of
    the switching cost. Sizing already normalises trades to the same risk
    budget, which is what makes a rupee comparison meaningful here."""

    min_hold_minutes: int = 60
    """A position is immune for this long after opening. Without it the engine
    thrashes, evicting on a marginal edge difference and re-entering something
    similar two ticks later as quotes wobble."""

    max_per_day: int = 3
    """Ceiling on evictions per session, counted from the ledger so it survives
    a restart."""


@dataclass
class ExecutionConfig:
    mode: str = "paper"
    """paper | live. Only paper is implemented; live requires a broker adapter."""

    fill_model: str = "cross"
    """cross = pay the ask / hit the bid (conservative). mid = fill at midpoint."""

    slippage_pct: float = 0.25
    """Extra adverse slippage applied on top of the fill model, as % of price."""

    brokerage_per_order: float = 20.0
    require_two_sided_quote: bool = True


@dataclass
class DataConfig:
    poll_interval_secs: int = 60
    cache_ttl_secs: int = 20
    request_timeout_secs: int = 20
    max_retries: int = 3
    state_dir: str = "state"

    max_workers: int = 6
    """Chains fetched in parallel per tick.

    Deliberately modest. NSE throttles aggressive callers with 401s, and the
    cure for that - re-bootstrapping cookies and backing off - costs far more
    than the requests saved. Six is roughly ten times faster than serial while
    staying well inside what the endpoint tolerates. Set to 1 for the old
    sequential behaviour.
    """

    record_chains: bool = True
    """Archive every chain the engine fetches, for later backtesting.

    On by default and worth leaving on. NSE publishes no option-chain history,
    so a day that is not recorded is gone for good - and every strategy
    threshold in this project is currently an untested guess. Costs a few MB a
    day; snapshots are deduplicated on NSE's own timestamp.
    """

    recordings_dir: str = "recordings"
    max_data_age_mins: int = 15
    """Refuse to open positions against a chain snapshot older than this."""

    symbols_per_tick: int = 40
    """Cap on symbols scanned per tick.

    A chain fetch costs ~0.5s, so the full 208-stock F&O universe takes ~2
    minutes - longer than the poll interval. The engine scans this many per
    tick and resumes where it left off, covering everything over several ticks.
    Open positions are always managed regardless of this budget.
    """


@dataclass
class FilterConfig:
    """Liquidity and contract filters applied before any strategy sees a strike."""

    max_spread_pct: float = 8.0
    max_spread_ticks: float = 2.0
    """Accept a spread this many ticks wide regardless of percentage.

    Percentage spread is meaningless on cheap options - one 5-paise tick on a
    15-paise wing scores 33%. Without this, protective wings are never buyable.
    """

    min_open_interest: int = 100
    min_volume: int = 0
    min_days_to_expiry: int = 1
    max_days_to_expiry: int = 45
    min_premium: float = 1.0


@dataclass
class StrategyConfig:
    name: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MarketHours:
    open_time: time = time(9, 15)
    close_time: time = time(15, 30)

    square_off_time: time | None = None
    """Force-close the whole book daily at this time. `null` disables it.

    Off by default, because it contradicts every strategy shipped here. They
    are multi-day structures: an iron condor makes money by time passing, and
    `target_pct: 50` cannot be reached by anything closed the same afternoon.
    Squaring off daily pays four spread crossings and STT for each day you
    would otherwise simply have held.

    Turn it on if you want to be flat overnight. That is a real benefit with
    `allow_naked_short` enabled, where an opening gap can move against a short
    leg with no stop able to fire - but the cheaper answer is usually to not
    run naked shorts rather than to force-close the defined-risk trades too.
    """


@dataclass
class AppConfig:
    underlyings: list[str] = field(default_factory=lambda: ["NIFTY", "BANKNIFTY"])
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    market: MarketHours = field(default_factory=MarketHours)
    replacement: ReplacementConfig = field(default_factory=ReplacementConfig)
    strategies: list[StrategyConfig] = field(
        default_factory=lambda: [
            StrategyConfig(name="long_straddle", enabled=True),
            StrategyConfig(name="long_strangle", enabled=False),
            StrategyConfig(name="iron_condor", enabled=False),
            StrategyConfig(name="short_straddle", enabled=False),
        ]
    )
    risk_free_rate: float = 0.065
    """Annual risk-free rate used in Black-Scholes. ~6.5% for INR."""

    source_path: Path | None = None
    """Where this config was loaded from. Watchlist paths resolve against it,
    so a config works the same regardless of the current working directory."""

    @property
    def state_path(self) -> Path:
        return Path(self.data.state_dir)

    @property
    def recordings_path(self) -> Path:
        return Path(self.data.recordings_dir)

    @property
    def base_dir(self) -> Path:
        return self.source_path.parent if self.source_path else Path(".")

    def strategy(self, name: str) -> StrategyConfig | None:
        for s in self.strategies:
            if s.name == name:
                return s
        return None

    def enabled_strategies(self) -> list[StrategyConfig]:
        return [s for s in self.strategies if s.enabled]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        """Load config from YAML, falling back to defaults for anything absent."""
        cfg = cls()
        if path is None:
            return cfg
        p = Path(path)
        if not p.exists():
            return cfg
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        cfg = _merge(cfg, raw)
        cfg.source_path = p.resolve()
        return cfg


def _parse_time(value: Any) -> time | None:
    """Accepts "15:15", a real `time`, or None to disable the setting."""
    if value is None:
        return None
    if isinstance(value, time):
        return value
    parts = [int(x) for x in str(value).split(":")]
    while len(parts) < 2:
        parts.append(0)
    return time(*parts[:3])


def _merge(obj: Any, raw: dict[str, Any]) -> Any:
    """Recursively overlay a plain dict onto a dataclass instance."""
    if not isinstance(raw, dict):
        return obj
    for f in fields(obj):
        if f.name not in raw:
            continue
        value = raw[f.name]
        current = getattr(obj, f.name)

        if f.name == "strategies" and isinstance(value, list):
            setattr(obj, f.name, [_strategy_from(item) for item in value])
        elif f.name.endswith("_time"):
            # Keyed on the name, not on the current value: a setting whose
            # default is None still has to parse "15:15" when one is supplied.
            setattr(obj, f.name, _parse_time(value))
        elif is_dataclass(current) and isinstance(value, dict):
            setattr(obj, f.name, _merge(current, value))
        else:
            setattr(obj, f.name, value)
    return obj


def _strategy_from(item: Any) -> StrategyConfig:
    if isinstance(item, str):
        return StrategyConfig(name=item)
    if isinstance(item, dict):
        known = {"name", "enabled", "params"}
        # Allow either nested `params:` or flat keys alongside name/enabled.
        params = dict(item.get("params") or {})
        params.update({k: v for k, v in item.items() if k not in known})
        return StrategyConfig(
            name=item["name"],
            enabled=bool(item.get("enabled", True)),
            params=params,
        )
    raise ValueError(f"Cannot parse strategy entry: {item!r}")
