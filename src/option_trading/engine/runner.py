"""The engine loop: watch chains, manage open positions, open new ones.

Order of operations inside a tick matters. Exits run before entries, always:
capital freed by a close should be available to the next entry in the same tick,
and a position at its stop must not wait behind a scan of 200 stocks.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime

from ..analytics.ivhistory import IVHistory
from ..analytics.probability import Outcome
from ..analytics.probability import evaluate as evaluate_outcome
from ..analytics.termstructure import TermStructure
from ..analytics.termstructure import build as build_term_structure
from ..brokers.base import Broker
from ..brokers.paper import PaperBroker
from ..config import AppConfig
from ..costs import leg_costs
from ..data.chain import OptionChain
from ..data.nse import NSEClient, NSEError
from ..margin import estimate_margin
from ..models import Leg, Position, Proposal
from ..pricing import fill_price
from ..store.ledger import Ledger
from ..store.recorder import ChainRecorder
from ..tradingdays import sessions_to_expiry
from ..strategies import REGISTRY, Strategy, StrategyContext, build_strategies
from ..watchlist import resolve_symbols
from .portfolio import Portfolio
from .exposure import Exposure, book_exposure, legs_exposure
from .risk import RiskDecision, RiskManager, scale_proposal

log = logging.getLogger(__name__)


@dataclass
class ScanResult:
    proposal: Proposal
    decision: RiskDecision
    outcome: Outcome | None = None
    """Expiry-distribution view of the sized trade. None when IV is unsolvable."""

    @property
    def actionable(self) -> bool:
        return self.decision.approved

    @property
    def edge(self) -> float:
        """Ranking score. Structures without an outcome sort last, not first."""
        return self.outcome.edge_ratio if self.outcome else float("-inf")


class Engine:
    def __init__(
        self,
        config: AppConfig,
        client: NSEClient | None = None,
        broker: Broker | None = None,
    ) -> None:
        self.config = config
        state_dir = config.state_path
        state_dir.mkdir(parents=True, exist_ok=True)

        self.client = client or NSEClient(
            cache_dir="cache",
            cache_ttl_secs=config.data.cache_ttl_secs,
            timeout_secs=config.data.request_timeout_secs,
            max_retries=config.data.max_retries,
        )
        self.ledger = Ledger(state_dir)
        self.recorder = ChainRecorder(
            config.recordings_path, enabled=config.data.record_chains
        )
        self.portfolio = Portfolio(self.ledger, config.risk.capital)
        self.broker = broker or PaperBroker(
            starting_cash=config.risk.capital,
            execution=config.execution,
            filters=config.filters,
        )
        # Rebuild simulated cash from the book on disk, so a restart mid-session
        # does not hand the engine back its full starting capital.
        self.broker.sync_from_portfolio(
            self.portfolio.realized_pnl_total(), self.portfolio.open_positions
        )

        self.risk = RiskManager(config.risk)
        self.iv_history = IVHistory(state_dir / "iv_history.json")
        self.strategies: list[Strategy] = build_strategies(
            config.strategies, config.filters
        )

        self._chains: dict[str, OptionChain] = {}
        self._chain_lock = threading.Lock()
        self._contexts: dict[str, StrategyContext] = {}
        self._term_structures: dict[str, TermStructure | None] = {}
        self._exit_strategies: dict[str, Strategy] = {}
        self.allow_stale = False
        """Set by --ignore-market-hours, so an out-of-hours dry run still works."""
        self._scan_cursor = 0

    # ---- chain access ---------------------------------------------------

    @staticmethod
    def _key(underlying: str, expiry: date) -> str:
        return f"{underlying}:{expiry.isoformat()}"

    def chain(self, underlying: str, expiry: date) -> OptionChain | None:
        """Fetch a chain, memoised for the duration of a tick.

        Safe to call from several threads: the memo is guarded, and a duplicate
        fetch racing on the same key is wasteful but harmless.
        """
        key = self._key(underlying, expiry)
        with self._chain_lock:
            if key in self._chains:
                return self._chains[key]
        try:
            chain = self.client.chain(underlying, expiry)
        except NSEError as exc:
            log.warning("Chain fetch failed for %s: %s", key, exc)
            return None
        with self._chain_lock:
            self._chains[key] = chain
        return chain

    def prefetch(self, pairs) -> int:
        """Warm the memo for several (underlying, expiry) pairs at once.

        A chain fetch is ~0.5s of waiting on NSE, almost none of it CPU, so
        doing them one at a time is what forced the scan-rotation workaround in
        the first place. Returns the number newly fetched.

        Failures are swallowed here exactly as they are in `chain` - a symbol
        that cannot be fetched is skipped by the caller a moment later.
        """
        with self._chain_lock:
            missing = [p for p in pairs if self._key(*p) not in self._chains]
        if not missing:
            return 0

        workers = max(1, min(self.config.data.max_workers, len(missing)))
        if workers == 1:
            for underlying, expiry in missing:
                self.chain(underlying, expiry)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda pair: self.chain(*pair), missing))

        with self._chain_lock:
            return sum(1 for p in missing if self._key(*p) in self._chains)

    def _expiries(self, underlying: str) -> list[date]:
        try:
            return self.client.expiries(underlying)
        except NSEError as exc:
            log.warning("Expiry lookup failed for %s: %s", underlying, exc)
            return []

    def prefetch_for_scan(self, symbols: list[str]) -> int:
        """Fetch every chain this tick's scan will ask for, in parallel.

        Expiry lists come first and are themselves fetched concurrently, since
        which chain a strategy wants cannot be known without them.
        """
        if not symbols or not self.strategies:
            return 0

        workers = max(1, min(self.config.data.max_workers, len(symbols)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            expiries = dict(zip(symbols, pool.map(self._expiries, symbols)))

        today = date.today()
        wanted: list[tuple[str, date]] = []
        for underlying, available in expiries.items():
            for strategy in self.strategies:
                expiry = self._pick_expiry(strategy, available, today)
                if expiry and (underlying, expiry) not in wanted:
                    wanted.append((underlying, expiry))

        return self.prefetch(wanted)

    def _pick_expiry(self, strategy: Strategy, expiries, today: date) -> date | None:
        """Nearest expiry inside this strategy's DTE window. No network."""
        min_dte = strategy.param("min_dte", self.config.filters.min_days_to_expiry)
        max_dte = strategy.param("max_dte", self.config.filters.max_days_to_expiry)
        for expiry in expiries:
            if min_dte <= (expiry - today).days <= max_dte:
                return expiry
        return None

    def active_chain(self, underlying: str) -> OptionChain | None:
        """The chain the engine would trade for this underlying right now."""
        try:
            expiry = self.client.nearest_expiry(
                underlying,
                min_days=self.config.filters.min_days_to_expiry,
                max_days=self.config.filters.max_days_to_expiry,
            )
        except NSEError as exc:
            log.warning("Expiry lookup failed for %s: %s", underlying, exc)
            return None
        if expiry is None:
            return None
        return self.chain(underlying, expiry)

    def chain_for(self, underlying: str, strategy: Strategy) -> OptionChain | None:
        """Nearest expiry that satisfies *this strategy's* DTE window.

        Strategies disagree about tenor - a straddle wants a few weeks of life,
        a condor wants more. Handing every strategy the single nearest expiry
        would silently starve any of them whose min_dte exceeds it.
        """
        expiry = self._pick_expiry(strategy, self._expiries(underlying), date.today())
        return self.chain(underlying, expiry) if expiry else None

    def term_structure(self, underlying: str, limit: int = 4) -> TermStructure | None:
        """ATM IV across the next few expiries, memoised for the tick.

        Costs one chain fetch per expiry, so it is deliberately not part of
        every scan - only strategies that gate on the slope pay for it, and the
        chains are fetched in parallel when they do.
        """
        if underlying in self._term_structures:
            return self._term_structures[underlying]

        expiries = self._expiries(underlying)[:limit]
        if len(expiries) < 2:
            self._term_structures[underlying] = None
            return None

        self.prefetch([(underlying, expiry) for expiry in expiries])
        chains = [self.chain(underlying, expiry) for expiry in expiries]

        structure = build_term_structure(underlying, chains, self.config.risk_free_rate)
        result = structure if len(structure.points) >= 2 else None
        self._term_structures[underlying] = result
        return result

    def context_for(self, chain: OptionChain) -> StrategyContext | None:
        """Assemble the volatility picture a strategy needs, once per chain."""
        key = self._key(chain.underlying, chain.expiry)
        if key in self._contexts:
            return self._contexts[key]

        atm_iv = chain.atm_iv(self.config.risk_free_rate)
        if atm_iv is not None:
            self.iv_history.record(chain.underlying, atm_iv)

        context = StrategyContext(
            chain=chain,
            now=datetime.now(),
            atm_iv=atm_iv,
            iv_rank=self.iv_history.rank(chain.underlying, atm_iv) if atm_iv else None,
            iv_percentile=(
                self.iv_history.percentile(chain.underlying, atm_iv) if atm_iv else None
            ),
            risk_free_rate=self.config.risk_free_rate,
            execution=self.config.execution,
            term_structure=lambda u=chain.underlying: self.term_structure(u),
        )
        self._contexts[key] = context
        return context

    # ---- universe -------------------------------------------------------

    def resolve_underlyings(self) -> list[str]:
        """Expand tokens and watchlist files into concrete symbols."""

        def universe() -> dict[str, list[str]]:
            try:
                return self.client.universe()
            except NSEError as exc:
                log.warning("Universe lookup failed (%s); using literal symbols", exc)
                return {}

        return resolve_symbols(
            self.config.underlyings, universe, base_dir=self.config.base_dir
        )

    def _rotate(self, symbols: list[str]) -> list[str]:
        """Take this tick's slice of the universe, resuming where we left off.

        Scanning everything each tick would overrun the poll interval once the
        stock universe is included, so coverage is spread across ticks instead.
        """
        budget = self.config.data.symbols_per_tick
        if budget <= 0 or len(symbols) <= budget:
            return symbols

        start = self._scan_cursor % len(symbols)
        picked = [symbols[(start + i) % len(symbols)] for i in range(budget)]
        self._scan_cursor = (start + budget) % len(symbols)
        log.debug("Scanning %d of %d symbols (from %s)", budget, len(symbols), picked[0])
        return picked

    # ---- scanning -------------------------------------------------------

    def scan(
        self, underlyings: list[str] | None = None, rotate: bool = True
    ) -> list[ScanResult]:
        """Evaluate every enabled strategy against every underlying. No orders."""
        results: list[ScanResult] = []
        unrealized = self.portfolio.unrealized_pnl(self._chains)

        symbols = underlyings if underlyings is not None else self.resolve_underlyings()
        if rotate:
            symbols = self._rotate(symbols)

        # Everything below is CPU-bound once the data is in hand, so the whole
        # tick's network cost is paid here, in parallel, rather than one
        # blocking fetch at a time inside the loop.
        self.prefetch_for_scan(symbols)

        for underlying in symbols:
            for strategy in self.strategies:
                chain = self.chain_for(underlying, strategy)
                if chain is None:
                    continue
                if self.is_stale(chain):
                    log.warning(
                        "Skipping %s: chain is %.0f min old (last update %s)",
                        underlying,
                        self.data_age_minutes(chain),
                        chain.timestamp.strftime("%d-%b %H:%M"),
                    )
                    continue
                ctx = self.context_for(chain)
                if ctx is None:
                    continue

                try:
                    proposal = strategy.evaluate(ctx)
                except Exception:
                    log.exception("Strategy %s failed on %s", strategy.name, underlying)
                    continue
                if proposal is None:
                    continue

                decision = self.risk.evaluate(
                    proposal,
                    self.portfolio,
                    self.broker.available_funds(),
                    unrealized,
                )
                # Scored at the size it would actually be placed, so the rupee
                # figures mean something next to the max loss.
                scored = (
                    scale_proposal(proposal, decision.lots)
                    if decision.approved
                    else proposal
                )
                results.append(
                    ScanResult(
                        proposal=proposal,
                        decision=decision,
                        outcome=self.outcome_for(scored, ctx),
                    )
                )

        return results

    def outcome_for(self, proposal: Proposal, ctx: StrategyContext) -> Outcome | None:
        """Probability and expected value of `proposal` exactly as passed in.

        No resizing happens here - callers hand over the proposal at the size
        they care about, since scaling it twice would silently multiply every
        rupee figure.
        """
        if ctx.atm_iv is None:
            return None
        try:
            return evaluate_outcome(
                proposal,
                spot=ctx.spot,
                vol=ctx.atm_iv,
                now=ctx.now,
                risk_free_rate=self.config.risk_free_rate,
            )
        except (ValueError, ZeroDivisionError, OverflowError):
            log.debug("Outcome model failed for %s", proposal.label())
            return None

    def book_exposure(self) -> Exposure:
        """Aggregate greeks across the open book, priced off current chains."""
        return book_exposure(
            self.portfolio.open_positions,
            lambda p: self.chain(p.underlying, p.expiry),
            self.config.risk_free_rate,
        )

    def outcome_now(self, position: Position) -> Outcome | None:
        """Re-score an open position against the current chain.

        Probability is not a property of the trade, it is a property of the
        trade *and the moment*. Spot, IV and time all move, and for a defined
        structure they move its odds in a fixed direction: every quiet day
        lifts a condor's chance of expiring worthless and lowers a straddle's.
        """
        chain = self.chain(position.underlying, position.expiry)
        if chain is None:
            return None
        ctx = self.context_for(chain)
        if ctx is None:
            return None
        return self.outcome_for(
            Proposal(
                strategy=position.strategy,
                underlying=position.underlying,
                expiry=position.expiry,
                legs=position.legs,
                rationale="",
            ),
            ctx,
        )

    def hold_outcome(self, position: Position) -> Outcome | None:
        """EV of holding this position from here, not from where it was opened.

        The basis is what closing would actually realise right now - bid for a
        long leg, ask for a short one - rather than the original fill. Scoring
        against the fill would measure P&L already banked, which is spent money
        for this decision: a position up 20% would look like it has less left
        to give and get evicted for having worked.
        """
        chain = self.chain(position.underlying, position.expiry)
        if chain is None:
            return None
        ctx = self.context_for(chain)
        if ctx is None:
            return None

        execution = self.config.execution
        marked: list[Leg] = []
        for leg in position.legs:
            quote = chain.get(leg.strike, leg.option_type)
            if quote is None:
                return None
            price = fill_price(
                quote,
                leg.side.opposite,
                execution.fill_model,
                execution.slippage_pct,
                allow_one_sided=not execution.require_two_sided_quote,
            )
            if not price or price <= 0:
                return None
            marked.append(replace(leg, entry_price=price))

        return self.outcome_for(
            Proposal(
                strategy=position.strategy,
                underlying=position.underlying,
                expiry=position.expiry,
                legs=marked,
                rationale="",
            ),
            ctx,
        )

    def switch_cost(self, incumbent: Position, candidate: Proposal) -> float:
        """Charges for closing one position and opening another.

        Both sides count. A straddle swap crosses four spreads and pays STT on
        both sell legs, which is exactly the hurdle a marginal edge difference
        must clear before churn is worth it.
        """
        brokerage = self.config.execution.brokerage_per_order
        total = 0.0
        for leg in incumbent.legs:
            total += leg_costs(
                leg.entry_price, leg.quantity, leg.side.opposite, brokerage
            ).total
        for leg in candidate.legs:
            total += leg_costs(leg.entry_price, leg.quantity, leg.side, brokerage).total
        return total

    def _released_by(self, position: Position) -> float:
        """Capital that closing `position` would hand back: margin plus its mark."""
        released = estimate_margin(position.legs)
        chain = self.chain(position.underlying, position.expiry)
        if chain is None:
            return max(0.0, released)

        execution = self.config.execution
        for leg in position.legs:
            quote = chain.get(leg.strike, leg.option_type)
            if quote is None:
                continue
            price = fill_price(
                quote,
                leg.side.opposite,
                execution.fill_model,
                execution.slippage_pct,
                allow_one_sided=not execution.require_two_sided_quote,
            )
            if price:
                released += leg.value_at(price)
        return max(0.0, released)

    def _decision_without(self, proposal: Proposal, incumbent: Position) -> RiskDecision:
        """Size `proposal` as if `incumbent` had already been closed.

        Without this the candidate is scored at one lot - the risk manager
        refused it for want of a slot, so it was never sized - while the
        incumbent is scored at full size. That comparison comes down to which
        trade happens to be bigger, and the incumbent always wins it.
        """
        positions = self.portfolio.positions
        self.portfolio.positions = [p for p in positions if p.id != incumbent.id]
        try:
            return self.risk.evaluate(
                proposal,
                self.portfolio,
                self.broker.available_funds() + self._released_by(incumbent),
                self.portfolio.unrealized_pnl(self._chains),
            )
        finally:
            # Nothing here persists: _persist() is only called on a real open
            # or close, so the book on disk never sees this hypothetical.
            self.portfolio.positions = positions

    def _replacements_today(self) -> int:
        """Evictions already made this session, read from the ledger.

        Counted from durable state rather than an instance attribute so the cap
        cannot be reset by restarting the engine.
        """
        today = date.today()
        return sum(
            1
            for position in self.ledger.closed_positions()
            if position.closed_at
            and position.closed_at.date() == today
            and position.exit_reason.startswith("replaced by")
        )

    def consider_replacements(self, results: list[ScanResult]) -> list[tuple[Position, Position]]:
        """Swap the weakest holding for a materially better candidate.

        Only runs once the book is full - while a slot is free the candidate
        can simply be opened, and evicting anything would be pure cost.
        """
        config = self.config.replacement
        if not config.enabled:
            return []
        if len(self.portfolio.open_positions) < self.config.risk.max_positions:
            return []

        budget = config.max_per_day - self._replacements_today()
        if budget <= 0:
            log.debug("Replacement budget for today is spent")
            return []

        now = datetime.now()
        held = {p.underlying for p in self.portfolio.open_positions}
        # A candidate in an underlying we already hold cannot be entered after
        # the swap anyway - max_positions_per_underlying would refuse it.
        candidates = sorted(
            (
                r
                for r in results
                if r.outcome is not None and r.proposal.underlying not in held
            ),
            key=lambda r: -r.edge,
        )

        swaps: list[tuple[Position, Position]] = []
        for result in candidates:
            if len(swaps) >= budget:
                break

            incumbent = self._weakest_holding(now)
            if incumbent is None:
                break

            hold = self.hold_outcome(incumbent)
            if hold is None:
                break

            # Score the candidate at the size it would actually be entered at,
            # which is only knowable with the incumbent's slot and capital freed.
            decision = self._decision_without(result.proposal, incumbent)
            if not decision.approved:
                continue

            sized = scale_proposal(result.proposal, decision.lots)
            chain = self.chain(sized.underlying, sized.expiry)
            ctx = self.context_for(chain) if chain else None
            candidate = self.outcome_for(sized, ctx) if ctx else None
            if candidate is None:
                continue

            cost = self.switch_cost(incumbent, sized)
            gain = candidate.expected_value - cost - hold.expected_value
            if gain < config.min_improvement:
                # Candidates are edge-ordered, so nothing after this can win.
                log.debug(
                    "Best candidate %s beats %s by only %.0f (needs %.0f)",
                    result.proposal.label(),
                    incumbent.label(),
                    gain,
                    config.min_improvement,
                )
                break

            reason = f"replaced by {result.proposal.label()} (+{gain:,.0f} expected)"
            closed = self.close_position(incumbent, reason)
            if closed is None:
                break

            # Carry the fresh verdict in, not the scan's rejection: that one
            # said "already at max positions", and try_enter would refuse on it
            # even though the slot it names has just been vacated.
            opened = self.try_enter(replace(result, decision=decision, outcome=candidate))
            if opened is None:
                # The slot is now empty and the replacement did not fill. That
                # is a worse book than before, so say so loudly rather than
                # letting it pass as a routine exit.
                log.warning(
                    "Evicted %s but %s failed to open; the slot is now empty",
                    incumbent.label(),
                    result.proposal.label(),
                )
                break

            log.info(
                "REPLACED %s with %s | expected gain %.0f after %.0f of switching cost",
                incumbent.label(),
                opened.label(),
                gain,
                cost,
            )
            swaps.append((incumbent, opened))
            held.add(opened.underlying)

        return swaps

    def _weakest_holding(self, now: datetime) -> Position | None:
        """Lowest forward-looking EV among positions old enough to be evicted."""
        config = self.config.replacement
        eligible = [
            position
            for position in self.portfolio.open_positions
            if (now - position.opened_at).total_seconds() >= config.min_hold_minutes * 60
        ]
        scored = []
        for position in eligible:
            outcome = self.hold_outcome(position)
            if outcome is not None:
                scored.append((outcome.expected_value, position))
        if not scored:
            return None
        return min(scored, key=lambda pair: pair[0])[1]

    # ---- exits ----------------------------------------------------------

    def _strategy_for(self, name: str) -> Strategy:
        """Strategy instance for exit management.

        Built from the registry even when disabled in config: a position that is
        already open still has to be managed to its exit.
        """
        if name not in self._exit_strategies:
            cls = REGISTRY.get(name)
            configured = self.config.strategy(name)
            params = configured.params if configured else {}
            self._exit_strategies[name] = (
                cls(params=params, filters=self.config.filters) if cls else None
            )
        return self._exit_strategies[name]

    def manage_exits(self, force_reason: str | None = None) -> list[Position]:
        """Close positions that hit an exit rule. `force_reason` closes everything."""
        closed: list[Position] = []

        # Open positions are marked every tick, so their chains are the one set
        # of fetches that can never be skipped. Getting them in parallel keeps
        # a position at its stop from waiting behind the rest of the book.
        open_positions = list(self.portfolio.open_positions)
        self.prefetch([(p.underlying, p.expiry) for p in open_positions])

        for position in open_positions:
            chain = self.chain(position.underlying, position.expiry)
            if chain is None:
                log.warning("No chain to mark %s; holding", position.label())
                continue

            reason = force_reason

            # Checked before the strategy's own rules, and not overridable by
            # them. NSE stock F&O is physically settled: a short leg finishing
            # in the money becomes a share delivery obligation, which on a
            # mid-cap can exceed the entire account. Index options are cash
            # settled and exempt.
            if reason is None:
                reason = self._settlement_exit(position, chain)

            if reason is None:
                strategy = self._strategy_for(position.strategy)
                if strategy is None:
                    continue
                try:
                    reason = strategy.exit_signal(position, chain)
                except Exception:
                    log.exception("Exit check failed for %s", position.label())
                    continue

            # An expired position must be closed regardless of P&L.
            if reason is None and position.expiry <= date.today():
                reason = "expiry reached"

            if reason is None:
                continue

            settled = self.close_position(position, reason, chain)
            if settled is not None:
                closed.append(settled)

        return closed

    def _settlement_exit(self, position: Position, chain: OptionChain) -> str | None:
        """Force stock options out before physical settlement can bite.

        `is_index` comes off the chain, but is stamped onto the position at
        entry as well: if a chain ever fails to identify itself, the safe
        assumption for a position we already know is a stock is not "index".
        """
        buffer_days = self.config.risk.stock_expiry_buffer_days
        if buffer_days <= 0:
            return None

        is_index = position.meta.get("is_index", chain.is_index)
        if is_index:
            return None

        # Sessions, not calendar days. A weekend inside a 3-day calendar buffer
        # leaves one actual chance to trade, and against a Monday expiry it
        # leaves none before expiry day itself.
        sessions = sessions_to_expiry(position.expiry)
        if sessions > buffer_days:
            return None

        return (
            f"physical settlement risk: stock option with {sessions} session(s) "
            f"to expiry (buffer {buffer_days})"
        )

    def close_position(
        self, position: Position, reason: str, chain: OptionChain | None = None
    ) -> Position | None:
        """Execute the closing legs and settle. None means the close failed.

        Shared by the exit rules and by replacement, so an evicted position
        settles through exactly the same path as one that hit its stop.
        """
        chain = chain or self.chain(position.underlying, position.expiry)
        if chain is None:
            log.warning("No chain to close %s; holding", position.label())
            return None

        result = self.broker.execute_legs(position.legs, chain, opening=False)
        if not result.ok:
            log.error("Could not close %s: %s", position.label(), result.message)
            return None

        return self.portfolio.close_position(position, result, reason)

    # ---- entries --------------------------------------------------------

    def try_enter(self, result: ScanResult) -> Position | None:
        if not result.decision.approved:
            return None

        # Re-check against the book as it stands right now, not as it stood
        # when the scan ran. Every candidate in a tick is scored against the
        # same starting portfolio, so without this a single tick could open
        # more positions than max_positions allows and commit capital that
        # earlier entries in the same tick had already spent.
        decision = self.risk.evaluate(
            result.proposal,
            self.portfolio,
            self.broker.available_funds(),
            self.portfolio.unrealized_pnl(self._chains),
        )
        if not decision.approved:
            log.debug(
                "Entry no longer permitted for %s: %s",
                result.proposal.label(),
                decision.reason,
            )
            return None

        sized = scale_proposal(result.proposal, decision.lots)
        chain = self.chain(sized.underlying, sized.expiry)
        if chain is None:
            return None

        # Greek limits are checked here rather than in RiskManager.evaluate
        # because they need chains, and this is the last point before the
        # order goes out - so the book being measured is the real one.
        candidate = legs_exposure(sized.legs, chain, self.config.risk_free_rate)
        if candidate is not None:
            breach = self.risk.check_exposure(self.book_exposure(), candidate)
            if breach:
                log.info("Entry refused for %s: %s", sized.label(), breach)
                return None

        # Stamp the odds we are accepting onto the trade itself. Without this
        # the number that justified the entry is gone the moment it fills, and
        # there is nothing to compare the position against later.
        ctx = self.context_for(chain)
        entry = self.outcome_for(sized, ctx) if ctx else None
        # Stamped now because the exit rule must know a stock is a stock even
        # if a later chain fetch cannot say so.
        sized.meta = dict(sized.meta, is_index=chain.is_index)

        if entry is not None:
            # A fresh dict: `replace` shares the original proposal's meta, and
            # the one-lot template is reused across ticks.
            sized.meta = dict(
                sized.meta,
                entry_pop=entry.win_probability,
                entry_ev=entry.expected_value,
                entry_expected_win=entry.expected_win,
                entry_expected_loss=entry.expected_loss,
            )

        execution = self.broker.execute_legs(sized.legs, chain, opening=True)
        if not execution.ok:
            log.info("Entry declined for %s: %s", sized.label(), execution.message)
            return None

        return self.portfolio.open_position(sized, execution, chain.underlying_value)

    # ---- tick -----------------------------------------------------------

    def tick(self) -> dict:
        """One full cycle. Returns a summary of what happened.

        Whatever the tick decides, every chain it fetched gets archived on the
        way out - including the early returns. A square-off tick still saw the
        market, and NSE keeps no history for us to go back for.
        """
        summary = {
            "time": datetime.now(),
            "opened": [],
            "closed": [],
            "replaced": [],
            "scanned": 0,
            "recorded": 0,
            "note": "",
        }
        try:
            return self._tick(summary)
        finally:
            summary["recorded"] = self.recorder.record(list(self._chains.values()))

    def _tick(self, summary: dict) -> dict:
        self._chains.clear()
        self._contexts.clear()
        self._term_structures.clear()
        self.client.clear_cache()

        now = summary["time"]

        # Square-off is the closing window of the session, not "any time after
        # 15:15" - a bare `>=` would also match 9pm and force-close the book on
        # any out-of-hours tick.
        market = self.config.market
        in_squareoff = (
            market.square_off_time is not None
            and market.square_off_time <= now.time() <= market.close_time
        )

        if in_squareoff:
            # The window blocks *entries* as well as forcing exits, and the two
            # must not be conditional on the book being non-empty. Guarding the
            # whole branch on `and self.portfolio.open_positions` let an empty
            # book fall through to the entry path: the engine opened positions
            # at 15:16, squared them off at 15:17, opened them again at 15:18,
            # and churned every two minutes until the close - paying entry and
            # exit charges on each cycle.
            if self.portfolio.open_positions:
                summary["closed"] = self.manage_exits(force_reason="intraday square-off")
            summary["note"] = "square-off window"
            return summary

        summary["closed"] = self.manage_exits()

        halt = self.risk.check_halt(
            self.portfolio, self.portfolio.unrealized_pnl(self._chains)
        )
        if halt:
            summary["note"] = halt
            return summary

        results = self.scan()
        summary["scanned"] = len(results)

        # Best edge first, so limited capital funds the best ideas rather than
        # the cheapest ones. This used to sort by risk_amount ascending, which
        # only ever meant "smallest trade first" - it funded more positions,
        # not better ones. Ties break to the smaller trade, which still lets a
        # tick fill several slots when candidates are genuinely equivalent.
        for result in sorted(
            (r for r in results if r.actionable),
            key=lambda r: (-r.edge, r.decision.risk_amount),
        ):
            position = self.try_enter(result)
            if position is not None:
                summary["opened"].append(position)

        # Only once the ordinary entry path is exhausted. While a slot is free
        # a good candidate simply gets opened, and evicting anything to make
        # room it did not need would be pure cost.
        for evicted, opened in self.consider_replacements(results):
            summary["closed"].append(evicted)
            summary["opened"].append(opened)
            summary["replaced"].append((evicted, opened))

        return summary

    # ---- market hours ----------------------------------------------------

    def market_is_open(self) -> bool:
        """NSE's own status, cross-checked against the clock.

        Neither signal is sufficient alone. NSE's marketStatus has been observed
        reading "Open" well before the 09:15 session start while the API still
        serves the previous session's closing snapshot - trusting it by itself
        means trading on stale prices. The clock alone cannot see holidays.
        Requiring both means a wrong answer has to come from both at once.
        """
        now = datetime.now()
        if now.weekday() >= 5:
            return False
        if not (
            self.config.market.open_time <= now.time() <= self.config.market.close_time
        ):
            return False
        try:
            return self.client.market_status()["is_open"]
        except NSEError:
            # The clock already places us inside a weekday session.
            return True

    def data_age_minutes(self, chain: OptionChain) -> float:
        return (datetime.now() - chain.timestamp).total_seconds() / 60.0

    def is_stale(self, chain: OptionChain) -> bool:
        """True when a chain is too old to open a position against.

        NSE's snapshot refreshes every couple of minutes during the session, so
        anything much older means the feed has stalled or the session has not
        actually started, whatever the status flag claims.
        """
        if self.allow_stale:
            return False
        return self.data_age_minutes(chain) > self.config.data.max_data_age_mins

    def run(self, once: bool = False, ignore_market_hours: bool = False) -> None:
        """Main loop."""
        self.allow_stale = ignore_market_hours
        interval = self.config.data.poll_interval_secs
        log.info(
            "Engine starting | mode=%s | capital=%s | underlyings=%s | strategies=%s",
            self.config.execution.mode,
            f"{self.config.risk.capital:,.0f}",
            ", ".join(self.config.underlyings),
            ", ".join(s.name for s in self.strategies) or "none enabled",
        )

        try:
            while True:
                if ignore_market_hours or self.market_is_open():
                    try:
                        summary = self.tick()
                        self._log_tick(summary)
                    except Exception:
                        log.exception("Tick failed; continuing")
                else:
                    log.info("Market closed; sleeping")

                if once:
                    return
                time.sleep(interval)
        except KeyboardInterrupt:
            log.info("Stopped by user. %d position(s) left open.", len(self.portfolio.open_positions))

    def _log_tick(self, summary: dict) -> None:
        parts = []
        if summary["closed"]:
            parts.append(f"closed {len(summary['closed'])}")
        if summary["opened"]:
            parts.append(f"opened {len(summary['opened'])}")
        if summary["recorded"]:
            parts.append(f"recorded {summary['recorded']}")
        if summary["replaced"]:
            # Called out separately: a swap shows up as one close and one open,
            # which reads like two unrelated decisions rather than one.
            parts.append(f"replaced {len(summary['replaced'])}")
        if summary["note"]:
            parts.append(summary["note"])
        detail = ", ".join(parts) if parts else "no action"
        log.info(
            "Tick: %s | %d candidate(s) | %d open",
            detail,
            summary["scanned"],
            len(self.portfolio.open_positions),
        )
