"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from .config import AppConfig
from .costs import leg_costs
from .data.nse import NSEClient, NSEError
from .engine.runner import Engine
from .models import OptionType
from .store.ledger import Ledger
from .store.recorder import ChainRecorder, iter_chains
from .strategies import REGISTRY
from .watchlist import describe_sources

console = Console()


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="%H:%M:%S",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def money(value: float) -> str:
    return f"{value:,.0f}"


def compact(value: float) -> str:
    """Large counts as 1.2L / 45k, so option-chain columns stay narrow."""
    if abs(value) >= 100_000:
        return f"{value / 100_000:.1f}L"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.0f}k"
    return f"{value:,.0f}"


def _short_date(value: str | None) -> str:
    """ISO date -> 25-Aug. Ledger records are strings, not date objects."""
    if not value:
        return ""
    try:
        return f"{date.fromisoformat(str(value)[:10]):%d-%b}"
    except ValueError:
        return str(value)


def _short_stamp(value: str | None) -> str:
    """ISO timestamp -> 03-Aug 09:16."""
    if not value:
        return ""
    text = str(value)
    return f"{_short_date(text)} {text[11:16]}".strip()


def signed(value: float) -> str:
    colour = "green" if value >= 0 else "red"
    return f"[{colour}]{value:+,.0f}[/{colour}]"


# ---- commands -----------------------------------------------------------


def cmd_universe(args, config: AppConfig) -> int:
    client = NSEClient(cache_ttl_secs=config.data.cache_ttl_secs)
    data = client.universe()
    console.print(f"[bold]Indices[/bold] ({len(data['indices'])}): {', '.join(data['indices'])}")
    console.print(f"\n[bold]F&O stocks[/bold] ({len(data['stocks'])}):")
    console.print(", ".join(data["stocks"]))
    status = client.market_status()
    console.print(f"\nMarket: [bold]{status['status']}[/bold] (last trade date {status['trade_date']})")
    return 0


def cmd_expiries(args, config: AppConfig) -> int:
    client = NSEClient(cache_ttl_secs=config.data.cache_ttl_secs)
    for symbol in args.symbols:
        try:
            expiries = client.expiries(symbol)
        except NSEError as exc:
            console.print(f"[red]{symbol}: {exc}[/red]")
            continue
        table = Table(title=f"{symbol.upper()} expiries", box=None)
        table.add_column("Expiry")
        table.add_column("DTE", justify="right")
        table.add_column("Lot", justify="right")
        for expiry in expiries[: args.limit]:
            table.add_row(
                f"{expiry:%d-%b-%Y}",
                str((expiry - date.today()).days),
                str(client.lot_sizes.get(symbol, expiry) or "?"),
            )
        console.print(table)
    return 0


def cmd_chain(args, config: AppConfig) -> int:
    client = NSEClient(cache_ttl_secs=config.data.cache_ttl_secs)
    symbol = args.symbol.upper()

    expiry = client.nearest_expiry(symbol, min_days=0, max_days=365)
    if args.expiry:
        expiry = date.fromisoformat(args.expiry)
    if expiry is None:
        console.print(f"[red]No expiry found for {symbol}[/red]")
        return 1

    chain = client.chain(symbol, expiry)
    atm_iv = chain.atm_iv(config.risk_free_rate)
    forward = chain.forward_price(config.risk_free_rate)

    console.print(
        f"[bold]{symbol}[/bold] {expiry:%d-%b-%Y} | spot {chain.underlying_value:,.2f}"
        + (f" | forward {forward:,.2f}" if forward else "")
        + f" | {chain.days_to_expiry}d | lot {chain.lot_size}"
        + (f" | ATM IV {atm_iv * 100:.1f}%" if atm_iv else "")
    )
    pcr = chain.pcr()
    console.print(
        f"PCR {pcr:.2f} | max pain {chain.max_pain():g} | as of {chain.timestamp:%d-%b %H:%M}"
        if pcr
        else ""
    )

    atm = chain.atm_strike
    strikes = [s for s in chain.strikes if abs(s - atm) <= args.width * chain.strike_step]

    table = Table(box=None, header_style="bold")
    for col in ("OI", "IV", "Bid", "Ask", "CALL  strike  PUT", "Bid", "Ask", "IV", "OI"):
        table.add_column(col, justify="right")

    for strike in strikes:
        call, put = chain.pair(strike)
        call_iv = chain.solve_iv(call, config.risk_free_rate) if call else None
        put_iv = chain.solve_iv(put, config.risk_free_rate) if put else None
        style = "bold yellow" if strike == atm else None
        table.add_row(
            compact(call.open_interest) if call else "-",
            f"{call_iv * 100:.1f}" if call_iv else "-",
            f"{call.bid:.2f}" if call else "-",
            f"{call.ask:.2f}" if call else "-",
            f"{strike:g}",
            f"{put.bid:.2f}" if put else "-",
            f"{put.ask:.2f}" if put else "-",
            f"{put_iv * 100:.1f}" if put_iv else "-",
            compact(put.open_interest) if put else "-",
            style=style,
        )
    console.print(table)
    return 0


def cmd_scan(args, config: AppConfig) -> int:
    engine = Engine(config)
    engine.allow_stale = args.ignore_market_hours

    underlyings = [s.upper() for s in args.symbols] if args.symbols else engine.resolve_underlyings()
    rotate = not (args.symbols or args.all)
    shown = underlyings if rotate is False else underlyings[: config.data.symbols_per_tick]

    console.print(
        f"Scanning {len(shown)} of {len(underlyings)} symbol(s) with "
        f"{len(engine.strategies)} strategy(ies)"
        + ("" if rotate else " [--all]")
        + f"...\n"
    )

    results = engine.scan(underlyings, rotate=rotate)
    underlyings = shown
    if not results:
        console.print("[yellow]No strategy produced a candidate.[/yellow]\n")
        _explain_silent(engine, underlyings, triggered=set())
        return 0

    # Same order the engine would fund them in, so the table doubles as a
    # preview of which candidates actually get the capital.
    results = sorted(results, key=lambda r: (not r.actionable, -r.edge))

    table = Table(box=None, header_style="bold")
    for col in (
        "Strategy", "Underlying", "Expiry", "Lots", "Net", "Max loss",
        "POP", "EV", "Breakevens", "Status",
    ):
        table.add_column(col)

    for result in results:
        p, d, o = result.proposal, result.decision, result.outcome
        net = p.net_debit
        table.add_row(
            p.strategy,
            p.underlying,
            f"{p.expiry:%d-%b}",
            str(d.lots) if d.approved else "-",
            f"{'DR' if net > 0 else 'CR'} {money(abs(net))}",
            money(p.max_loss) if p.max_loss is not None else "[red]undefined[/red]",
            f"{o.win_probability * 100:.0f}%" if o else "[dim]-[/dim]",
            signed(o.expected_value) if o else "[dim]-[/dim]",
            " / ".join(f"{b:,.0f}" for b in p.breakevens) or "-",
            "[green]approved[/green]" if d.approved else f"[yellow]{d.reason}[/yellow]",
        )
    console.print(table)
    console.print(
        "[dim]POP = chance of profit at expiry. EV is measured against the "
        "market's own pricing, so it shows spread paid and skew captured, not "
        "forecast profit.[/dim]"
    )

    for result in results:
        console.print(f"\n[dim]{result.proposal.label()}[/dim]: {result.proposal.rationale}")
        if result.outcome:
            console.print(f"    [dim]{result.outcome}[/dim]")
        for leg in result.proposal.legs:
            console.print(f"    {leg.label()} @ {leg.entry_price:.2f}")

    # An enabled strategy that quietly produces nothing looks identical to one
    # that is broken, so account for every pairing that did not appear above.
    triggered = {(r.proposal.underlying, r.proposal.strategy) for r in results}
    expected = {(u, s.name) for u in underlyings for s in engine.strategies}
    if expected - triggered:
        console.print("\n[bold]Not triggered[/bold]")
        _explain_silent(engine, underlyings, triggered)
    return 0


def _explain_silent(
    engine: Engine, underlyings: list[str], triggered: set[tuple[str, str]]
) -> None:
    """Show why each enabled strategy produced nothing."""
    for symbol in underlyings:
        silent = [s for s in engine.strategies if (symbol, s.name) not in triggered]
        if not silent:
            continue

        stats = engine.iv_history.stats(symbol)
        history = (
            f"{stats['count']} IV samples"
            + ("" if stats["ready"] else ", not enough for IV rank yet")
            if stats
            else "no IV history yet"
        )
        console.print(f"  [bold]{symbol}[/bold] ({history})")

        for strategy in silent:
            chain = engine.chain_for(symbol, strategy)
            if chain is None:
                console.print(
                    f"    [dim]{strategy.name}: no expiry inside its "
                    f"{strategy.param('min_dte')}-{strategy.param('max_dte')}d window[/dim]"
                )
                continue
            ctx = engine.context_for(chain)
            reason = strategy.gate(ctx) or "passed gates, but no acceptable strikes"
            console.print(
                f"    [dim]{strategy.name} ({chain.expiry:%d-%b}, {chain.days_to_expiry}d, "
                f"IV {(ctx.atm_iv or 0) * 100:.1f}%): {reason}[/dim]"
            )


def cmd_run(args, config: AppConfig) -> int:
    if config.execution.mode == "live":
        console.print("[red]Live mode has no broker adapter wired in. Use paper mode.[/red]")
        return 1

    engine = Engine(config)
    engine.run(once=args.once, ignore_market_hours=args.ignore_market_hours)
    return 0


def _exit_cost_estimate(position, marks: dict, config: AppConfig) -> float:
    """Charges still owed to close this position at current marks.

    Unrealised P&L is gross, but these rupees are already committed - the
    position cannot be turned into cash without paying them. Leaving them out
    would overstate every open trade by roughly a round trip's brokerage, STT
    and GST.
    """
    total = 0.0
    for leg in position.legs:
        price = marks.get((leg.strike, leg.option_type.value))
        if price is None:
            continue
        total += leg_costs(
            price, leg.quantity, leg.side.opposite, config.execution.brokerage_per_order
        ).total
    return total


def cmd_positions(args, config: AppConfig) -> int:
    engine = Engine(config)
    positions = engine.portfolio.open_positions
    gross_total = entry_costs = exit_estimate = 0.0

    if positions:
        table = Table(title="Open positions", box=None, header_style="bold")
        for col in (
            "ID", "Strategy", "Underlying", "Expiry", "DTE", "Net", "P&L", "POP", "Opened"
        ):
            table.add_column(col)

        net_total = 0.0
        unpriced = 0

        for position in positions:
            chain = engine.chain(position.underlying, position.expiry)
            marks = {}
            if chain:
                for leg in position.legs:
                    quote = chain.get(leg.strike, leg.option_type)
                    if quote:
                        marks[(leg.strike, leg.option_type.value)] = quote.mid
            pnl = position.unrealized_pnl(marks) if marks else 0.0

            net_total += position.net_debit
            entry_costs += position.entry_costs
            if marks:
                gross_total += pnl
                exit_estimate += _exit_cost_estimate(position, marks, config)
            else:
                unpriced += 1

            table.add_row(
                position.id,
                position.strategy,
                position.underlying,
                f"{position.expiry:%d-%b}",
                str(position.days_to_expiry()),
                money(position.net_debit),
                signed(pnl) if marks else "[dim]no mark[/dim]",
                _pop_drift(position, engine.outcome_now(position)),
                f"{position.opened_at:%d-%b %H:%M}",
            )

        table.add_section()
        table.add_row(
            "", f"[bold]{len(positions)} open[/bold]", "", "", "",
            f"[bold]{money(net_total)}[/bold]",
            f"[bold]{signed(gross_total)}[/bold]",
            "", "",
        )
        console.print(table)
        console.print(
            "[dim]POP is entry -> now. It drifts on its own: every quiet day "
            "lifts a short structure's odds and lowers a long one's.[/dim]"
        )
        if unpriced:
            console.print(
                f"[yellow]{unpriced} position(s) could not be marked; the totals "
                f"below exclude them.[/yellow]"
            )
    else:
        console.print("[dim]No open positions.[/dim]")

    if positions:
        exposure = engine.book_exposure()
        limits = config.risk
        vega_limit = limits.capital * limits.max_net_vega_pct / 100.0
        delta_limit = limits.capital * limits.max_net_delta_pct / 100.0

        def against(value: float, limit: float) -> str:
            if limit <= 0:
                return "[dim]no limit[/dim]"
            used = abs(value) / limit * 100
            colour = "red" if used > 100 else "yellow" if used > 75 else "green"
            return f"[{colour}]{used:.0f}% of {money(limit)}[/{colour}]"

        console.print(
            f"\n[bold]Exposure[/bold]  {exposure}"
            + (f"  [yellow]({exposure.unpriced} unpriced)[/yellow]" if exposure.unpriced else "")
        )
        console.print(
            f"  net vega  {against(exposure.vega, vega_limit)}"
            f"   net delta  {against(exposure.delta, delta_limit)}"
        )

    stats = engine.portfolio.stats()

    # Realized P&L is already net of entry and exit charges, while a mark is
    # gross of both. Adding the two straight together would silently mix the
    # measures and flatter the book, so the open side is netted down here.
    net_unrealized = gross_total - entry_costs - exit_estimate
    total = stats["realized_pnl"] + net_unrealized

    console.print(
        f"\nOpen {len(positions)} | mark {signed(gross_total)} "
        f"| costs {money(entry_costs)} paid + {money(exit_estimate)} to exit "
        f"| unrealized {signed(net_unrealized)}"
    )
    console.print(
        f"Closed {stats['closed']} | win rate {stats['win_rate']:.0f}% "
        f"| realized {signed(stats['realized_pnl'])}"
    )
    console.print(
        f"[bold]Total P&L {signed(total)}[/bold] "
        f"| {total / config.risk.capital * 100:+.2f}% of capital "
        f"| deployed {money(stats['deployed'])}"
    )
    summary = engine.broker.summary() if hasattr(engine.broker, "summary") else {}
    if summary:
        console.print(
            f"Paper cash {money(summary['cash'])} | margin blocked "
            f"{money(summary['blocked_margin'])} | available {money(summary['available'])}"
        )
    return 0


def _pop_drift(position, current) -> str:
    """Entry POP against current POP, coloured by which way it moved.

    Positions opened before probability was recorded have no entry figure, so
    they show the current one alone rather than a misleading zero.
    """
    entry = position.meta.get("entry_pop")
    now = current.win_probability if current else None
    if now is None:
        return f"{entry * 100:.0f}% [dim]-> ?[/dim]" if entry else "[dim]-[/dim]"
    return _drift_text(entry, now)


def _resolve_trade_id(trades: dict, wanted: str) -> str | None:
    """Match a trade id, accepting a unique prefix.

    Ids are 12 hex characters and get copied off a terminal by eye, so an exact
    match is a poor requirement. An ambiguous prefix is reported rather than
    resolved arbitrarily - picking one of two trades silently is the worst
    possible answer here.
    """
    wanted = wanted.strip().lower()
    if wanted in trades:
        return wanted

    matches = [tid for tid in trades if tid.startswith(wanted)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        console.print(f"[red]No trade with id {wanted!r}.[/red]")
        console.print("[dim]Run `option-trading trades` to list them.[/dim]")
        return None

    console.print(f"[yellow]{wanted!r} matches {len(matches)} trades:[/yellow]")
    for tid in matches:
        row = trades[tid]
        console.print(f"  {tid}  {row.get('strategy')} {row.get('underlying')}")
    return None


def _show_trade(
    config: AppConfig, trades: dict, events: list[dict], wanted: str, as_json: bool = False
) -> int:
    """Everything recorded about one trade, plus a live mark if it is open."""
    trade_id = _resolve_trade_id(trades, wanted)
    if trade_id is None:
        return 1

    row = trades[trade_id]
    if as_json:
        console.print_json(data=row)
        return 0

    is_open = row.get("status", "OPEN").upper() == "OPEN"
    net = float(row.get("net_debit", 0.0))

    console.print(
        f"\n[bold]{row.get('strategy')} {row.get('underlying')} "
        f"{_short_date(row.get('expiry'))}[/bold]  [dim]{trade_id}[/dim]"
    )
    if row.get("meta", {}).get("rationale"):
        console.print(f"[dim]{row['meta']['rationale']}[/dim]")

    # Marks come from the live chain, so an open trade is only priced when the
    # data source can be reached. A closed one needs no network at all.
    marks: dict[tuple[float, str], float] = {}
    current = None
    position = None
    if is_open:
        try:
            engine = Engine(config)
            position = engine.portfolio.find(trade_id)
            if position is not None:
                chain = engine.chain(position.underlying, position.expiry)
                if chain:
                    for leg in position.legs:
                        quote = chain.get(leg.strike, leg.option_type)
                        if quote:
                            marks[(leg.strike, leg.option_type.value)] = quote.mid
                current = engine.outcome_now(position)
        except NSEError as exc:
            console.print(f"[yellow]Could not price it live: {exc}[/yellow]")

    summary = Table(box=None, show_header=False)
    summary.add_column(style="dim")
    summary.add_column()
    summary.add_row("Status", "open" if is_open else row.get("status", "").lower())
    summary.add_row("Opened", _short_stamp(row.get("opened_at")))
    if row.get("closed_at"):
        summary.add_row("Closed", _short_stamp(row.get("closed_at")))
        summary.add_row("Exit reason", row.get("exit_reason", ""))
    summary.add_row("Entry spot", f"{float(row.get('entry_underlying', 0)):,.2f}")
    summary.add_row("Net", f"{'debit' if net > 0 else 'credit'} {money(abs(net))}")
    summary.add_row("Entry costs", money(float(row.get("entry_costs", 0.0))))
    if not is_open:
        summary.add_row("Exit costs", money(float(row.get("exit_costs", 0.0))))
        summary.add_row("Realized P&L", signed(float(row.get("realized_pnl", 0.0))))
    summary.add_row("Target / stop", f"{row.get('target_pct')}% / {row.get('stop_pct')}%")

    entry_pop = row.get("meta", {}).get("entry_pop")
    if entry_pop is not None or current is not None:
        summary.add_row(
            "POP",
            _drift_text(entry_pop, current.win_probability if current else None),
        )
    console.print(summary)

    legs = Table(title="Legs", box=None, header_style="bold", title_justify="left")
    for col in ("Side", "Strike", "Type", "Qty", "Entry", "Exit" if not is_open else "Mark"):
        legs.add_column(col)
    for leg in row.get("legs", []):
        quantity = int(leg.get("lots", 0)) * int(leg.get("lot_size", 0))
        mark = marks.get((float(leg.get("strike", 0)), leg.get("option_type")))
        closing = leg.get("exit_price") or mark or 0.0
        legs.add_row(
            leg.get("side", ""),
            f"{float(leg.get('strike', 0)):g}",
            leg.get("option_type", ""),
            f"{leg.get('lots')}x{leg.get('lot_size')} = {quantity:,}",
            f"{float(leg.get('entry_price', 0.0)):.2f}",
            f"{closing:.2f}" if closing else "[dim]-[/dim]",
        )
    console.print(legs)

    if marks and position is not None:
        console.print(f"Unrealized P&L {signed(position.unrealized_pnl(marks))}")

    # The event log can hold more than the two records folded into the row
    # above, and the order they happened in is part of the answer.
    console.print("\n[bold]Ledger[/bold]")
    for event in events:
        if event.get("position", {}).get("id") != trade_id:
            continue
        detail = event.get("position", {}).get("exit_reason", "")
        console.print(
            f"  {event.get('ts', '')[:16].replace('T', ' ')}  "
            f"{event.get('event', ''):<6}{detail}"
        )
    return 0


def _drift_text(entry: float | None, now: float | None) -> str:
    if entry is None and now is None:
        return "[dim]-[/dim]"
    if now is None:
        return f"{entry * 100:.0f}% [dim]at entry[/dim]"
    if entry is None:
        return f"[dim]? -> [/dim]{now * 100:.0f}%"
    colour = "green" if now >= entry else "red"
    return f"{entry * 100:.0f}% [{colour}]-> {now * 100:.0f}%[/{colour}]"


def cmd_trades(args, config: AppConfig) -> int:
    """Full trade history from the append-only ledger.

    `positions` shows the current book only. This reads trades.jsonl, so it
    still shows a trade that was closed weeks ago and has long since left
    positions.json.
    """
    ledger = Ledger(config.state_path)
    events = ledger.events()
    if not events:
        console.print(
            f"[dim]No trades recorded yet ({ledger.trades_path} is empty or missing).[/dim]"
        )
        return 0

    if args.events:
        table = Table(title="Ledger events", box=None, header_style="bold")
        for col in ("Time", "Event", "ID", "Strategy", "Underlying", "Detail"):
            table.add_column(col)
        for event in events[-args.limit :] if args.limit else events:
            position = event.get("position", {})
            detail = event.get("reason") or position.get("exit_reason", "")
            table.add_row(
                event.get("ts", "")[:16].replace("T", " "),
                event.get("event", ""),
                position.get("id", ""),
                position.get("strategy", ""),
                position.get("underlying", ""),
                detail,
            )
        console.print(table)
        return 0

    # One row per trade, not per event: an OPEN followed by its CLOSE is a
    # single round trip, and the CLOSE record carries the full final state.
    trades: dict[str, dict] = {}
    for event in events:
        position = event.get("position")
        if not position or "id" not in position:
            continue
        trade_id = position["id"]
        if event.get("event") == "CLOSE":
            trades[trade_id] = position
        else:
            trades.setdefault(trade_id, position)

    if args.trade_id:
        return _show_trade(config, trades, events, args.trade_id, as_json=args.json)

    rows = list(trades.values())
    if args.underlying:
        wanted = {u.upper() for u in args.underlying}
        rows = [r for r in rows if r.get("underlying") in wanted]
    if args.strategy:
        wanted = {s.lower() for s in args.strategy}
        rows = [r for r in rows if r.get("strategy", "").lower() in wanted]
    if args.status:
        rows = [r for r in rows if r.get("status", "OPEN").upper() == args.status.upper()]

    rows.sort(key=lambda r: r.get("opened_at", ""))
    total = len(rows)
    if args.limit and total > args.limit:
        rows = rows[-args.limit :]

    if not rows:
        console.print("[dim]No trades match those filters.[/dim]")
        return 0

    if args.json:
        console.print_json(data=rows)
        return 0

    table = Table(title=f"Trades ({total})", box=None, header_style="bold")
    for col in ("ID", "Strategy", "Underlying", "Expiry", "Opened", "Closed", "Net", "P&L", "Exit"):
        table.add_column(col, no_wrap=True)

    realized = 0.0
    wins = closed = 0
    for row in rows:
        status = row.get("status", "OPEN").upper()
        is_closed = status != "OPEN"
        pnl = float(row.get("realized_pnl", 0.0))
        if is_closed:
            closed += 1
            realized += pnl
            wins += pnl > 0
        table.add_row(
            row.get("id", ""),
            row.get("strategy", ""),
            row.get("underlying", ""),
            _short_date(row.get("expiry")),
            _short_stamp(row.get("opened_at")),
            _short_stamp(row.get("closed_at")),
            money(float(row.get("net_debit", 0.0))),
            signed(pnl) if is_closed else "[dim]open[/dim]",
            row.get("exit_reason", "") if is_closed else "",
        )
        if args.legs:
            for leg in row.get("legs", []):
                entry = float(leg.get("entry_price", 0.0))
                exit_price = float(leg.get("exit_price", 0.0))
                priced = f"{entry:.2f}" + (f" -> {exit_price:.2f}" if exit_price else "")
                table.add_row(
                    "",
                    f"[dim]  {leg.get('side', '')} {leg.get('lots', 0)}x{leg.get('lot_size', 0)}[/dim]",
                    f"[dim]{leg.get('strike', 0):g} {leg.get('option_type', '')}[/dim]",
                    "",
                    f"[dim]{priced}[/dim]",
                    "",
                    "",
                    "",
                    "",
                )

    console.print(table)
    open_count = len(rows) - closed
    win_rate = (wins / closed * 100) if closed else 0.0
    console.print(
        f"\n{open_count} open | {closed} closed | win rate {win_rate:.0f}% "
        f"| realized {signed(realized)}"
    )
    if total > len(rows):
        console.print(f"[dim]Showing the last {len(rows)} of {total}; --limit 0 for all.[/dim]")
    return 0


PNL_GROUPINGS = {
    "day": lambda p: f"{p.closed_at:%Y-%m-%d}",
    "month": lambda p: f"{p.closed_at:%Y-%m}",
    "year": lambda p: f"{p.closed_at:%Y}",
    "strategy": lambda p: p.strategy,
    "underlying": lambda p: p.underlying,
}


def cmd_pnl(args, config: AppConfig) -> int:
    """Realized P&L statement, grouped however you ask for it.

    Realized only. Open positions are marks, not money, and folding an
    unsettled mark into a period's result would let a number change after the
    period closed. They are reported separately underneath.
    """
    ledger = Ledger(config.state_path)
    closed = [p for p in ledger.closed_positions() if p.closed_at]

    if args.year:
        closed = [p for p in closed if p.closed_at.year == args.year]
    if args.underlying:
        wanted = {u.upper() for u in args.underlying}
        closed = [p for p in closed if p.underlying in wanted]

    if not closed:
        console.print("[dim]No closed trades to report on yet.[/dim]")
        console.print(
            "[dim]P&L is realized-only, so a trade counts once it is settled. "
            "`positions` shows what is still open.[/dim]"
        )
        return 0

    key = PNL_GROUPINGS[args.by]
    buckets: dict[str, list] = {}
    for position in closed:
        buckets.setdefault(key(position), []).append(position)

    table = Table(
        title=f"Realized P&L by {args.by}", box=None, header_style="bold",
        title_justify="left",
    )
    table.add_column(args.by.title())
    for col in ("Trades", "Won", "Win %", "Gross", "Costs", "Net", "Best", "Worst"):
        table.add_column(col, justify="right")

    def add(label: str, group: list, style: str | None = None) -> None:
        wins = [p for p in group if p.realized_pnl > 0]
        net = sum(p.realized_pnl for p in group)
        costs = sum(p.entry_costs + p.exit_costs for p in group)
        table.add_row(
            label,
            str(len(group)),
            str(len(wins)),
            f"{100.0 * len(wins) / len(group):.0f}%",
            # Realized is net of charges, so gross has to add them back rather
            # than being summed from a separate field that does not exist.
            money(net + costs),
            money(costs),
            signed(net),
            signed(max(p.realized_pnl for p in group)),
            signed(min(p.realized_pnl for p in group)),
            style=style,
        )

    for label in sorted(buckets):
        add(label, buckets[label])
    table.add_section()
    add("All", closed, style="bold")
    console.print(table)

    # Costs deserve their own line: on multi-leg structures they are routinely
    # the difference between a winning and a losing month.
    total_costs = sum(p.entry_costs + p.exit_costs for p in closed)
    net = sum(p.realized_pnl for p in closed)
    if total_costs:
        console.print(
            f"\n[dim]Charges came to {money(total_costs)}, "
            f"{abs(total_costs / (net + total_costs) * 100):.0f}% of gross.[/dim]"
            if net + total_costs
            else f"\n[dim]Charges came to {money(total_costs)}.[/dim]"
        )

    open_positions = Ledger(config.state_path).load_positions()
    if open_positions:
        console.print(
            f"[dim]{len(open_positions)} position(s) still open and not counted "
            f"here; see `positions` for their marks.[/dim]"
        )
    return 0


def cmd_termstructure(args, config: AppConfig) -> int:
    """ATM IV across expiries, per underlying."""
    engine = Engine(config)
    symbols = [s.upper() for s in args.symbols] if args.symbols else engine.resolve_underlyings()

    table = Table(title="Volatility term structure", box=None, header_style="bold",
                  title_justify="left")
    table.add_column("Underlying")
    for col in ("Front", "Back", "Slope", "Front/Back", "Shape"):
        table.add_column(col, justify="right")

    inverted = []
    for symbol in symbols:
        structure = engine.term_structure(symbol, limit=args.expiries)
        if structure is None or structure.slope is None:
            table.add_row(symbol, "[dim]only one expiry[/dim]", "", "", "", "")
            continue

        shape = structure.shape()
        colour = {"backwardation": "red", "contango": "green"}.get(shape, "yellow")
        if structure.is_inverted:
            inverted.append(symbol)

        table.add_row(
            symbol,
            f"{structure.front.days}d {structure.front.iv * 100:.1f}%",
            f"{structure.back.days}d {structure.back.iv * 100:.1f}%",
            f"{structure.slope:+.1f}pt",
            f"{structure.ratio:.2f}x",
            f"[{colour}]{shape}[/{colour}]",
        )
    console.print(table)

    console.print(
        "\n[dim]Contango (back IV above front) is the ordinary shape. "
        "Backwardation means the market has priced something dated - earnings, "
        "a policy decision - and selling front premium into it is selling the "
        "risk that is elevated for a reason.[/dim]"
    )
    if inverted:
        console.print(f"[yellow]Inverted: {', '.join(inverted)}[/yellow]")
    return 0


def cmd_recordings(args, config: AppConfig) -> int:
    """What chain history has been archived so far."""
    recorder = ChainRecorder(config.recordings_path, enabled=config.data.record_chains)
    days = recorder.days()

    if not days:
        console.print(f"[dim]Nothing recorded yet in {recorder.dir}.[/dim]")
        if not config.data.record_chains:
            console.print(
                "[yellow]Recording is off (data.record_chains). NSE keeps no "
                "option-chain history, so days not recorded are gone.[/yellow]"
            )
        return 0

    table = Table(title="Recorded chain history", box=None, header_style="bold",
                  title_justify="left")
    for col in ("Date", "Snapshots", "Symbols", "Size"):
        table.add_column(col, justify="right")
    table.columns[0].justify = "left"

    total_snapshots = total_bytes = 0
    for day in days:
        chains = list(iter_chains(recorder.dir, day))
        size = recorder.path_for(day).stat().st_size
        total_snapshots += len(chains)
        total_bytes += size
        table.add_row(
            f"{day:%Y-%m-%d}",
            f"{len(chains):,}",
            f"{len({c.underlying for c in chains})}",
            f"{size / 1024:,.0f} KB",
        )

    table.add_section()
    table.add_row(
        f"[bold]{len(days)} day(s)[/bold]",
        f"[bold]{total_snapshots:,}[/bold]",
        "",
        f"[bold]{total_bytes / 1024 / 1024:.1f} MB[/bold]",
    )
    console.print(table)

    if len(days) > 1:
        span = (days[-1] - days[0]).days + 1
        console.print(
            f"\n[dim]{days[0]:%d-%b} to {days[-1]:%d-%b} ({span} calendar days), "
            f"averaging {total_bytes / len(days) / 1024 / 1024:.1f} MB per "
            f"recorded day.[/dim]"
        )
    return 0


def cmd_watchlist(args, config: AppConfig) -> int:
    engine = Engine(config)

    console.print("[bold]Sources[/bold]")
    for token, description in describe_sources(config.underlyings, config.base_dir):
        console.print(f"  {token}  [dim]{description}[/dim]")

    symbols = engine.resolve_underlyings()
    console.print(f"\n[bold]Resolved:[/bold] {len(symbols)} symbol(s)")
    console.print(", ".join(symbols))

    budget = config.data.symbols_per_tick
    if budget and len(symbols) > budget:
        ticks = -(-len(symbols) // budget)
        console.print(
            f"\n[dim]{budget} scanned per tick, so a full sweep takes {ticks} ticks "
            f"(~{ticks * config.data.poll_interval_secs / 60:.0f} min at the current "
            f"poll interval). Open positions are managed every tick regardless.[/dim]"
        )

    # A typo or a delisted name would otherwise fail quietly, one warning per tick.
    if not args.no_validate:
        try:
            known = set(sum(engine.client.universe().values(), []))
            unknown = [s for s in symbols if s not in known]
            if unknown:
                console.print(
                    f"\n[red]Not in NSE's F&O universe:[/red] {', '.join(unknown)}"
                )
                return 1
            console.print("\n[green]All symbols valid.[/green]")
        except NSEError as exc:
            console.print(f"\n[yellow]Could not validate against NSE: {exc}[/yellow]")
    return 0


def cmd_liquidity(args, config: AppConfig) -> int:
    """Rank underlyings by measured ATM liquidity."""
    engine = Engine(config)
    client = engine.client

    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    elif args.universe:
        universe = client.universe()
        symbols = universe["indices"] + universe["stocks"]
    else:
        symbols = engine.resolve_underlyings()

    console.print(f"Measuring {len(symbols)} symbol(s) (~{len(symbols) * 0.5 / 60:.1f} min)...\n")

    rows = []
    for symbol in symbols:
        try:
            expiries = client.expiries(symbol)
            if not expiries:
                continue
            chain = client.chain(symbol, expiries[0])
            call, put = chain.pair(chain.atm_strike)
            if call is None or put is None:
                continue
            spread = max(call.spread_pct, put.spread_pct)
            if spread == float("inf"):
                continue
            iv = chain.atm_iv(config.risk_free_rate)
            rows.append(
                {
                    "symbol": symbol,
                    "spread": spread,
                    "oi": min(call.open_interest, put.open_interest),
                    "volume": min(call.volume, put.volume),
                    "iv": (iv or 0) * 100,
                    "notional": chain.underlying_value * chain.lot_size,
                }
            )
        except (NSEError, Exception):
            continue

    passing = [
        r for r in rows
        if r["spread"] <= args.max_spread and r["oi"] >= args.min_oi and r["volume"] >= args.min_volume
    ]
    passing.sort(key=lambda r: (r["spread"], -r["oi"]))
    top = passing[: args.top]

    table = Table(box=None, header_style="bold")
    for col in ("Symbol", "Spread %", "Min OI", "Min Vol", "IV %", "Lot value"):
        table.add_column(col, justify="right")
    for r in top:
        table.add_row(
            r["symbol"],
            f"{r['spread']:.2f}",
            compact(r["oi"]),
            compact(r["volume"]),
            f"{r['iv']:.1f}",
            compact(r["notional"]),
        )
    console.print(table)
    console.print(
        f"\n{len(passing)} of {len(rows)} measured passed "
        f"(spread<={args.max_spread}%, OI>={args.min_oi}, vol>={args.min_volume})"
    )

    if args.write:
        path = Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# Generated by `option-trading liquidity` on {date.today():%d-%b-%Y}.",
            f"# {len(passing)} of {len(rows)} symbols passed spread<={args.max_spread}%, "
            f"OI>={args.min_oi}, volume>={args.min_volume}.",
            "",
            "symbols:",
        ]
        for r in top:
            lines.append(f"  - name: {r['symbol']}")
            lines.append(
                f"    note: spread {r['spread']:.2f}%, IV {r['iv']:.0f}%, "
                f"lot value ~{r['notional'] / 100000:.1f}L"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.print(f"[green]Wrote {len(top)} symbols to {path}[/green]")

    return 0


def cmd_strategies(args, config: AppConfig) -> int:
    table = Table(box=None, header_style="bold")
    table.add_column("Name")
    table.add_column("Enabled")
    table.add_column("Description")
    for name, cls in sorted(REGISTRY.items()):
        configured = config.strategy(name)
        enabled = configured.enabled if configured else False
        table.add_row(
            name,
            "[green]yes[/green]" if enabled else "[dim]no[/dim]",
            cls.description,
        )
    console.print(table)

    if args.params:
        for name, cls in sorted(REGISTRY.items()):
            console.print(f"\n[bold]{name}[/bold] defaults:")
            for key, value in cls.default_params.items():
                console.print(f"    {key}: {value}")
    return 0


# ---- entry point --------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="option-trading",
        description="Automated NSE option trading engine (paper mode).",
    )
    parser.add_argument("-c", "--config", default="config.yaml", help="path to config YAML")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("universe", help="list tradable F&O symbols")
    p.set_defaults(func=cmd_universe)

    p = sub.add_parser("expiries", help="show expiries and lot sizes")
    p.add_argument("symbols", nargs="+")
    p.add_argument("--limit", type=int, default=8)
    p.set_defaults(func=cmd_expiries)

    p = sub.add_parser("chain", help="print an option chain around ATM")
    p.add_argument("symbol")
    p.add_argument("--expiry", help="ISO date; defaults to the nearest expiry")
    p.add_argument("--width", type=int, default=8, help="strikes to show each side of ATM")
    p.set_defaults(func=cmd_chain)

    p = sub.add_parser("scan", help="evaluate strategies without trading")
    p.add_argument("symbols", nargs="*", help="defaults to config underlyings")
    p.add_argument(
        "--all",
        action="store_true",
        help="scan the whole universe instead of one tick's slice (slow)",
    )
    p.add_argument(
        "--ignore-market-hours",
        action="store_true",
        help="evaluate against the last snapshot even when it is stale",
    )
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("run", help="run the engine loop")
    p.add_argument("--once", action="store_true", help="run a single tick and exit")
    p.add_argument(
        "--ignore-market-hours",
        action="store_true",
        help="tick even when the market is closed (uses the last snapshot)",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("positions", help="show the open book and performance")
    p.set_defaults(func=cmd_positions)

    p = sub.add_parser("trades", help="show every trade ever recorded, open and closed")
    p.add_argument(
        "trade_id",
        nargs="?",
        help="show one trade in full; a unique id prefix is enough",
    )
    p.add_argument("-u", "--underlying", action="append", help="filter by symbol (repeatable)")
    p.add_argument("-s", "--strategy", action="append", help="filter by strategy (repeatable)")
    p.add_argument("--status", choices=["open", "closed"], help="filter by status")
    p.add_argument("--legs", action="store_true", help="expand each trade's legs")
    p.add_argument("--events", action="store_true", help="raw chronological ledger events")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--limit", type=int, default=50, help="most recent N; 0 for all")
    p.set_defaults(func=cmd_trades)

    p = sub.add_parser("pnl", help="realized P&L statement by month, year or strategy")
    p.add_argument(
        "--by",
        choices=sorted(PNL_GROUPINGS),
        default="month",
        help="grouping (default: month)",
    )
    p.add_argument("--year", type=int, help="restrict to one calendar year")
    p.add_argument("-u", "--underlying", action="append", help="restrict to a symbol")
    p.set_defaults(func=cmd_pnl)

    p = sub.add_parser("termstructure", help="ATM IV across expiries per underlying")
    p.add_argument("symbols", nargs="*", help="defaults to the configured watchlist")
    p.add_argument("--expiries", type=int, default=4, help="how many expiries to measure")
    p.set_defaults(func=cmd_termstructure)

    p = sub.add_parser("recordings", help="show archived chain history for backtesting")
    p.set_defaults(func=cmd_recordings)

    p = sub.add_parser("strategies", help="list available strategies")
    p.add_argument("--params", action="store_true", help="also show default parameters")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("watchlist", help="show and validate the resolved symbol list")
    p.add_argument("--no-validate", action="store_true", help="skip the NSE lookup")
    p.set_defaults(func=cmd_watchlist)

    p = sub.add_parser("liquidity", help="rank underlyings by measured ATM liquidity")
    p.add_argument("symbols", nargs="*", help="defaults to the configured watchlist")
    p.add_argument("--universe", action="store_true", help="measure every F&O symbol (slow)")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--max-spread", type=float, default=2.0)
    p.add_argument("--min-oi", type=int, default=500)
    p.add_argument("--min-volume", type=int, default=500)
    p.add_argument("--write", help="write the ranked result to a watchlist file")
    p.set_defaults(func=cmd_liquidity)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    config = AppConfig.load(args.config)

    try:
        return args.func(args, config)
    except NSEError as exc:
        console.print(f"[red]NSE data error:[/red] {exc}")
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
