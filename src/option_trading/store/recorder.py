"""Durable archive of the option chains the engine saw.

Every parameter in this project is currently a plausible guess - IV rank
thresholds, breakeven ratios, target and stop percentages - because there is
nothing to test them against. NSE publishes no historical option chain, and
paid vendors want real money for it. The only way to get a backtestable
history is to start keeping one.

This is deliberately the cheapest possible thing that makes that history
exist: append the chains already fetched for a tick to a gzipped JSONL file,
one line per chain snapshot. No schema migrations, no database, no extra
network calls. Recording a day costs a few megabytes; not recording it loses
that day permanently.

Snapshots are deduplicated on NSE's own `timestamp`, which only advances when
the exchange publishes a new one. Polling faster than NSE updates therefore
costs nothing, and a rotation that revisits a symbol mid-tick does not write
it twice.

Read back with `iter_chains`, which reconstructs real OptionChain objects - so
a replay harness can drive the engine from disk exactly as the live client
drives it now.
"""

from __future__ import annotations

import gzip
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

from ..data.chain import OptionChain
from ..models import OptionQuote, OptionType

log = logging.getLogger(__name__)

SCHEMA = 1
"""Bumped only on a breaking layout change. Readers skip lines they cannot
parse rather than refusing the whole file, since a partial history is still
worth more than none."""


def quote_to_dict(quote: OptionQuote) -> dict:
    return {
        "k": quote.strike,
        "t": quote.option_type.value,
        "last": quote.last,
        "bid": quote.bid,
        "ask": quote.ask,
        "bq": quote.bid_qty,
        "aq": quote.ask_qty,
        "oi": quote.open_interest,
        "oic": quote.oi_change,
        "vol": quote.volume,
        "iv": quote.iv_nse,
    }


def chain_to_dict(chain: OptionChain) -> dict:
    """Everything needed to rebuild the chain, and nothing derived.

    Greeks, IV and the forward are all recomputed on read: storing them would
    freeze today's model into the archive, so improving the pricing code later
    could never be tested against history.
    """
    return {
        "v": SCHEMA,
        "u": chain.underlying,
        "spot": chain.underlying_value,
        "exp": chain.expiry.isoformat(),
        "ts": chain.timestamp.isoformat(),
        "lot": chain.lot_size,
        "idx": chain.is_index,
        "q": [quote_to_dict(q) for q in chain.quotes.values()],
    }


def chain_from_dict(data: dict) -> OptionChain:
    expiry = date.fromisoformat(data["exp"])
    timestamp = datetime.fromisoformat(data["ts"])
    underlying = data["u"]
    spot = float(data["spot"])

    quotes: dict[tuple[float, str], OptionQuote] = {}
    for row in data.get("q", []):
        option_type = OptionType(row["t"])
        quote = OptionQuote(
            underlying=underlying,
            expiry=expiry,
            strike=float(row["k"]),
            option_type=option_type,
            last=float(row.get("last", 0.0)),
            bid=float(row.get("bid", 0.0)),
            ask=float(row.get("ask", 0.0)),
            bid_qty=int(row.get("bq", 0)),
            ask_qty=int(row.get("aq", 0)),
            open_interest=int(row.get("oi", 0)),
            oi_change=int(row.get("oic", 0)),
            volume=int(row.get("vol", 0)),
            iv_nse=float(row.get("iv", 0.0)),
            underlying_value=spot,
            timestamp=timestamp,
        )
        quotes[(quote.strike, option_type.value)] = quote

    return OptionChain(
        underlying=underlying,
        underlying_value=spot,
        expiry=expiry,
        timestamp=timestamp,
        lot_size=int(data.get("lot", 0)),
        quotes=quotes,
        is_index=bool(data.get("idx", True)),
    )


class ChainRecorder:
    """Appends chain snapshots to one gzipped file per day."""

    def __init__(self, directory: str | Path, enabled: bool = True) -> None:
        self.dir = Path(directory)
        self.enabled = enabled
        self._seen: dict[tuple[str, str], str] = {}
        self._day: date | None = None
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, day: date) -> Path:
        return self.dir / f"{day:%Y-%m-%d}.jsonl.gz"

    def record(self, chains) -> int:
        """Archive any chain whose NSE timestamp we have not already stored.

        Returns the number of snapshots written. Never raises: losing a
        recording is a nuisance, but taking the trading loop down with it
        would be a far worse trade.
        """
        if not self.enabled or not chains:
            return 0

        today = date.today()
        if self._day != today:
            # A fresh day gets a fresh dedupe map, so an unchanged overnight
            # snapshot is still written once as that day's opening state.
            self._seen.clear()
            self._day = today

        pending = []
        for chain in chains:
            if chain is None or not chain.quotes:
                continue
            key = (chain.underlying, chain.expiry.isoformat())
            stamp = chain.timestamp.isoformat()
            if self._seen.get(key) == stamp:
                continue
            self._seen[key] = stamp
            pending.append(chain)

        if not pending:
            return 0

        try:
            with gzip.open(self.path_for(today), "at", encoding="utf-8") as handle:
                for chain in pending:
                    handle.write(json.dumps(chain_to_dict(chain), separators=(",", ":")))
                    handle.write("\n")
        except OSError as exc:
            log.warning("Could not record chains (%s); continuing", exc)
            return 0

        log.debug("Recorded %d chain snapshot(s)", len(pending))
        return len(pending)

    def days(self) -> list[date]:
        """Dates with a recording, oldest first."""
        if not self.dir.exists():
            return []
        found = []
        for path in self.dir.glob("*.jsonl.gz"):
            try:
                found.append(date.fromisoformat(path.stem.replace(".jsonl", "")))
            except ValueError:
                continue
        return sorted(found)

    def stats(self) -> dict:
        days = self.days()
        size = sum(self.path_for(d).stat().st_size for d in days)
        return {
            "days": len(days),
            "first": days[0] if days else None,
            "last": days[-1] if days else None,
            "bytes": size,
            "snapshots": sum(1 for _ in iter_chains(self.dir)),
        }


def iter_chains(directory: str | Path, day: date | None = None) -> Iterator[OptionChain]:
    """Replay recorded chains in the order they were seen.

    A malformed line is skipped with a warning rather than aborting the read:
    a truncated final line from an interrupted write should not cost you the
    rest of the day's history.
    """
    directory = Path(directory)
    if not directory.exists():
        return

    paths = (
        [directory / f"{day:%Y-%m-%d}.jsonl.gz"]
        if day
        else sorted(directory.glob("*.jsonl.gz"))
    )

    for path in paths:
        if not path.exists():
            continue
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield chain_from_dict(json.loads(line))
                    except (json.JSONDecodeError, KeyError, ValueError) as exc:
                        log.warning("Skipping %s line %d: %s", path.name, number, exc)
        except (OSError, EOFError) as exc:
            log.warning("Could not read %s: %s", path.name, exc)
