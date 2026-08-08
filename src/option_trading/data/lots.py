"""F&O lot sizes, sourced from NSE's published market-lots file.

Lot size is contract-specific and NSE revises it periodically (and per expiry
month, when a revision is phased in). Getting this wrong silently mis-sizes
every trade, so it is fetched rather than hardcoded, cached to disk for a day,
and falls back to a small table of well-known values if the fetch fails.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

log = logging.getLogger(__name__)

MKTLOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"

FALLBACK_LOT_SIZES = {
    "NIFTY": 75,
    "BANKNIFTY": 35,
    "FINNIFTY": 65,
    "MIDCPNIFTY": 140,
    "NIFTYNXT50": 25,
}
"""Last-resort defaults for the indices. Stocks return None and are skipped."""


class LotSizeTable:
    def __init__(self, cache_path: str | Path, session: requests.Session | None = None) -> None:
        self.cache_path = Path(cache_path)
        self.session = session or requests.Session()
        self._table: dict[str, dict[str, int]] = {}
        self._fetched_on: date | None = None
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._table = payload.get("table", {})
            fetched = payload.get("fetched_on")
            self._fetched_on = date.fromisoformat(fetched) if fetched else None
        except (json.JSONDecodeError, OSError, ValueError):
            self._table = {}
            self._fetched_on = None

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_on": (self._fetched_on or date.today()).isoformat(),
            "table": self._table,
        }
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.cache_path)

    def _is_stale(self) -> bool:
        if not self._table or self._fetched_on is None:
            return True
        return self._fetched_on < date.today() - timedelta(days=1)

    def refresh(self, force: bool = False) -> bool:
        """Fetch and parse the market-lots CSV. Returns True when the table updated."""
        if not force and not self._is_stale():
            return False
        try:
            response = self.session.get(MKTLOTS_URL, timeout=30)
            response.raise_for_status()
            table = _parse_mktlots(response.text)
            if table:
                self._table = table
                self._fetched_on = date.today()
                self._save_cache()
                log.info("Loaded lot sizes for %d symbols", len(table))
                return True
        except (requests.RequestException, ValueError) as exc:
            log.warning("Lot size refresh failed (%s); using cache/fallback", exc)
        return False

    def get(self, symbol: str, expiry: date | None = None) -> int | None:
        """Lot size for a symbol, preferring the column for the expiry's month."""
        self.refresh()
        symbol = symbol.upper().strip()
        by_month = self._table.get(symbol)

        if by_month:
            if expiry is not None:
                key = f"{expiry:%b-%y}".upper()
                if key in by_month:
                    return by_month[key]
            # No column for that month (expiry beyond the published horizon):
            # fall back to the nearest published month, which is the first.
            return next(iter(by_month.values()))

        return FALLBACK_LOT_SIZES.get(symbol)


def _parse_mktlots(text: str) -> dict[str, dict[str, int]]:
    """Parse fo_mktlots.csv into {SYMBOL: {'AUG-26': 65, ...}}.

    The file is heavily padded with spaces and carries a few non-contract
    trailer rows, so every cell is stripped and non-numeric cells are skipped.
    """
    reader = csv.reader(io.StringIO(text))
    rows = [[cell.strip() for cell in row] for row in reader if row]
    if not rows:
        return {}

    header = rows[0]
    try:
        symbol_index = next(
            i for i, name in enumerate(header) if name.upper() == "SYMBOL"
        )
    except StopIteration:
        return {}

    month_columns = {
        i: name.upper()
        for i, name in enumerate(header)
        if i > symbol_index and _looks_like_month(name)
    }
    if not month_columns:
        return {}

    table: dict[str, dict[str, int]] = {}
    for row in rows[1:]:
        if len(row) <= symbol_index:
            continue
        symbol = row[symbol_index].upper()
        if not symbol or symbol == "SYMBOL":
            continue

        sizes: dict[str, int] = {}
        for index, month in month_columns.items():
            if index >= len(row):
                continue
            try:
                value = int(row[index])
            except ValueError:
                continue
            if value > 0:
                sizes[month] = value

        if sizes:
            table[symbol] = sizes

    return table


def _looks_like_month(name: str) -> bool:
    try:
        datetime.strptime(name.strip().upper(), "%b-%y")
        return True
    except ValueError:
        return False
