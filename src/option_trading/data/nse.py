"""NSE market data client.

NSE has no public documented API. These are the endpoints its own option-chain
page calls, and they are guarded: requests need browser-like headers plus
cookies obtained by first loading the HTML pages. Cookies expire, so any
failure triggers a re-bootstrap and retry.

Endpoint notes (verified against the live site):
  * /api/option-chain-indices is retired and now returns 404.
  * /api/option-chain-v3 is the current chain endpoint and REQUIRES an explicit
    `expiry` parameter - without it the response is an empty object, not an error.
  * /api/option-chain-contract-info lists expiries and strikes for a symbol.
  * /api/underlying-information lists the tradable index and stock universe.
"""

from __future__ import annotations

import logging
import random
import threading
import time as time_module
from datetime import date, datetime
from pathlib import Path
from typing import Any

import requests

from ..models import OptionQuote, OptionType
from .chain import OptionChain
from .lots import LotSizeTable

log = logging.getLogger(__name__)

BASE = "https://www.nseindia.com"
BOOTSTRAP_URLS = [f"{BASE}/", f"{BASE}/option-chain"]

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    # Deliberately no `br`: NSE will serve brotli if offered, and requests
    # cannot decode it without the optional brotli package installed.
    "Accept-Encoding": "gzip, deflate",
    "Referer": f"{BASE}/option-chain",
    "Connection": "keep-alive",
}

NSE_DATE_FORMAT = "%d-%b-%Y"
NSE_TIMESTAMP_FORMAT = "%d-%b-%Y %H:%M:%S"


class NSEError(RuntimeError):
    pass


class NSEClient:
    """Cookie-managing, retrying, response-caching client for NSE endpoints."""

    def __init__(
        self,
        cache_dir: str | Path = "cache",
        cache_ttl_secs: int = 20,
        timeout_secs: int = 20,
        max_retries: int = 3,
    ) -> None:
        self.cache_ttl_secs = cache_ttl_secs
        self.timeout_secs = timeout_secs
        self.max_retries = max_retries

        self.session = requests.Session()
        self.session.headers.update(BROWSER_HEADERS)
        self._bootstrapped = False
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        self.lot_sizes = LotSizeTable(cache_path / "lot_sizes.json", session=self.session)

        self._index_symbols: set[str] | None = None

    # ---- transport -----------------------------------------------------

    def _bootstrap(self) -> None:
        """Load the HTML pages that set the cookies the API endpoints require."""
        self.session.cookies.clear()
        for url in BOOTSTRAP_URLS:
            try:
                self.session.get(url, timeout=self.timeout_secs)
            except requests.RequestException as exc:
                log.debug("Bootstrap request to %s failed: %s", url, exc)
        self._bootstrapped = True

    def _get_json(self, path: str, use_cache: bool = True) -> Any:
        """GET an API path, with cookie bootstrap, retry, and short-lived caching."""
        now = time_module.monotonic()

        if use_cache:
            cached = self._cache.get(path)
            if cached and now - cached[0] < self.cache_ttl_secs:
                return cached[1]

        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            with self._lock:
                if not self._bootstrapped:
                    self._bootstrap()

            try:
                response = self.session.get(BASE + path, timeout=self.timeout_secs)

                if response.status_code == 200:
                    payload = response.json()
                    # NSE answers 200 with `{}` for an expired session as well as
                    # for genuinely empty data, so an empty body forces one retry
                    # with fresh cookies before it is accepted as truly empty.
                    if payload or attempt == self.max_retries - 1:
                        if use_cache:
                            self._cache[path] = (now, payload)
                        return payload
                    self._bootstrapped = False
                elif response.status_code in (401, 403):
                    self._bootstrapped = False
                    last_error = NSEError(f"HTTP {response.status_code} for {path}")
                else:
                    last_error = NSEError(f"HTTP {response.status_code} for {path}")

            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                self._bootstrapped = False

            # Jittered backoff - NSE throttles aggressive repeat callers.
            time_module.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.5))

        raise NSEError(f"Failed to fetch {path}: {last_error}")

    # ---- universe ------------------------------------------------------

    def universe(self) -> dict[str, list[str]]:
        """Tradable F&O symbols, split into indices and stocks."""
        payload = self._get_json("/api/underlying-information")
        data = payload.get("data", {})
        indices = [row["symbol"] for row in data.get("IndexList", [])]
        stocks = [row["symbol"] for row in data.get("UnderlyingList", [])]
        self._index_symbols = set(indices)
        return {"indices": indices, "stocks": stocks}

    def is_index(self, symbol: str) -> bool:
        if self._index_symbols is None:
            try:
                self.universe()
            except NSEError:
                # Fall back to the known index names if the lookup is unavailable.
                self._index_symbols = {
                    "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50",
                }
        return symbol.upper() in (self._index_symbols or set())

    def market_status(self) -> dict[str, Any]:
        payload = self._get_json("/api/marketStatus")
        states = payload.get("marketState", [])
        capital = next(
            (s for s in states if s.get("market") == "Capital Market"),
            {},
        )
        return {
            "status": capital.get("marketStatus", "Unknown"),
            "is_open": str(capital.get("marketStatus", "")).lower() == "open",
            "trade_date": capital.get("tradeDate"),
            "raw": states,
        }

    # ---- contracts -----------------------------------------------------

    def expiries(self, symbol: str) -> list[date]:
        """Expiry dates for a symbol, nearest first."""
        payload = self._get_json(f"/api/option-chain-contract-info?symbol={symbol.upper()}")
        raw = payload.get("expiryDates", [])
        out: list[date] = []
        for item in raw:
            parsed = _parse_date(item)
            if parsed is not None:
                out.append(parsed)
        return sorted(out)

    def nearest_expiry(
        self,
        symbol: str,
        min_days: int = 0,
        max_days: int = 60,
        reference: date | None = None,
    ) -> date | None:
        """First expiry falling inside the [min_days, max_days] window."""
        reference = reference or date.today()
        for expiry in self.expiries(symbol):
            days = (expiry - reference).days
            if min_days <= days <= max_days:
                return expiry
        return None

    def chain(self, symbol: str, expiry: date) -> OptionChain:
        """Full option chain for one symbol and expiry."""
        symbol = symbol.upper()
        is_index = self.is_index(symbol)
        chain_type = "Indices" if is_index else "Equity"
        expiry_param = f"{expiry:{NSE_DATE_FORMAT}}"

        payload = self._get_json(
            f"/api/option-chain-v3?type={chain_type}&symbol={symbol}&expiry={expiry_param}"
        )
        records = payload.get("records") or {}
        rows = records.get("data") or []
        if not rows:
            raise NSEError(f"Empty option chain for {symbol} {expiry_param}")

        underlying_value = float(records.get("underlyingValue") or 0.0)
        timestamp = _parse_timestamp(records.get("timestamp")) or datetime.now()
        lot_size = self.lot_sizes.get(symbol, expiry) or 0

        quotes: dict[tuple[float, str], OptionQuote] = {}
        for row in rows:
            strike = _to_float(row.get("strikePrice"))
            if strike is None:
                continue
            for right in ("CE", "PE"):
                leg = row.get(right)
                if not leg:
                    continue
                quote = _parse_quote(
                    leg,
                    symbol=symbol,
                    strike=strike,
                    expiry=expiry,
                    option_type=OptionType(right),
                    underlying_value=underlying_value,
                    timestamp=timestamp,
                )
                if quote is not None:
                    quotes[quote.key] = quote

        return OptionChain(
            underlying=symbol,
            underlying_value=underlying_value,
            expiry=expiry,
            timestamp=timestamp,
            lot_size=lot_size,
            quotes=quotes,
            is_index=is_index,
        )

    def clear_cache(self) -> None:
        self._cache.clear()


# ---- parsing helpers ---------------------------------------------------


def _to_float(value: Any, default: float = 0.0) -> float | None:
    if value is None or value == "":
        return default if default is not None else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    for fmt in (NSE_DATE_FORMAT, "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date()
        except ValueError:
            continue
    return None


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip(), NSE_TIMESTAMP_FORMAT)
    except ValueError:
        return None


def _parse_quote(
    leg: dict[str, Any],
    *,
    symbol: str,
    strike: float,
    expiry: date,
    option_type: OptionType,
    underlying_value: float,
    timestamp: datetime,
) -> OptionQuote | None:
    last = _to_float(leg.get("lastPrice")) or 0.0
    bid = _to_float(leg.get("buyPrice1")) or 0.0
    ask = _to_float(leg.get("sellPrice1")) or 0.0

    if last <= 0 and bid <= 0 and ask <= 0:
        return None

    return OptionQuote(
        underlying=symbol,
        expiry=expiry,
        strike=strike,
        option_type=option_type,
        last=last,
        bid=bid,
        ask=ask,
        bid_qty=_to_int(leg.get("buyQuantity1")),
        ask_qty=_to_int(leg.get("sellQuantity1")),
        open_interest=_to_int(leg.get("openInterest")),
        oi_change=_to_int(leg.get("changeinOpenInterest")),
        volume=_to_int(leg.get("totalTradedVolume")),
        iv_nse=_to_float(leg.get("impliedVolatility")) or 0.0,
        underlying_value=_to_float(leg.get("underlyingValue")) or underlying_value,
        timestamp=timestamp,
    )
