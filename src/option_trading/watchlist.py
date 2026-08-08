"""Watchlist files: curated symbol lists kept outside config.yaml.

Editing a 208-symbol list inline in the main config is unworkable, and the
all-or-nothing `@stocks` token is a blunt instrument - most of the F&O stock
universe is too illiquid to trade options on. Watchlist files let a symbol set
be curated, commented, and toggled without touching engine settings.

A `underlyings` entry may be:
    NIFTY                      a literal symbol
    "@indices" / "@stocks"     expanded from NSE's live F&O universe
    "@all"                     both of the above
    "@file:watchlists/x.yaml"  every enabled symbol in that file

Files may themselves contain tokens, including other files. Cycles are detected
rather than followed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import yaml

log = logging.getLogger(__name__)

FILE_TOKEN = "@file:"


@dataclass
class WatchlistEntry:
    symbol: str
    enabled: bool = True
    note: str = ""


class WatchlistError(ValueError):
    pass


def _normalise(value: str) -> str:
    """Upper-case a symbol, but leave tokens alone.

    Symbols are case-insensitive; tokens are not. Upper-casing "@file:a.yaml"
    would break both the prefix match and the path on a case-sensitive
    filesystem.
    """
    text = value.strip()
    return text if text.startswith("@") else text.upper()


def load_watchlist(path: str | Path) -> list[WatchlistEntry]:
    """Read a watchlist file.

    Accepts either a bare list of symbols or a mapping with a `symbols:` key,
    and each item may be a plain string or a `{name:, enabled:, note:}` mapping
    so entries can be switched off without deleting them.
    """
    p = Path(path)
    if not p.exists():
        raise WatchlistError(f"watchlist not found: {p}")

    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise WatchlistError(f"{p} is not valid YAML: {exc}") from exc

    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = raw.get("symbols") or []
    if not isinstance(raw, list):
        raise WatchlistError(f"{p} must contain a list of symbols")

    entries: list[WatchlistEntry] = []
    for item in raw:
        if item is None:
            continue
        if isinstance(item, str):
            entries.append(WatchlistEntry(symbol=_normalise(item)))
        elif isinstance(item, dict):
            name = item.get("name") or item.get("symbol")
            if not name:
                raise WatchlistError(f"{p}: entry {item!r} has no name")
            entries.append(
                WatchlistEntry(
                    symbol=_normalise(str(name)),
                    enabled=bool(item.get("enabled", True)),
                    note=str(item.get("note", "")),
                )
            )
        else:
            raise WatchlistError(f"{p}: cannot read entry {item!r}")
    return entries


def resolve_symbols(
    items: Iterable,
    universe: Callable[[], dict[str, list[str]]],
    base_dir: Path | None = None,
    _seen_files: set[Path] | None = None,
) -> list[str]:
    """Expand tokens and watchlist files into a de-duplicated symbol list.

    `universe` is a callable so the NSE lookup only happens when a token that
    needs it is actually present.
    """
    base_dir = Path(base_dir or ".")
    _seen_files = _seen_files if _seen_files is not None else set()

    resolved: list[str] = []
    cached_universe: dict[str, list[str]] | None = None

    def get_universe() -> dict[str, list[str]]:
        nonlocal cached_universe
        if cached_universe is None:
            cached_universe = universe() or {}
        return cached_universe

    for item in items:
        token = str(item).strip()

        if token.startswith(FILE_TOKEN):
            path = (base_dir / token[len(FILE_TOKEN):].strip()).resolve()
            if path in _seen_files:
                log.warning("Watchlist cycle at %s; not following it again", path)
                continue
            _seen_files.add(path)
            try:
                entries = load_watchlist(path)
            except WatchlistError as exc:
                log.error("%s", exc)
                continue
            nested = [e.symbol for e in entries if e.enabled]
            # A watchlist may itself contain tokens, so resolve it recursively.
            resolved.extend(
                resolve_symbols(nested, universe, path.parent, _seen_files)
            )
        elif token == "@indices":
            resolved.extend(get_universe().get("indices", []))
        elif token == "@stocks":
            resolved.extend(get_universe().get("stocks", []))
        elif token == "@all":
            resolved.extend(get_universe().get("indices", []))
            resolved.extend(get_universe().get("stocks", []))
        elif token.startswith("@"):
            log.warning("Unknown token %r in underlyings; ignoring", token)
        elif token:
            resolved.append(token.upper())

    seen: set[str] = set()
    return [s for s in resolved if not (s in seen or seen.add(s))]


def describe_sources(items: Iterable, base_dir: Path | None = None) -> list[tuple[str, str]]:
    """(token, description) pairs, for showing where symbols came from."""
    base_dir = Path(base_dir or ".")
    out: list[tuple[str, str]] = []
    for item in items:
        token = str(item).strip()
        if token.startswith(FILE_TOKEN):
            path = base_dir / token[len(FILE_TOKEN):].strip()
            try:
                entries = load_watchlist(path)
                enabled = sum(1 for e in entries if e.enabled)
                out.append((token, f"{enabled} enabled of {len(entries)} in {path}"))
            except WatchlistError as exc:
                out.append((token, f"[error] {exc}"))
        elif token.startswith("@"):
            out.append((token, "expanded from NSE's live F&O universe"))
        else:
            out.append((token, "literal symbol"))
    return out
