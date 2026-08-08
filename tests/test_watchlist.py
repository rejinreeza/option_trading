"""Watchlist file loading and symbol resolution."""

from __future__ import annotations

import pytest

from option_trading.watchlist import (
    WatchlistError,
    describe_sources,
    load_watchlist,
    resolve_symbols,
)

UNIVERSE = {
    "indices": ["NIFTY", "BANKNIFTY"],
    "stocks": ["RELIANCE", "TCS", "INFY"],
}


def universe():
    return UNIVERSE


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_a_bare_list(tmp_path):
    path = write(tmp_path, "w.yaml", "- NIFTY\n- reliance\n")
    entries = load_watchlist(path)
    assert [e.symbol for e in entries] == ["NIFTY", "RELIANCE"]
    assert all(e.enabled for e in entries)


def test_loads_mapping_form_with_toggles(tmp_path):
    path = write(
        tmp_path,
        "w.yaml",
        """
symbols:
  - name: NIFTY
    note: primary
  - name: BANKNIFTY
    enabled: false
  - TCS
""",
    )
    entries = load_watchlist(path)
    assert [e.symbol for e in entries] == ["NIFTY", "BANKNIFTY", "TCS"]
    assert entries[0].note == "primary"
    assert entries[1].enabled is False


def test_disabled_entries_are_excluded_from_resolution(tmp_path):
    path = write(
        tmp_path,
        "w.yaml",
        "symbols:\n  - NIFTY\n  - {name: BANKNIFTY, enabled: false}\n",
    )
    assert resolve_symbols([f"@file:{path}"], universe) == ["NIFTY"]


def test_empty_file_is_not_an_error(tmp_path):
    assert load_watchlist(write(tmp_path, "w.yaml", "")) == []


def test_missing_file_raises(tmp_path):
    with pytest.raises(WatchlistError, match="not found"):
        load_watchlist(tmp_path / "nope.yaml")


def test_malformed_file_raises(tmp_path):
    with pytest.raises(WatchlistError, match="list of symbols"):
        load_watchlist(write(tmp_path, "w.yaml", "symbols: 42\n"))


def test_tokens_expand(tmp_path):
    assert resolve_symbols(["@indices"], universe) == ["NIFTY", "BANKNIFTY"]
    assert resolve_symbols(["@stocks"], universe) == ["RELIANCE", "TCS", "INFY"]
    assert len(resolve_symbols(["@all"], universe)) == 5


def test_duplicates_collapse_preserving_order(tmp_path):
    assert resolve_symbols(["TCS", "@stocks", "tcs"], universe) == [
        "TCS",
        "RELIANCE",
        "INFY",
    ]


def test_paths_resolve_relative_to_the_config(tmp_path):
    (tmp_path / "watchlists").mkdir()
    write(tmp_path / "watchlists", "idx.yaml", "- NIFTY\n")
    # Relative token, resolved against base_dir rather than the process cwd.
    assert resolve_symbols(
        ["@file:watchlists/idx.yaml"], universe, base_dir=tmp_path
    ) == ["NIFTY"]


def test_watchlists_may_nest(tmp_path):
    write(tmp_path, "inner.yaml", "- TCS\n")
    write(tmp_path, "outer.yaml", f"- NIFTY\n- '@file:inner.yaml'\n")
    assert resolve_symbols([f"@file:{tmp_path / 'outer.yaml'}"], universe) == [
        "NIFTY",
        "TCS",
    ]


def test_watchlist_cycles_terminate(tmp_path):
    """A file including itself must not recurse forever."""
    write(tmp_path, "a.yaml", "- NIFTY\n- '@file:b.yaml'\n")
    write(tmp_path, "b.yaml", "- TCS\n- '@file:a.yaml'\n")
    assert resolve_symbols([f"@file:{tmp_path / 'a.yaml'}"], universe) == [
        "NIFTY",
        "TCS",
    ]


def test_missing_watchlist_does_not_kill_resolution(tmp_path):
    """A broken file must not take the other sources down with it."""
    assert resolve_symbols(
        ["NIFTY", "@file:nowhere.yaml", "TCS"], universe, base_dir=tmp_path
    ) == ["NIFTY", "TCS"]


def test_unknown_token_is_ignored(tmp_path):
    assert resolve_symbols(["NIFTY", "@bogus"], universe) == ["NIFTY"]


def test_universe_is_only_fetched_when_needed(tmp_path):
    calls = []

    def counting_universe():
        calls.append(1)
        return UNIVERSE

    resolve_symbols(["NIFTY", "TCS"], counting_universe)
    assert calls == []  # no token needed it

    resolve_symbols(["@indices"], counting_universe)
    assert len(calls) == 1


def test_describe_sources(tmp_path):
    path = write(
        tmp_path,
        "w.yaml",
        "symbols:\n  - NIFTY\n  - {name: TCS, enabled: false}\n",
    )
    described = dict(describe_sources([f"@file:{path}", "@indices", "RELIANCE"]))
    assert "1 enabled of 2" in described[f"@file:{path}"]
    assert "universe" in described["@indices"]
    assert described["RELIANCE"] == "literal symbol"


def test_shipped_watchlists_are_valid():
    """The files committed to the repo must actually parse."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for name in ("indices.yaml", "stocks.yaml"):
        entries = load_watchlist(root / "watchlists" / name)
        assert entries, f"{name} is empty"
        assert all(e.symbol.isupper() for e in entries)
        assert any(e.enabled for e in entries)
