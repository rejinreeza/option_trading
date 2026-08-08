"""Paper broker fills, funds accounting, and the ledger round trip."""

from __future__ import annotations

import pytest

from option_trading.brokers.paper import PaperBroker
from option_trading.config import ExecutionConfig, FilterConfig
from option_trading.models import Leg, OptionType, Side
from option_trading.store.ledger import Ledger, position_from_dict, position_to_dict


def make_legs(chain, side=Side.BUY, lots=1):
    atm = chain.atm_strike
    return [
        Leg(
            underlying=chain.underlying,
            expiry=chain.expiry,
            strike=atm,
            option_type=option_type,
            side=side,
            lots=lots,
            lot_size=chain.lot_size,
        )
        for option_type in (OptionType.CALL, OptionType.PUT)
    ]


def test_buy_crosses_the_spread(chain):
    broker = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    legs = make_legs(chain, Side.BUY)

    result = broker.execute_legs(legs, chain, opening=True)
    assert result.ok

    for fill in result.fills:
        quote = chain.get(fill.leg.strike, fill.leg.option_type)
        # Buying pays the ask, never the mid.
        assert fill.price >= quote.mid
        assert fill.price == pytest.approx(quote.ask, abs=0.05)


def test_sell_hits_the_bid(chain):
    broker = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    result = broker.execute_legs(make_legs(chain, Side.SELL), chain, opening=True)
    assert result.ok

    for fill in result.fills:
        quote = chain.get(fill.leg.strike, fill.leg.option_type)
        assert fill.price <= quote.mid
        assert fill.price == pytest.approx(quote.bid, abs=0.05)


def test_slippage_worsens_both_sides(chain):
    clean = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    slipped = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=5.0), FilterConfig())

    buy_clean = clean.execute_legs(make_legs(chain, Side.BUY), chain).fills[0].price
    buy_slipped = slipped.execute_legs(make_legs(chain, Side.BUY), chain).fills[0].price
    assert buy_slipped > buy_clean

    sell_clean = clean.execute_legs(make_legs(chain, Side.SELL), chain).fills[0].price
    sell_slipped = slipped.execute_legs(make_legs(chain, Side.SELL), chain).fills[0].price
    assert sell_slipped < sell_clean


def test_mid_fill_model_is_better_than_crossing(chain):
    cross = PaperBroker(1_000_000, ExecutionConfig(fill_model="cross", slippage_pct=0.0), FilterConfig())
    mid = PaperBroker(1_000_000, ExecutionConfig(fill_model="mid", slippage_pct=0.0), FilterConfig())

    cross_price = cross.execute_legs(make_legs(chain, Side.BUY), chain).fills[0].price
    mid_price = mid.execute_legs(make_legs(chain, Side.BUY), chain).fills[0].price
    assert mid_price < cross_price


def test_buying_reduces_cash_by_premium_and_costs(chain):
    broker = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    before = broker.cash

    result = broker.execute_legs(make_legs(chain, Side.BUY), chain, opening=True)
    premium = sum(f.price * f.quantity for f in result.fills)

    assert broker.cash == pytest.approx(before - premium - result.total_costs)
    assert result.total_costs > 0


def test_entry_is_refused_without_funds(chain):
    broker = PaperBroker(1_000.0, ExecutionConfig(), FilterConfig())
    result = broker.execute_legs(make_legs(chain, Side.BUY, lots=5), chain, opening=True)
    assert not result.ok
    assert "insufficient funds" in result.message
    assert broker.cash == 1_000.0  # nothing was charged


def test_no_partial_fills(chain):
    """If one leg cannot be priced, no leg is filled."""
    broker = PaperBroker(1_000_000, ExecutionConfig(), FilterConfig())
    legs = make_legs(chain, Side.BUY)
    legs.append(
        Leg(
            underlying=chain.underlying,
            expiry=chain.expiry,
            strike=999_999,  # not listed
            option_type=OptionType.CALL,
            side=Side.BUY,
            lots=1,
            lot_size=chain.lot_size,
        )
    )
    before = broker.cash
    result = broker.execute_legs(legs, chain, opening=True)
    assert not result.ok
    assert result.fills == []
    assert broker.cash == before


def test_closing_reverses_each_leg(chain):
    broker = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    legs = make_legs(chain, Side.BUY)
    broker.execute_legs(legs, chain, opening=True)

    close = broker.execute_legs(legs, chain, opening=False)
    assert close.ok
    for fill in close.fills:
        quote = chain.get(fill.leg.strike, fill.leg.option_type)
        # Closing a long means selling, which hits the bid.
        assert fill.price == pytest.approx(quote.bid, abs=0.05)


def test_round_trip_at_unchanged_prices_loses_the_spread(chain):
    """The core reason mid-price backtests lie: a flat market still costs money."""
    broker = PaperBroker(1_000_000, ExecutionConfig(slippage_pct=0.0), FilterConfig())
    start = broker.cash

    legs = make_legs(chain, Side.BUY)
    broker.execute_legs(legs, chain, opening=True)
    broker.execute_legs(legs, chain, opening=False)

    assert broker.cash < start


def test_margin_is_released_on_close(chain):
    broker = PaperBroker(1_000_000, ExecutionConfig(), FilterConfig())
    legs = make_legs(chain, Side.SELL)

    broker.execute_legs(legs, chain, opening=True)
    assert broker.blocked_margin > 0

    broker.execute_legs(legs, chain, opening=False)
    assert broker.blocked_margin == pytest.approx(0.0)


def test_ledger_round_trip(tmp_path, chain):
    from datetime import datetime

    from option_trading.models import Position

    position = Position(
        strategy="long_straddle",
        underlying=chain.underlying,
        expiry=chain.expiry,
        legs=make_legs(chain, Side.BUY),
        opened_at=datetime.now(),
        entry_underlying=chain.underlying_value,
        net_debit=19_000.0,
        entry_costs=120.0,
        meta={"note": "test"},
    )

    restored = position_from_dict(position_to_dict(position))
    assert restored.id == position.id
    assert restored.expiry == position.expiry
    assert restored.legs[0].option_type == position.legs[0].option_type
    assert restored.legs[0].side == position.legs[0].side
    assert restored.meta == {"note": "test"}


def test_ledger_persists_open_positions(tmp_path, chain):
    from datetime import datetime

    from option_trading.models import Position

    ledger = Ledger(tmp_path)
    position = Position(
        strategy="long_straddle",
        underlying=chain.underlying,
        expiry=chain.expiry,
        legs=make_legs(chain, Side.BUY),
        opened_at=datetime.now(),
        entry_underlying=chain.underlying_value,
        net_debit=19_000.0,
    )
    ledger.save_positions([position])
    ledger.record_open(position)

    # A fresh Ledger over the same directory sees the same book.
    reloaded = Ledger(tmp_path).load_positions()
    assert len(reloaded) == 1
    assert reloaded[0].id == position.id


def test_corrupt_position_file_does_not_crash(tmp_path):
    (tmp_path / "positions.json").write_text("{not json", encoding="utf-8")
    assert Ledger(tmp_path).load_positions() == []
