"""Counting sessions rather than calendar days.

A safety buffer measured in dates is not the buffer it claims to be, and the
physical-settlement rule is the one place where getting that wrong costs more
than the account holds.
"""

from __future__ import annotations

from datetime import date

import pytest

from option_trading.tradingdays import (
    is_trading_day,
    next_trading_day,
    sessions_to_expiry,
)

# 2026-08-25 is a Tuesday; the weekend before it is 22nd-23rd.
EXPIRY = date(2026, 8, 25)


def test_weekends_are_not_trading_days():
    assert is_trading_day(date(2026, 8, 21))   # Friday
    assert not is_trading_day(date(2026, 8, 22))
    assert not is_trading_day(date(2026, 8, 23))
    assert is_trading_day(date(2026, 8, 24))   # Monday


@pytest.mark.parametrize(
    "reference,expected",
    [
        (date(2026, 8, 19), 4),   # Wed: Wed Thu Fri Mon
        (date(2026, 8, 20), 3),   # Thu: Thu Fri Mon
        (date(2026, 8, 21), 2),   # Fri: Fri Mon
        (date(2026, 8, 22), 1),   # Sat: only Monday remains
        (date(2026, 8, 24), 1),   # Mon: today only
        (date(2026, 8, 25), 0),   # expiry day itself
    ],
)
def test_sessions_skip_the_weekend(reference, expected):
    assert sessions_to_expiry(EXPIRY, reference) == expected


def test_expiry_day_offers_no_sessions():
    """A position still open that morning has already carried the risk overnight."""
    assert sessions_to_expiry(EXPIRY, EXPIRY) == 0
    assert sessions_to_expiry(EXPIRY, date(2026, 8, 26)) == 0


def test_the_weekend_no_longer_eats_the_buffer():
    """The bug this replaced: 3 calendar days delivered 1 tradable day.

    With calendar days the rule first fired on Saturday, wasted the weekend,
    and left Monday - one session - to act on a 3-day buffer.
    """
    buffer_days = 3
    firing_sessions = [
        d for d in range(19, 26)
        if sessions_to_expiry(EXPIRY, date(2026, 8, d)) <= buffer_days
        and is_trading_day(date(2026, 8, d))
    ]
    # Thu 20th, Fri 21st, Mon 24th - three real chances to trade before
    # expiry day, which still fires as a last resort.
    assert firing_sessions == [20, 21, 24, 25]
    assert [d for d in firing_sessions if d < EXPIRY.day] == [20, 21, 24]


def test_a_monday_expiry_is_the_worst_case():
    """31-Aug-2026 is a Monday: a calendar buffer would be wholly consumed."""
    monday = date(2026, 8, 31)
    assert monday.weekday() == 0
    # Thursday before still gets two sessions, where calendar days gave none.
    assert sessions_to_expiry(monday, date(2026, 8, 27)) == 2


def test_next_trading_day_skips_forward():
    assert next_trading_day(date(2026, 8, 22)) == date(2026, 8, 24)
    assert next_trading_day(date(2026, 8, 24)) == date(2026, 8, 24)
