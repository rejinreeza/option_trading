"""Counting sessions rather than dates.

A safety buffer measured in calendar days is not the buffer it claims to be.
The physical-settlement rule closes stock options `stock_expiry_buffer_days`
before expiry, and with a 3-day buffer against a Tuesday expiry that reads:

    Sat 22-Aug  dte 3  rule fires   market closed
    Sun 23-Aug  dte 2  rule fires   market closed
    Mon 24-Aug  dte 1  rule fires   first actual chance to trade

Three days of stated protection, one day delivered. Against a Monday expiry the
weekend would consume the buffer entirely and the rule would first get a chance
to act on expiry day itself - which is the one day it exists to avoid.

So the buffer counts sessions. Weekends are excluded; NSE trading holidays are
not, because there is no holiday feed in this project and inventing one would
be worse than the honest undercount. A holiday inside the window therefore
still shortens the buffer by a day, which is a smaller error than the weekend
was and always errs toward closing early rather than late.
"""

from __future__ import annotations

from datetime import date, timedelta

WEEKEND = (5, 6)
"""Saturday and Sunday, as `date.weekday()` reports them."""


def is_trading_day(day: date) -> bool:
    """Weekday check only. Holidays are not known to this project."""
    return day.weekday() not in WEEKEND


def sessions_to_expiry(expiry: date, reference: date | None = None) -> int:
    """Sessions available to act, from `reference` up to but excluding expiry day.

    Today counts when it is a trading day, because the position can still be
    closed today. Expiry day does not: a position still open that morning has
    already carried its settlement risk overnight, which is the thing the
    buffer exists to prevent.

        Thu 20-Aug -> Tue 25-Aug expiry = 3   (Thu, Fri, Mon)
        Mon 24-Aug -> Tue 25-Aug expiry = 1   (Mon)
    """
    reference = reference or date.today()
    days = 0
    current = reference
    while current < expiry:
        if is_trading_day(current):
            days += 1
        current += timedelta(days=1)
    return days


def next_trading_day(day: date | None = None) -> date:
    """The next session on or after `day`."""
    current = day or date.today()
    while not is_trading_day(current):
        current += timedelta(days=1)
    return current
