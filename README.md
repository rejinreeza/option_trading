# option_trading

Automated options trading engine for Indian markets (NSE). Watches live option
chains, evaluates volatility strategies (long straddle, strangles, iron condor),
sizes them against your capital, and executes them — currently in **paper mode**,
against real live quotes.

Covers all 5 index underlyings (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY,
NIFTYNXT50) and the 208 stocks with listed F&O contracts.

```
                  ┌──────────────┐
   NSE live data ─┤ data/        │ chain, expiries, lot sizes, universe
                  └──────┬───────┘
                         │  OptionChain (+ forward, IV, greeks)
                  ┌──────▼───────┐
                  │ strategies/  │ propose 1 lot, or nothing
                  └──────┬───────┘
                         │  Proposal (legs, max loss, breakevens)
                  ┌──────▼───────┐
                  │ analytics/   │ score it: probability of profit, EV
                  └──────┬───────┘
                         │  Outcome (edge)
                  ┌──────▼───────┐
                  │ engine/risk  │ size it, or refuse it
                  └──────┬───────┘
                         │  sized Proposal — best edge funded first
                  ┌──────▼───────┐
                  │ brokers/     │ fill it (paper today, Kite/Angel later)
                  └──────┬───────┘
                         │  Fills
                  ┌──────▼───────┐
                  │ store/ledger │ trades.jsonl + positions.json
                  └──────────────┘
```

## Quickstart

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). No API key, no broker
account — the data source is NSE's public option-chain endpoints.

```bash
git clone https://github.com/rejinreeza/option_trading.git
cd option_trading

uv venv --python 3.12
uv pip install -e ".[dev]"
cp config.example.yaml config.yaml

# no orders, just show what the strategies see
python -m option_trading scan

# run the engine (paper mode)
python -m option_trading run
```

Nothing trades until you run `run`, and even then only into a local paper
ledger. `scan` has no path to a broker at all.

## Commands

| Command | What it does |
|---|---|
| `scan [SYMBOLS...]` | Evaluate strategies and show candidates + risk verdict. Never trades. |
| `run [--once] [--ignore-market-hours]` | The engine loop: manage exits, then open new positions. |
| `positions` | Open book, mark-to-market P&L, total P&L, win rate, paper cash. |
| `pnl [--by month\|year\|day\|strategy\|underlying] [--year YYYY]` | Realized P&L statement. |
| `trades [ID] [-u SYM] [-s STRAT] [--legs] [--events] [--json]` | Full history from the ledger, or one trade in full when given an id. |
| `chain SYMBOL [--width N] [--expiry ISO]` | Option chain around ATM with solved IV. |
| `expiries SYMBOLS...` | Expiry dates and lot sizes. |
| `universe` | All tradable F&O symbols + market status. |
| `strategies [--params]` | Available strategies and every tunable parameter. |
| `watchlist` | Resolve the configured symbol list and validate it against NSE. |
| `liquidity [--universe] [--write PATH]` | Rank symbols by measured ATM liquidity. |
| `recordings` | Chain history archived so far, for backtesting. |
| `termstructure [SYMBOLS...]` | ATM IV across expiries: contango or backwardation. |

When a scan finds nothing, it explains why per strategy rather than printing an
empty table — a silent scan is indistinguishable from a broken one:

```
NIFTY (3 IV samples, not enough for IV rank yet)
  long_straddle (11-Aug, 8d, IV 9.9%): passed gates, but no acceptable strikes
  iron_condor: no expiry inside its 5-45d window
```

## Seeing what it did

`positions` shows the current book. `trades` shows everything ever recorded,
read from the append-only log rather than the live state:

```bash
option-trading trades                    # every trade, one row each
option-trading trades --legs             # expand the individual legs
option-trading trades -u NIFTY --status closed
option-trading trades --events           # raw chronological ledger
option-trading trades --json             # for piping elsewhere
```

Pass an id — a unique prefix is enough — for everything recorded about one
trade, plus a live mark and current POP if it is still open:

```
$ option-trading trades 513a13

long_straddle NIFTY 11-Aug  513a13048575
ATM 24550 straddle for 307.90 pts (0.80x the 384pt expected move), IV 10.4%
 Status         open
 Opened         03-Aug 09:16
 Net            debit 20,014
 POP            43% -> 38%
 Side  Strike  Type  Qty        Entry   Mark
 BUY   24550   CE    1x65 = 65  150.90  158.28
 BUY   24550   PE    1x65 = 65  157.00  117.10
Unrealized P&L -2,114
```

An ambiguous prefix lists what it matched rather than picking one, and a
closed trade needs no network at all.

Two files back this, in `state/`:

| File | Contents |
|---|---|
| `trades.jsonl` | Append-only event log. Never rewritten, so history survives a crash mid-write. |
| `positions.json` | Just the open book, rewritten atomically so a restart resumes with the same positions. |

A trade that has been closed disappears from `positions.json` but stays in
`trades.jsonl` forever — which is why `trades` reads the log and folds each
OPEN/CLOSE pair into a single row, taking the CLOSE record as final.

### Totalling the book

`positions` foots the open book and then reconciles it against closed trades:

```
Open 10 | mark +3,539 | costs 835 paid + 905 to exit | unrealized +1,799
Closed 0 | win rate 0% | realized +0
Total P&L +1,799 | +0.36% of capital | deployed 258,899
```

The costs term is not decoration. **Realized P&L is already net of entry and
exit charges, while a mark is gross of both**, so adding the two together
straight would silently mix the measures and flatter the book. The open side is
netted down first: entry costs are spent, and the exit costs are estimated at
current marks because the position cannot become cash without paying them.

If a position cannot be marked — a chain that failed to fetch — it is excluded
from the totals and the count of excluded positions is printed. A total that
quietly omits a position is worse than no total.

### P&L statement

`pnl` reports settled trades, grouped however you ask:

```
$ option-trading pnl --by strategy

Realized P&L by strategy
 Strategy       Trades  Won  Win %    Gross  Costs      Net    Best   Worst
 iron_condor        21   14    67%   10,900  1,785   +9,115  +2,948  -3,265
 long_straddle      19    7    37%  -15,613  1,615  -17,228  +2,875  -3,976
 All                40   21    52%   -4,713  3,400   -8,113  +2,948  -3,976

Charges came to 3,400, 72% of gross.
```

`--by month` is the default; `year`, `day`, `strategy` and `underlying` also
work, with `--year` and `-u` to filter. Grouping by strategy is the one that
tends to earn its keep — it is the fastest way to see which of your enabled
strategies is actually paying for itself.

**Realized only.** An open position is a mark, not money, and folding an
unsettled mark into a period would let a closed month's number change
afterwards. Open positions are counted separately at the foot of the table.

`Gross` is reconstructed by adding charges back, since `realized_pnl` is stored
net of them. The charges column is worth watching on its own: on multi-leg
structures it is routinely the difference between a winning and a losing month.

## Recording history

**Every threshold in this project is currently a guess.** `max_iv_rank: 35`,
`max_breakeven_ratio: 0.95`, `short_delta: 0.20`, target 50% / stop 35% — all
plausible, none tested, because there is nothing to test them against. NSE
publishes no historical option chain and vendors charge real money for one.

So the engine keeps its own. Every chain it fetches is appended to a gzipped
JSONL file, one per day, and `recordings` shows what has accumulated:

```
$ option-trading recordings

Recorded chain history
 Date        Snapshots  Symbols    Size
 2026-08-08         34       33   62 KB
```

This is on by default (`data.record_chains`) and worth leaving on — a day not
recorded is gone for good. Budget roughly 10–20 MB per trading day at the
shipped watchlist size.

Snapshots are deduplicated on NSE's own timestamp, which only advances when the
exchange publishes a new one, so polling faster than NSE updates costs nothing.
Recording also runs on the way out of *every* tick, including the early returns
— a square-off tick still saw the market.

**Derived values are deliberately not stored.** Greeks, solved IV and the
forward all recompute on read, so improving the pricing code later stays
testable against the history rather than being frozen into it:

```python
from option_trading.store.recorder import iter_chains

for chain in iter_chains("recordings"):
    chain.atm_iv(0.065)                                  # recomputed, not replayed
    chain.strike_by_delta(0.20, OptionType.CALL, 0.065)
```

`iter_chains` returns real `OptionChain` objects, which is what makes a replay
harness straightforward: the same interface the live client provides. A corrupt
line — a truncated write from an interrupted session — is skipped rather than
costing the rest of the day.

## Choosing what to watch

`config.yaml` points at watchlist files rather than listing symbols inline:

```yaml
underlyings:
  - "@file:watchlists/indices.yaml"
  - "@file:watchlists/stocks.yaml"
```

Entries can be toggled without deleting them, which is the point of the format:

```yaml
symbols:
  - name: NIFTY
    note: Weekly expiries, deepest chain
  - name: MIDCPNIFTY
    enabled: false
    note: Wider spreads than the large-cap indices
```

Bare tokens still work — `@indices`, `@stocks`, `@all` — and expand from NSE's
live universe. Watchlists may include other watchlists; cycles are detected.

`option-trading watchlist` shows what resolves and flags any symbol that isn't
in NSE's F&O universe, which otherwise fails quietly one warning per tick.

**The shipped stock list is measured, not guessed.** Of 205 F&O stocks sampled,
only **43** met spread ≤ 2%, OI ≥ 500, and volume ≥ 500 at the money. The
default watchlist is the top 30 of those. Re-rank whenever you like:

```bash
option-trading liquidity --universe --write watchlists/stocks.yaml
```

### Scan budget

A chain fetch is ~0.5s of waiting on NSE and almost no CPU, so the tick's whole
network cost is paid up front, in parallel: expiry lists first, then every chain
the scan will ask for. `data.max_workers` (default 6) sets the concurrency.

Six is deliberately modest. NSE throttles aggressive callers with 401s, and the
cure — re-bootstrapping cookies and backing off — costs more than the requests
saved. Set it to 1 for the old sequential behaviour.

Measured back-to-back on the shipped 33-symbol watchlist, a full prefetch went
from **27.2s to 15.2s**. Treat that as indicative rather than precise: NSE's own
latency varies severalfold between runs, and repeat measurements ranged from
3.3s to 13.0s at the same setting. The structural win is that fetches overlap
instead of blocking, and it grows with the size of the universe.

Rotation still exists for genuinely large universes: the engine scans
`data.symbols_per_tick` (default 40) and resumes where it left off. **Open
positions are managed every tick regardless of the rotation**, so nothing is
stranded waiting its turn, and their chains are prefetched too — a position at
its stop must not wait behind a scan.

## Strategies

All six are volatility structures — they express a view on *how much* the
underlying moves, not which direction.

| Strategy | Structure | Wants | Risk |
|---|---|---|---|
| `long_straddle` | Buy ATM call + put | Cheap IV, big move | Debit paid |
| `long_strangle` | Buy 0.25Δ call + put | Cheap IV, bigger move | Debit paid |
| `short_straddle` | Sell ATM call + put | Rich IV, quiet market | **Unbounded** |
| `short_strangle` | Sell 0.20Δ call + put | Rich IV, quiet market | **Unbounded** |
| `iron_condor` | Short strangle + wings | Rich IV, quiet market | Width − credit |
| `iron_butterfly` | Short straddle + wings | Rich IV, pinned market | Width − credit |

Only `long_straddle` is enabled by default. The two naked-short strategies also
require `risk.allow_naked_short: true` — they can lose more than the margin
blocked, and the risk manager refuses them otherwise.

Strikes are selected **by delta**, not by fixed offsets, so a 0.25Δ strike means
the same probability of finishing ITM on NIFTY as on a ₹300 stock.

### Entry gates

Every strategy passes through the same filters before it proposes anything:
DTE window, lot size known, ATM IV solvable, then a volatility-regime check.

That check prefers **IV rank** (where current IV sits in its own trailing
90-day range) and falls back to **absolute IV bounds** when there isn't enough
history yet — otherwise a fresh install would refuse to trade for its first
month. IV history builds up as the engine runs; `positions` and `scan` both show
how many samples exist.

### Term structure

IV rank compares today's volatility against its own trailing 90-day range. Good
signal, slow to arrive — a fresh install has no history and spends its first
month on crude absolute bounds. **Term structure needs no history at all**: it
reads several expiries at one moment and is readable on the very first tick.

```
$ option-trading termstructure

 Underlying      Front        Back   Slope  Front/Back          Shape
 NIFTY        3d 10.4%   24d 11.2%  +0.7pt       0.94x           flat
 RELIANCE    17d 18.8%   80d 12.3%  -6.5pt       1.53x  backwardation
 SBIN        17d 22.2%   80d 18.4%  -3.8pt       1.21x  backwardation
 LT          17d 18.2%   80d 22.0%  +3.7pt       0.83x       contango
```

Contango — back-month IV above front — is the ordinary shape, because more can
happen in more time. When it inverts, the market has priced something with a
date on it: earnings, a policy decision, a result. **A rich IV rank looks
identical either way**, and the two are very different trades.

So the premium-selling strategies carry `min_slope: -1.0` by default and refuse
to sell into a sharp inversion. Selling front-month premium in backwardation is
selling the risk that is elevated precisely because it is about to matter.

The floor is -1.0pt rather than zero so solver noise cannot block a trade, and
the same band decides `is_inverted` — two chains priced at an identical vol can
differ by a millionth of a point, which is not a signal.

Measuring it costs one chain fetch per expiry, so it is checked **after** the
IV-rank gate. A candidate rejected on volatility regime never pays for it.
`min_slope: null` switches it off; `max_slope` rejects steep contango instead.

## Ranking candidates

Clearing the gates makes a trade permissible, not good. Every candidate is
scored on the terminal distribution implied by its own ATM IV — the same
lognormal model that priced the legs:

```
long_straddle NIFTY 11Aug26: ATM 24650 straddle for 277.15 pts (0.80x the 346pt move)
    POP 43% EV -18 (win +12,791 / loss -9,484)

iron_condor SBIN 25Aug26: 940/990P - 1100/1150C for 11.20 pts credit on 50 wide
    POP 68% EV -494 (win +7,871 / loss -18,474)
```

Those are opposite bets and the difference matters. The straddle loses more
often than it wins and is paid for it; the condor wins two times in three and
gives it all back on the third. Ranking either one by win rate alone picks the
condor every time, which is how accounts get quietly destroyed.

**EV is measured against the market's own pricing.** The distribution is
risk-neutral, so a structure transacted at fair value scores exactly zero by
construction — this does not and cannot forecast profit. What moves it off zero
is the spread crossed at entry (always negative) and volatility skew, since one
ATM vol is applied across strikes that were each quoted on their own. Read it as
execution and skew edge. `POP` needs no such caveat: it is just the probability
mass beyond the breakevens.

Candidates are funded best-edge-first, so a tick that can only fill two slots
fills them with the two best trades. This previously sorted by rupee risk
ascending, which only ever meant *smallest first* — it funded more positions,
not better ones.

Both numbers are measured at expiry, while positions are usually closed early at
their target. That makes them conservative for long structures and optimistic
for short ones. Actual index returns also have fatter tails than lognormal, so
treat the tail probabilities as a floor.

### Replacing a holding

Once the book is full, a better candidate is normally just refused — slots are
first-come-first-served, so whatever arrived while capital was free keeps its
slot until an exit rule fires. `replacement` lets the engine evict the weakest
holding instead. It is **off by default**:

```yaml
replacement:
  enabled: false
  min_improvement: 2000.0    # rupees the candidate must win by, after both sides' costs
  min_hold_minutes: 60       # a fresh position is immune this long
  max_per_day: 3             # counted from the ledger, so a restart cannot reset it
```

Two things make the comparison honest.

**The incumbent is scored forward, not from entry.** Its basis is what closing
would realise right now — bid for a long leg, ask for a short one. Scoring
against the original fill would fold in P&L already banked, so a position up 20%
would look like it had less left to give and get evicted for having worked.

**The candidate is sized as if the slot were already free.** The risk manager
refused it for want of a slot, so it was never sized; comparing it at one lot
against a multi-lot holding would come down to which trade is bigger, and the
incumbent always wins that.

**Expect this to fire rarely, and that is correct.** The EV measure is
risk-neutral, so holding is worth roughly the exit spread you save while a new
trade costs roughly the entry spread you pay. Absent a real mispricing, a swap
cannot clear its own costs — four spread crossings plus STT on both sell sides.
What does trigger it is a holding that has decayed into something the market now
prices richly: a condor whose long wings have inflated to a vol well above ATM
is worth more sold than held, and the model sees that.

## Risk management

Everything is enforced in `engine/risk.py`, the only component that knows your
capital. Strategies always propose one lot; this is what sizes them.

- `max_risk_per_trade_pct` — per-trade budget, default 2% of capital
- `max_daily_loss_pct` — halts *new* entries for the day (counts unrealised too)
- `max_deployed_pct` — cap on total premium + margin at risk
- `max_positions` / `max_positions_per_underlying`
- `max_net_vega_pct` / `max_net_delta_pct` — the diversification limits
- `stock_expiry_buffer_days` — forced exit before physical settlement
- `allow_naked_short` — off by default

### Diversification is measured in greeks, not names

`max_positions` caps the *count* of trades, which says nothing about whether
they are the same bet. Five long straddles on five different underlyings look
diversified to a position counter and to a per-underlying limit, but they are
one large bet that volatility rises — and that is exactly what this engine did
on 2026-08-03, filling five slots with five long-vega trades in a single tick.

So the book's aggregate greeks are capped instead:

```
Exposure  delta +400,638 gamma +40,089 theta -3,088/day vega +3,286/pt
  net vega  44% of 7,500     net delta  401% of 100,000
```

Modelling correlation properly would need a covariance matrix estimated from
price history, which this project does not have and could not validate. Greeks
measure the shared exposure *directly* rather than inferring it: whatever the
names, long-vol trades add to net vega, and net vega is what loses money
together.

Netting is deliberate — a short-vol candidate against a long-vol book reduces
risk and is allowed through. Limits are checked in `try_enter`, at the last
point before the order goes out, so the book being measured is the real one.

**These gate new entries; they do not unwind existing drift.** The delta figure
above is real: straddles opened at the money whose underlyings have since run.
Nobody chose that exposure, it accumulated, and closing positions to correct it
is a churn decision the engine does not make for you.

### Holding across sessions

`market.square_off_time` is **null by default**, meaning positions are held
until they hit a target, a stop, `exit_dte`, or the settlement buffer.

Setting a time force-closes the whole book daily, and that contradicts every
strategy shipped here. They are multi-day structures: an iron condor earns by
time passing, and `target_pct: 50` is unreachable by anything closed the same
afternoon. Squaring off daily pays four spread crossings and STT for each day
the position would otherwise simply have been held.

It earns its keep in one case — being flat overnight with
`risk.allow_naked_short` enabled, where an opening gap can move against a short
leg before any stop can fire. The cheaper answer is usually to stop running
naked shorts rather than to force-close the defined-risk trades alongside them.

### Physical settlement

NSE stock F&O is **physically settled**. A short leg finishing in the money is a
share delivery obligation, which on a mid-cap can exceed the whole account.
Stock positions are therefore force-closed `stock_expiry_buffer_days` (default
3) before expiry — checked before the strategy's own exit rules and not
overridable by them. Index options are cash-settled and exempt, since forcing
them out early would only cost money.

**The buffer counts sessions, not calendar days.** It has to. Against the
25-Aug-2026 expiry, a 3-day *calendar* buffer first fires on Saturday the 22nd,
burns the weekend, and leaves Monday — one tradable day of a stated three.
Against a Monday expiry it would be consumed entirely and first get a chance to
act on expiry day itself, the one day it exists to avoid. Counting sessions
fires it on Thursday the 20th with three real chances to trade.

NSE trading holidays are not modelled — there is no holiday feed here, and
inventing one would be worse than the honest undercount. A holiday inside the
window still shortens the buffer by a day, which is a far smaller error than
the weekend was, and it errs toward closing early.

**Risk is measured to the stop, not to the theoretical worst case.** The engine
enforces that stop on every tick, and sizing a straddle as though it will be
held to zero makes nearly every trade look unaffordable on a retail account.

The caveat is real: a stop is not a guarantee. An overnight gap can carry a
position straight through it, and the loss is then bounded only by the
structure's max loss — or by nothing at all, for a naked short.
`max_deployed_pct` is the backstop, since it caps exposure regardless of stops.

If a trade is too big for the budget, it is **shrunk to fit** rather than
rejected — a smaller version of a good trade is still a good trade.

## Configuration

Everything lives in `config.yaml`, which overrides the defaults in
`src/option_trading/config.py`. Omit any block and its defaults apply.

| Block | Controls | Detail |
|---|---|---|
| `underlyings` | What to watch | [Choosing what to watch](#choosing-what-to-watch) |
| `risk` | Capital, position caps, per-trade budget, naked shorts | [Risk management](#risk-management) |
| `execution` | Paper vs live, fill model, slippage, brokerage | [Notes on correctness](#notes-on-correctness) |
| `filters` | Liquidity floors applied before any strategy sees a strike | — |
| `data` | Poll interval, cache TTL, retries, concurrency, state and recording directories | [Scan budget](#scan-budget) |
| `market` | Session open and close; optional daily square-off | — |
| `strategies` | Which strategies run, and every parameter each takes | [Strategies](#strategies) |
| `replacement` | Evicting a holding for a better candidate (off by default) | [Replacing a holding](#replacing-a-holding) |
| `risk_free_rate` | Annual rate used in Black-Scholes, ~6.5% for INR | — |

`option-trading strategies --params` prints every tunable parameter with its
default, which is more reliable than a table here that can drift out of date.

Three settings are worth understanding before changing them:

- **`risk.allow_naked_short`** — off by default. `short_straddle` and
  `short_strangle` do not run without it, because they can lose more than the
  margin blocked. There is no upper bound on the loss.
- **`execution.fill_model`** — `cross` pays the ask and hits the bid. `mid` is
  optimistic and is the most common reason a strategy looks profitable on paper
  and loses money live.
- **`execution.mode: live`** — refused. There is no broker adapter; see
  [Going live](#going-live).

## Notes on correctness

A few things here are less obvious than they look, and getting them wrong is
silent rather than loud.

**Options are priced off the forward, not spot.** NIFTY commonly trades a 10–20
point basis to spot from its dividend stream. Feeding spot into Black-Scholes
pushes that basis into the volatility term, which shows up as a fake call/put IV
gap at the same strike. Measured live on NIFTY: 6.6% call IV vs 9.8% put IV at
the same strike. Deriving the forward from put-call parity closes that gap to
0.01pp, and call/put deltas then sum to 1.0 as they must.

**NSE's `impliedVolatility` field is 0 on many strikes**, so IV is solved from
the mid price by bisection (not Newton — vega collapses on deep ITM/OTM strikes
and Newton diverges there). NSE's value is used only as a fallback.

**Fills cross the spread.** Buys pay the ask, sells hit the bid, plus configurable
slippage on top. Filling at mid is the most common reason a strategy looks
profitable on paper and loses money live — a straddle round trip crosses four
spreads, which is most of the edge. `test_round_trip_at_unchanged_prices_loses_the_spread`
pins this down.

**Costs are modelled properly** — STT (sell side only), exchange charges, SEBI
turnover, stamp duty (buy side only), GST on the right components. On a straddle
you pay these on every leg, twice.

**Margin is charged only above premium already paid.** A debit spread is fully
funded by its debit and attracts no margin; charging both would reserve the same
rupees twice. It's an approximation of SPAN + exposure, deliberately erring high.

**Lot sizes are fetched, never hardcoded.** NSE revises them per expiry month.
The fallback table in `data/lots.py` said NIFTY was 75; the live file said 65.

## Data source

There is no documented public NSE API. These are the endpoints its own
option-chain page calls, and they are guarded — requests need browser-like
headers plus cookies from loading the HTML pages first. The client bootstraps
cookies, retries with backoff, and re-bootstraps on failure.

Two things worth knowing, both verified against the live site:

- `/api/option-chain-indices` is **retired** and returns 404. The current
  endpoint is `/api/option-chain-v3`.
- `option-chain-v3` **requires an explicit `expiry` parameter**. Without it you
  get `{}` — a 200 response with an empty body, not an error.

Since this is scraping, it can break when NSE changes something. Data is also
snapshot-based (~1–3 min delayed), which is fine for the multi-hour holding
periods these strategies use, and not fine for anything faster.

## Going live

`mode: live` is refused — there's no broker adapter. Adding one means
implementing `brokers/base.py::Broker` and nothing else; the engine, strategies,
and risk manager never import a broker SDK.

For Zerodha Kite: `execute_legs` maps to `kite.place_order` per leg, plus the
partial-fill unwind that the interface requires. Two things the paper broker
doesn't simulate and a live adapter must handle: **order rejection** (margin,
freeze quantity, circuit limits) and **partial fills on multi-leg entries** —
a straddle with only the call filled is not a straddle, it's a naked
directional bet.

Before trading real money, run it in paper mode across a full expiry cycle and
compare the fills against what you'd actually have gotten.

## Tests

```bash
python -m pytest tests/ -q     # 265 tests
```

No network access — everything runs against synthetic chains built from
Black-Scholes at a known vol, so solving for IV must recover that vol. Analytics
are checked against identities (put-call parity, delta summing to 1, gamma/vega
matching across rights) rather than golden numbers.

## Layout

```
src/option_trading/
  models.py        OptionQuote, Leg, Proposal, Position
  config.py        YAML-backed config with defaults
  costs.py         STT, exchange, SEBI, stamp duty, GST
  margin.py        SPAN+exposure approximation, payoff math
  pricing.py       shared fill model (strategies and broker must agree)
  analytics/       Black-Scholes, greeks, IV solver, IV rank, term structure, POP/EV
  data/            NSE client, OptionChain, lot sizes
  strategies/      straddle, strangle, spreads + registry
  brokers/         Broker interface, PaperBroker
  engine/          risk sizing, portfolio greeks, runner loop
  store/           JSONL trade log, position state, chain recorder
  watchlist.py     watchlist files and @token expansion
  tradingdays.py   session counting for the settlement buffer
  cli.py           every command above
```

## Disclaimer

This is trading software. It can lose money. It is paper-only by default for
that reason. Options carry unbounded loss on the short side, the margin model
is an approximation, and the data source is undocumented and can break. Read
the code before you trust it with real capital.
