# Writing Tradematic strategy scripts

Strategy scripts describe entry rules for prediction markets. In the Strategy Lab, open **Configuration → Script editor**, enter a script, and select **Validate & compile**. If validation succeeds, **Download JSON** saves a versioned strategy file containing the source and compiled rules. If you edit the source, validate again before downloading.

You can also select **Create starter from easy builder** after choosing Prediction markets and configuring the easy builder. The easy builder and script editor use the same prediction strategy compiler and replay. Creating a script copies the builder's strategy and replay settings into the editor.

The easy builder's risk fields use `0` to disable a limit. In a script, omit the corresponding declaration instead. The generated script is an editable starting point: later changes to it do not update the easy builder, and advanced scripts are not converted back into builder settings.

**Current status:** Scripts can be validated, downloaded, replayed, and saved as versioned artifacts in the Strategy Lab. A separate activation request can be polled and validated by the Pi runner; the runner does not yet evaluate live feeds or trade. The JSON file does not place trades. The replay supports scripted exposure, daily-loss, and per-contract order limits. Selling, cancellation, and automatic position closing are not implemented.

## A first script

```text
# Buy one YES contract when spot momentum is positive
strategy "Spot momentum"
market prediction
assets BTC, ETH
contract_duration 15m
pyramiding false

let momentum = percent_change(spot.mid, 5m)

when elapsed >= 5m and momentum > 0.05% and yes.ask <= 60c:
    buy yes 1 contracts limit 60c
```

The script declares the markets, computes the percentage change in the Coinbase spot midpoint over five minutes, and describes a limit buy when the condition holds. `0.05%` means 0.05 percent, not 5 percent. `60c` means $0.60 per contract. This is an example of syntax, not a tested or recommended strategy.

## Required declarations

Each script must contain each of these declarations exactly once, and at least one rule:

| Declaration | Accepted values | Meaning |
| --- | --- | --- |
| `strategy "Name"` | A quoted name, 1–80 characters | Name included in the file. |
| `market prediction` | `prediction` | Prediction markets only. |
| `assets BTC, ETH` | One or more unique values from `BTC`, `ETH`, `SOL` | Underlying assets. Separate multiple assets with commas. |
| `contract_duration 15m` | `15m` or `hourly` | Contract duration. |
| `pyramiding false` | `true` or `false` | Whether the prototype evaluator can emit intents when an outstanding order is supplied. |

Declarations and keywords are case-sensitive. Lines beginning with `#` are comments; blank lines are ignored. Comments must occupy their own line. The strategy name uses JSON-style double quotes.

## Optional risk limits

These optional declarations belong alongside the required declarations. Omit one to leave that limit disabled; a declared limit must be positive.

```text
max_exposure 1000usd
max_daily_loss 100usd
max_orders_per_contract 5
```

- `max_exposure` caps the sum of entry costs and fees for open positions plus cash reserved for outstanding orders. The replay reserves the limit price per contract for a limit order and $1 per contract for a market order, plus a conservative fee estimate.
- `max_daily_loss` pauses **new** orders for the remainder of the UTC day once portfolio equity falls by that dollar amount from the day's starting equity. Equity includes open positions marked to the latest recorded bid. Existing orders remain active and may still fill after the limit is reached.
- `max_orders_per_contract` caps submitted orders for each contract over its lifetime, including orders that don't fill. It works with either setting of `pyramiding` and can bound repeated entries after fills.

These limits apply to the replay only. The Pi runner can load a strategy but does not yet execute it or enforce risk limits. Replay risk state does not establish what the Pi will know about existing orders or positions after a restart.

## Rules and orders

A rule starts with `when`, has a condition ending in a colon, and is followed by one indented order. Conditions may continue on indented lines:

```text
when remaining <= 5m and no.ask < 40c:
    buy no 2 contracts market
```

This is a rule fragment; add the required declarations to make a complete script. Supported actions are:

```text
buy yes 1 contracts market
buy no 2 contracts limit 45c
```

Use `yes` or `no`, a whole-number quantity from 1 to 10,000, and `market` or `limit` followed by a price in cents. Limit prices must be strictly greater than `0c` and strictly less than `100c`. The current syntax requires the word `contracts`, including for a quantity of one. There can be up to 20 rules; each rule has one order action. Place variables before the rules that use them.

In replay, `pyramiding false` prevents a new order for a contract while an earlier order for it is outstanding. If more than one rule is true in the same evaluation, only the first matching rule is used. With `pyramiding true`, all matching rules can submit orders, subject to cash and risk limits. Once an order fills, a still-true condition can submit another order even when pyramiding is disabled; use `max_orders_per_contract` to limit repeated entries. The evaluator itself does not submit exchange orders; live order management belongs to a future execution adapter.

## Market fields

| Field | Type | Meaning |
| --- | --- | --- |
| `elapsed` | Duration | Time since contract open. |
| `remaining` | Duration | Time until contract close. |
| `spot.bid`, `spot.ask`, `spot.mid` | Spot price | Coinbase bid, ask, and midpoint for the underlying. |
| `strike` | Spot price | Contract strike. |
| `yes.bid`, `yes.ask`, `yes.spread` | Contract price | YES bid, ask, and spread. |
| `no.bid`, `no.ask`, `no.spread` | Contract price | NO bid, ask, and spread. |
| `position.yes_qty`, `position.no_qty` | Number | Filled contracts held on each side of the current contract. |
| `position.yes_avg`, `position.no_avg` | Contract price | Average entry cost per filled contract, including fees; unavailable when the side has no position. |
| `position.yes_pnl`, `position.no_pnl` | USD | Unrealized P&L for each side, using the latest recorded bid and including entry fees; zero when no contracts are held. |
| `orders.open` | Number | Outstanding orders for the current contract. |
| `orders.submitted` | Number | Accepted submissions for the current contract, including filled and expired orders. Rejected attempts do not count. |
| `portfolio.equity` | USD | Shared cash plus marked value of open positions. |
| `portfolio.cash` | USD | Cash available for new orders, after reservations. |

Position and order fields apply to the contract being evaluated, not all contracts for an asset. Portfolio fields cover all selected contracts and assets. In replay, orders can fill after a later book update, so position fields change when the fill is processed. A stale mark retains the last observed bid. These values are replay state; the future live runner must supply reconciled state before using the same fields.

Spot prices and contract prices are different types. `spot.mid > strike` is valid, as is `yes.ask <= 60c`; `spot.mid > 60c` is not. There is currently no literal syntax for a dollar-denominated spot price, so compare spot fields to other spot fields, such as `strike` or an SMA.

## Values, comparisons, and conditions

Use duration suffixes `s` and `m`, contract-price suffix `c`, dollar suffix `usd`, and percentage suffix `%`:

| Example | Meaning |
| --- | --- |
| `30s`, `5m` | 30 seconds, five minutes. |
| `60c` | $0.60 per contract. |
| `0.05%`, `-0.10%` | Percentage points. |
| `3` | A unitless number. |
| `100usd` | 100 dollars. |

Comparisons are `<`, `<=`, `>`, `>=`, `==`, and `!=`. Values on both sides must have matching types. Combine conditions with `and`, `or`, and parentheses. Addition and subtraction require matching types. Multiplication requires at least one unitless operand; division accepts a unitless divisor or two matching types (yielding a unitless number). Division by zero produces an unavailable value, so a condition depending on it cannot match. Chained comparisons and `not` are not supported. Write a range as `yes.ask > 20c and yes.ask < 60c`.

Named expressions use `let`. Names must start with a lowercase letter or underscore and contain only lowercase letters, digits, and underscores. Define each name once before referring to it. Up to 32 names are supported.

```text
let cheap_yes = yes.ask <= 40c
when cheap_yes and remaining <= 5m:
    buy yes 1 contracts limit 40c
```

## Functions and bounded loops

Define a reusable expression before its use with `fn`. Arguments are expressions; the compiler substitutes them into the function body and checks their types at each call. Functions have at most eight arguments, cannot be recursive, and cannot place orders. A script can define up to 16 functions.

```text
fn midpoint(a, b) = (a + b) / 2
let mid = midpoint(yes.bid, yes.ask)
when mid < 50c
    and orders.submitted < 2:
    buy yes 1 contracts limit 50c
```

To generate similar rules, use an inclusive compile-time loop. It expands into ordinary rules and is not a live runtime loop. Bounds must be nonnegative integers, with at most 16 iterations; the expanded script is still limited to 20 rules. Use `{name}` to insert the current integer into a rule or order. Loops can contain rules only and cannot be nested.

```text
for minute in 1..3:
    when elapsed == {minute}m:
        buy yes {minute} contracts market
```

## Indicators

Indicators accept a price field or an arithmetic price expression, including one named with `let`, and a duration greater than zero and no longer than 24 hours. An expression must draw from a single feed (spot or contract book); nested indicators, position fields, and mixed-feed expressions are not supported as indicator inputs. Each historical observation is evaluated using the fields recorded at that update.

- `percent_change(spot.mid, 5m)` returns `(current / earlier - 1) × 100`, in percentage points. The prototype uses the latest available observation at or before the start of the window. If there is no such observation, the current field is missing, or the earlier value is zero, the result is unavailable.
- `sma(spot.mid, 5m)` returns the observation-weighted mean of available observations in the window and the current value. The prototype requires at least one observation at or before the window start before it returns a value. This is a mean of observations, not a time-weighted average or a minute-candle SMA.

Additional indicators use one-minute closes, with the current observation as the provisional close of the current minute. Their duration must be a whole number of minutes from `2m` to `1440m`; missing minutes make the result unavailable until the window is complete.

- `ema(spot.mid, 10m)` is a finite-window exponential average over 10 closes, seeded with the oldest close and using `2 / (10 + 1)` as its smoothing factor. It is not a continuously seeded EMA.
- `rsi(spot.mid, 14m)` is a simple, non-Wilder RSI based on the arithmetic mean of 14 gains and losses from 15 closes. It returns a unitless value from 0 to 100; a flat window returns 50. Compare it to a unitless number, such as `rsi(spot.mid, 14m) < 30`.
- `bb_upper(spot.mid, 20m)` and `bb_lower(spot.mid, 20m)` are the arithmetic mean of 20 closes plus or minus two population standard deviations. Their result has the same price type as the field.
- `volatility(spot.mid, 20m)` is the population standard deviation of 20 one-minute percentage returns from 21 closes. Its result is in percentage points; it is not annualized.

Available contract-price fields can be used too, for example `sma(yes.ask, 30s)` or `sma((yes.ask + yes.bid) / 2, 30s)`. The prototype skips missing observations for `sma` and `percent_change`, while the new minute-based indicators require consecutive minutes. Gaps can make results misleading. It does not implement live quote-age checks or live feed handling. Conditions requiring an unavailable value do not match, except where another Boolean branch already determines the result (`false and unavailable` is false; `true or unavailable` is true).

## More examples

Buy YES with a market order if spot is above the strike near the end of a 15-minute contract:

```text
strategy "Spot above strike"
market prediction
assets BTC
contract_duration 15m
pyramiding false

when remaining <= 2m and spot.mid > strike and yes.ask <= 70c:
    buy yes 1 contracts market
```

A market order does **not** have a limit price. The `yes.ask <= 70c` condition is a signal check, not a guarantee that a future live fill will occur at or below 70 cents.

Use a limit order on an hourly market when spot has fallen over five minutes:

```text
strategy "Hourly downside"
market prediction
assets BTC, ETH, SOL
contract_duration hourly
pyramiding false

let change = percent_change(spot.mid, 5m)
when elapsed >= 10m and change < -0.10% and no.ask <= 55c:
    buy no 1 contracts limit 55c
```

The replay selects the nearest available hourly strike plus two neighboring rungs on each side as spot changes. The live runner is not implemented.

## Script replay

Choose up to seven UTC days and starting equity in the script editor, set the execution assumptions, then select **Run script replay**. The script itself chooses assets and contract duration. The replay evaluates on recorded Coinbase ticker and Webull book updates in receive-time order. Input Parquet timestamps have millisecond precision; exact duplicate records are removed and book updates come before spot updates when timestamps tie. This is a deterministic approximation where the original cross-feed order within a millisecond is unknown. The date range must contain complete, settled markets with recorded strikes; results therefore exclude markets without those records.

The script editor defaults to a maximum book age of 2 seconds, maximum spot age of 10 seconds, and order latency of 0 milliseconds. Quote age is the time since the last recorded update: a stale or invalid book or spot quote prevents a new signal from placing an order, and a stale book cannot be used for a fill. An invalid spot update remains unavailable until a valid update arrives. These are adjustable replay assumptions, not live-feed guarantees. The easy builder has separate age and latency controls; **Create starter from easy builder** copies their current values to the script editor.

Choose **Fixed fee**, **Kalshi taker**, or **Polymarket crypto taker**. Fixed fees are entered in cents per contract. For quantity `C` and price `P` in dollars, the Kalshi estimate uses `0.07 × C × P × (1 − P)`, rounding cost plus fee up to a centicent. The Polymarket estimate uses the same formula with a rate of 0.05 for BTC 15-minute markets and 0.01 otherwise, rounded to five decimal places. These are schedule assumptions, not historical market-specific fees; the Polymarket option is a comparison applied to the recorded quotes, not a replay of Polymarket order books.

A generated market order attempts a fill at the next recorded book update after the configured latency. A limit order that is marketable at arrival can fill at or below its limit; a resting order only fills if a later ask moves **strictly through** its limit. This is a conservative queue approximation, not an exact queue-position model: the recordings cannot establish your actual place in the queue. The replay uses displayed size, assumes full fills, and does not simulate hidden liquidity, partial fills, or slippage. An unchanged price and size does not restore liquidity already consumed by simulated fills; increased displayed size adds only the increase, and a price change resets the available size. The recording cannot reveal all replenishment, so this assumption can miss fills.

Starting cash is shared across selected assets. Cash is reserved for open orders and spent on fills, so the replay rejects orders that exceed available funds. Open positions are marked to the most recently observed bid. **Settlement delay** sets how many whole seconds after contract close the replay releases proceeds using the recorded outcome; `0` means instant settlement, and the maximum is 604,800 seconds (seven days). Existing orders expire at contract close regardless of the delay. Until settlement, the position retains its last recorded bid mark, its entry cost continues to count toward exposure, and its proceeds are unavailable for new orders. A position still awaiting settlement at the end of the replay remains marked at its last bid; its fill is excluded from win rate and shown in the replay details. Actual settlement timing and the value of an expired, unsettled contract may differ from these assumptions.

If a mark becomes stale, the last observed bid remains in use; the chart retains each minute's first, last, high, and low equity, while drawdown is calculated on updates. Script controls set book and spot quote-age limits and order latency. Sharpe uses UTC daily portfolio equity with a zero risk-free rate; events exactly at midnight belong to the new day. Missing data can hide trades, and short runs may not produce a Sharpe ratio. Fees can use a fixed amount or the displayed Kalshi or Polymarket comparison models.

The output reports return, filled trades, ending equity, maximum drawdown, daily-equity Sharpe ratio, and win rate. Win rate counts filled orders with a positive net settlement result. Hover over the equity chart for the displayed point's time, equity, P&L, and return. The replay details also report expired limits and orders rejected by cash or risk limits; a persistent signal can generate many rejected attempts.

Missing data, millisecond ordering, unobserved queue position, assumed fills, and latency can materially change results. A still-true signal can place another order after a prior order fills, even with pyramiding disabled; use `max_orders_per_contract` to bound entries.

```text
strategy "RSI and bands"
market prediction
assets BTC
contract_duration 15m
pyramiding false

let momentum = rsi(spot.mid, 14m)
let lower = bb_lower(spot.mid, 20m)
when elapsed >= 3m and momentum < 30 and spot.mid < lower and yes.ask <= 65c:
    buy yes 1 contracts limit 65c
```

This is a syntax example, not a recommendation. An indicator remains unavailable until it has its required history.

## Troubleshooting

- **“Declare strategy, market, assets, contract_duration, and pyramiding.”** Check that each declaration is present exactly once. Use `pyramiding false`, without an equals sign.
- **“Compare values with matching units.”** Add the appropriate suffix or compare two fields of the same type, for example `elapsed >= 5m` or `spot.mid > strike`.
- **“Unsupported expression or unknown name.”** Check spelling, define variables before use, and use only the fields and operators listed above.
- **“Expected an indented buy order.”** Put one supported `buy` action on the line following a `when` condition, indented with spaces.
- **“Limit price must be between 0c and 100c.”** Use a limit strictly between those values.

Scripts are limited to 16 KB. The downloaded artifact includes a SHA-256 hash for consistency checking; the hash does not authenticate who created the file. The planned behavior and open design decisions are in [SCRIPTING_SPEC.md](../SCRIPTING_SPEC.md).
