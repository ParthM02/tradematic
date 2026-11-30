# Tradematic strategy scripting — draft v1

> Implementation status: The language, portable strategy file, prediction-market easy-builder translation, and tick-based portfolio replay are implemented. Initial Neon version storage, separate activation requests, and a Pi polling/validation acknowledgement are implemented; live tick evaluation, paper or live trading, order ledger, and reconciliation are not. See [Writing Tradematic strategy scripts](frontend/STRATEGY_SCRIPTING.md) for the implemented language and replay assumptions. The [Neon database specification](NEON_DATABASE_SPEC.md) supersedes the original restart and deployment design below.

## Goal and scope

Create a small, restricted, PineScript-like strategy language and produce a portable file that a Python runtime on the Raspberry Pi can read. The easy builder remains available and generates the same strategy definition as the script editor. Backtesting and the eventual live runner should use the same strategy semantics and interpreter, with different data and execution adapters.

The immediate work is the language, validation, easy-builder representation, and the strategy file. Neon persistence, Pi polling, activation, paper trading, and live order placement are future integrations; this document records their intended behavior, not existing functionality. The recorder currently collects Coinbase spot and Webull event-contract data but does not place trades.

## Authoring and versioning

- A user can create a strategy in the easy builder or script editor. The builder covers a subset of the language and can generate a readable script. Advanced scripts do not need to round-trip into the builder; they must not be silently simplified.
- Saving creates an immutable version. Editing a saved strategy creates a new version; saving does not activate it. A saved version identifies the language version and its exact definition.
- The first version trades 15-minute and hourly prediction markets on BTC, ETH, and SOL. Coinbase spot data is an input to prediction strategies; direct coin trading is deferred. Prediction contracts are associated with an underlying asset and a strike. Coinbase spot is not necessarily the contract's settlement index.
- The strategy file is data for an installed, versioned interpreter, not a Python executable or shell script. It contains no credentials and cannot import code, access the filesystem or network, execute arbitrary Python, or modify its own runtime.

## Proposed v1 language

The syntax below is a proposal, not implemented PineScript or a promise of compatibility with it. It illustrates the intended scope and should be finalized before building the parser. A program declares its market universe, optional risk settings, reusable expressions, and entry rules. Whitespace is significant within blocks; `#` starts a comment. The editor reports errors with line and column, including unknown names, types, units, and invalid limits.

```text
strategy "Spot momentum"
market prediction
assets BTC, ETH
contract_duration 15m

pyramiding = false

let momentum = percent_change(spot.mid, 5m)

when elapsed >= 5m and momentum > 0.05%
     and yes.ask <= 60c and yes.spread <= 3c:
    buy yes 1 contracts limit 60c
```

This example submits a limit order to buy one YES contract when the condition is true. It is not a recommendation or an assertion that this strategy is profitable. In this proposal, `percent_change(x, 5m)` returns `(current / earlier - 1) * 100` as a percentage, and `0.05%` represents a 0.05 percent change. The exact syntax for multiline conditions and units remains to be finalized.

### Initial capabilities

- Arithmetic, comparison, Boolean operators, parentheses, named expressions, numeric and Boolean literals, and explicit time and price units. Operators must reject incompatible units instead of silently converting them.
- Observable prediction-market fields: asset, contract identifier, strike, open and close times, elapsed and remaining time, YES and NO bid/ask, and spread. Spot fields include the matching asset's Coinbase bid, ask, and midpoint.
- A small set of causal indicators: percentage change over a duration and a simple moving average. Exact sampling and warm-up semantics still need definition.
- A conditional entry to buy YES or NO with an explicit integer contract quantity. The script author chooses a market order or a limit order; limit orders specify their limit price. Orders remain open until the contract ends, when Webull automatically cancels outstanding orders, according to the intended venue behavior; verify this with the execution integration.
- For hourly markets select the strike nearest to current spot and up to two neighboring strike rungs on either side (up to five contracts). Recalculate this selection as spot moves; selection must handle unavailable rungs without inventing strikes. Tie handling remains to be specified.
- Evaluate rules on each Coinbase spot update and Webull market update, using the latest available data from the other feed. Record the event timestamp and use only observations available at that time. The ordering of simultaneous events remains to be specified.
- With pyramiding disabled, an outstanding order blocks new orders for that contract; the author can enable pyramiding. How to bound additional orders when pyramiding is enabled remains to be defined.
- V1 has no user-defined loops, imports, external calls, arbitrary code, custom functions, or strategy-directed cancellation/closing commands. Positions already held and orders already placed are not automatically cancelled or closed when a strategy changes, is deactivated, pauses, or restarts.

### Evaluation and execution boundary

Evaluation uses only information received by the decision time; historical replay must not use future records. For historical gaps, continue using available observations as though there were no interruption and prominently disclose data gaps in results. Do not fabricate ticks or imply that the missing period was actually observed. Exact indicator behavior across gaps remains to be defined.

Quote age means the time since the most recent relevant market or spot quote. A proposed live default is a maximum age of **2 seconds for the contract quote and 10 seconds for the spot quote**, measured at decision time; these are starting assumptions for review, not empirically verified guarantees. If a field needed to submit an order has no usable quote, a live order cannot be priced from it. Historical gap handling and live quote freshness are distinct: a warning does not turn a missing live quote into an executable price. How freshness applies to market orders and how to handle an unreliable feed timestamp need final decisions.

An order intent must identify the strategy version, market, side, quantity, decision time, and order type; a limit order also specifies its limit price. A live execution adapter, not the script interpreter, is responsible for routing it. Replays must state their latency, quote, fee, fill assumptions, and data gaps; backtest fills are estimates and do not guarantee live execution.

## Risk limits

The replay supports optional script-defined maximum exposure, daily loss, and submitted orders per contract, with equivalent easy-builder fields. Exposure includes the entry cost of open positions and reserved order funds. Daily loss is measured against marked equity at the start of each UTC day and, once reached, blocks new orders for the rest of the day; existing orders remain open. These controls are enforced in replay only, not by a live Pi runner.

The restart decision has changed: the proposed runner will recover the Neon ledger and reconcile it with Webull before resuming. Live risk limits require reliable account state and persisted daily-loss information; if they cannot be reconstructed, the runner must remain paused. See [the Neon database specification](NEON_DATABASE_SPEC.md) for the proposed design and remaining decisions.

## Portable strategy file

The compiler produces a deterministic, versioned JSON document containing the validated strategy's identity, language version, market universe, pyramiding setting, and typed expressions and actions in a restricted abstract syntax tree (AST). It also records the source script for inspection. The file must have a documented schema and a stable content hash computed over a specified canonical representation. A runtime checks the schema, language and engine versions, hash, allowed operations, types, and units before accepting it. An unsupported or malformed file must not run.

The precise AST schema, canonicalization, and hash algorithm are implementation decisions to specify and test before publishing files. Avoid embedding executable Python, secrets, or environment-specific connection strings in the file. A content hash detects accidental changes but is not authentication or proof that the file is trusted.

## Intended deployment lifecycle (later phase)

- Store immutable strategy versions and their definitions in Neon Postgres. Object storage can be added for large artifacts if needed; it is not required for small strategy files. There is no user login in the initial prototype. Neon credentials stay on the server and Pi, never in browser code, and activation controls remain private.
- An explicit activation assigns a specific saved version, Pi, and paper or live mode. The Pi polls for assignments every **15 minutes** by default; the interval is configurable for demonstrations. Saving alone does not activate a strategy. Live enforcement of risk limits remains to be implemented, as described above.
- After the Pi validates and loads the assigned version, it records confirmation in a status-table field. The status must identify the Pi, exact version and mode, state, last successful poll, and last activation result; it must distinguish requested state from what actually loaded. Failed validation is reported rather than acknowledged as active.
- On the first failed Neon poll, pause trading. After a successful poll confirms the same assignment, resume automatically. Paused means no new strategy-generated orders; it does not cancel existing orders or close positions. Existing orders may still fill and positions may change while paused. The behavior when the assignment changes or an acknowledgement write fails remains to be specified.
- On a Pi restart, start paused and reconcile orders, fills, positions, and risk state against Neon and Webull before resuming. Cancellation and position closing remain later work. The detailed recovery design is in [the Neon database specification](NEON_DATABASE_SPEC.md).

## Verification requirements

- Parser and validator tests for valid programs, syntax errors, units, unknown names, and unsupported constructs.
- File round-trip, schema/version compatibility, deterministic hash, malformed-file rejection, and easy-builder equivalence tests.
- Fixed recorded-data fixtures proving no lookahead, documented gap and freshness behavior, entry conditions, contract identity, and pyramiding behavior. Add risk-limit tests when those controls are implemented.
- Once the Pi runner exists: tests for activation confirmation, polling failures, paused behavior, restart behavior, and preservation of existing orders and positions. Paper-trading tests should precede live use.

## Open decisions

1. When pyramiding is enabled, what limits repeated tick-triggered orders?
2. Which Webull market event types trigger evaluations, and how are simultaneous Coinbase and Webull events ordered?
3. How are tied hourly strikes handled? Which active 15-minute contract is selected?
4. Are the proposed 2-second contract and 10-second spot freshness thresholds acceptable? Define indicator sampling, warm-up, and use of observations across historical gaps.
5. Define how live risk controls behave across a restart without reconciliation.
6. What happens if the activation acknowledgement write fails, or the assignment changes after a Neon outage? When should a newly loaded version begin evaluating?
7. Is a backtest required before live activation, or merely shown alongside the activation control?
