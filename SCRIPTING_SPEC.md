# Tradematic strategy scripting specification

## Authoring and replay

Tradescript in Strategy Lab compiles prediction-market strategies for BTC, ETH,
and SOL. A script declares a 15-minute or hourly market universe, a pyramiding
setting, optional risk limits, named expressions, and conditional buy rules.
The prediction-market easy builder generates source for the same compiler.
[Tradescript guide](frontend/STRATEGY_SCRIPTING.md)

```text
strategy "Spot momentum"
market prediction
assets BTC, ETH
contract_duration 15m
pyramiding false
max_orders_per_contract 1

let momentum = percent_change(spot.mid, 5m)

when elapsed >= 5m and momentum > 0.05% and yes.ask <= 60c:
    buy yes 1 contracts limit 60c
```

This rule evaluates the five-minute change in the Coinbase spot midpoint and
requests one YES contract at a limit of 60 cents when the condition matches.
Replay evaluates recorded market and spot updates and applies the selected
quote ages, latency, fees, and settlement delay.

## Portable artifact

| Key | Value |
| --- | --- |
| `schema_version` | `1` |
| `language` | `tradematic-script` |
| `language_version` | `1` |
| `strategy` | Name, market, assets, contract duration, pyramiding, typed definitions and rules, and optional risk limits |
| `source` | Strategy source text |
| `sha256` | Digest of the canonical UTF-8 JSON for the other fields |

Canonical JSON sorts object keys, uses compact separators, preserves Unicode,
and requires finite numbers. Runtime validation recompiles the source and
compares the artifact to the compiler output. The digest checks content
integrity. [Compiler](frontend/strategy_language.py) · [Runtime](frontend/strategy_runtime.py)

## Saving and running a version

Save creates an immutable strategy version in the active workspace database.
The recorded demo uses local SQLite. The connected workspace stores versions in
Neon Postgres. **Saved Strategies** requests an exact version for the Pi, and
the Dashboard shows the requested mode and runner confirmation. Paper execution
simulates trades from the feed. Live execution routes orders through Webull.

The execution workers enforce the script's exposure, daily-loss, and
per-contract order limits using their own account state. The live worker
reconciles prior order intents with Webull and uses a database lease and
generation checks when recording a new intent. Use the Dashboard's **Pause strategy**
action to stop new strategy orders.
[Database and runner behavior](NEON_DATABASE_SPEC.md)
