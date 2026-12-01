# Tradematic database example rows

These fictional examples use fields from the current Django models. UUIDs,
timestamps, and monetary values are illustrative. For the complete field
definitions, see [models.py](frontend/models.py).

## Strategy selection

| Table | Example values |
| --- | --- |
| `tradematic_strategies` | `name = Favorite example`, `owner = local` |
| `tradematic_strategy_versions` | `version_number = 2`, `schema_version = 1`, `language_version = 1` |
| `tradematic_assignment` | `id = 1`, `requested_version_id = <version UUID>`, `generation = 4`, `enabled = true`, `mode = paper` |
| `tradematic_runner_status` | `id = 1`, `observed_generation = 4`, `loaded_version_id = <version UUID>`, `state = loaded` |

## Paper and live records

| Table | Example values |
| --- | --- |
| `tradematic_paper_account` | `id = 1`, `revision = 2`, `state = <simulated ledger JSON>` |
| `tradematic_paper_events` | `strategy_version_id = <version UUID>`, `kind = fill`, `data = <event JSON>` |
| `tradematic_broker_observations` | `environment = prod`, `observed_at = 2026-12-01 04:01:00 UTC` |
| `tradematic_live_runner` | `id = 1`, `generation = 5`, `status = active`, `lease_until = 2026-12-01 04:01:45 UTC` |
| `tradematic_live_orders` | `client_id = <client order ID>`, `ticker = KXBTC15M-EXAMPLE`, `side = yes`, `status = FILLED`, `filled_quantity = 1`, `filled_price = 0.54`, `settlement_outcome = yes` |
| `tradematic_live_settlements` | `activity_id = <Webull activity ID>`, `ticker = KXBTC15M-EXAMPLE`, `amount = 1.00` |

[Data model and execution workflow](NEON_DATABASE_SPEC.md)
