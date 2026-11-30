# Tradematic Neon tables: example data and column guide

This is a **mockup**, not a database that has been created. All names, orders, prices, times, and identifiers below are fictional. It illustrates the proposed design in [NEON_DATABASE_SPEC.md](NEON_DATABASE_SPEC.md); final columns and constraints may change as the Webull integration is verified.

Each table below shows one example row vertically: the **Example** column is what that row might contain. Times are UTC. `NULL` means no value is known or applicable. Money is in US dollars, and a contract price of `0.58` means 58 cents per contract. Identifier labels such as `strategy-A` represent UUIDs in the actual database; matching labels refer to the same row.

The fictional scenario is a Pi running version 2 of a BTC prediction strategy in **paper mode**. It submitted an order for two YES contracts, both filled, and now holds that position.

## At a glance

| Table | What it answers |
| --- | --- |
| `strategies` | What strategies has the user created? |
| `strategy_versions` | What exact script and compiled rules were saved? |
| `runners` | Which Pi or other runner is this? |
| `broker_accounts` | Which paper or live account is used? |
| `assignments` | What strategy does the user want this Pi to run? |
| `assignment_events` | How have activation requests changed over time? |
| `runner_status` | What has the Pi actually loaded, and is it able to trade? |
| `runner_events` | What status changes has the Pi reported? |
| `runner_leases` | Which process currently owns the right to trade on the account? |
| `orders` | What orders did the strategy intend or submit, and what is their latest known state? |
| `order_events` | What happened to each order over time? |
| `fills` | What individual executions are known for an order? |
| `positions` | What positions does the account currently hold? |
| `reconciliation_runs` | Did the Pi successfully compare its ledger with the broker? |
| `risk_day_state` | What daily-loss baseline and pause state apply today? |

The event and lease table columns below are proposed details for the existing spec; they are not finalized migration definitions.

## Strategies and versions

### `strategies`

One row per strategy. It is the stable identity visible in the strategy list; editing the script creates another version rather than replacing its history.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `strategy-A` | Unique strategy identifier. |
| `name` | `BTC Momentum` | Display name. |
| `created_at` | `2026-11-29 08:00:00 UTC` | When the strategy was created. |
| `archived_at` | `NULL` | When it was archived, if applicable. Archiving does not cancel orders. |

### `strategy_versions`

One immutable row per saved version. The artifact is the same kind of validated JSON the script editor can currently download.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `version-B` | Unique identifier for this exact saved version. |
| `strategy_id` | `strategy-A` | Strategy this version belongs to. |
| `version_number` | `2` | Version number within the strategy. |
| `artifact` | `{ "schema_version": 1, "language_version": 1, "strategy": { … }, "source": "…", "sha256": "…" }` | Complete validated script and compiled strategy definition. The example is abbreviated and is not runnable. |
| `artifact_sha256` | `<64-character hash>` | Hash used to check that the artifact has not changed. |
| `schema_version` | `1` | Artifact format version, checked against the artifact. |
| `language_version` | `1` | Scripting language version, checked against the artifact. |
| `created_at` | `2026-11-29 08:01:00 UTC` | When this version was saved. |

Saving a version does not change what the Pi runs. Activation is a separate request.

## Runner and account

### `runners`

One row per registered Pi or runner, independent of how often its process restarts.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `runner-P` | Stable identifier for the Pi. |
| `name` | `Office Pi` | Friendly name shown in the frontend. |
| `created_at` | `2026-11-29 08:00:00 UTC` | When the runner was registered. |
| `disabled_at` | `NULL` | When this runner was disabled, if applicable. |

### `broker_accounts`

One row per account used by the runner. Paper and live accounts are separate so their results and risk state cannot be mixed.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `account-paper` | Internal account identifier. |
| `venue` | `paper` | The execution adapter; a live account would use `webull`. |
| `mode` | `paper` | Whether orders are simulated or live. |
| `label` | `Paper account` | Non-secret name shown to the user. The exact column name is proposed. |
| `created_at` | `2026-11-29 08:00:00 UTC` | When this account record was created. |

A stable Webull account identifier may also be needed for live reconciliation. It is not a password, but should still be access controlled. Credentials and tokens do not belong in this table.

## Activation and status

### `assignments`

The **requested** state for a Pi: what the user wants it to run. There is one current row per runner.

| Column | Example | Purpose |
| --- | --- | --- |
| `runner_id` | `runner-P` | Pi receiving the request; also the row's primary key. |
| `generation` | `7` | Increasing request number. It changes whenever the requested assignment changes. |
| `requested_version_id` | `version-B` | Exact strategy version requested. May be `NULL` when disabled. |
| `broker_account_id` | `account-paper` | Account requested for this run. |
| `requested_mode` | `paper` | Requested paper or live mode. |
| `requested_enabled` | `true` | Whether the user wants the runner enabled. |
| `updated_at` | `2026-11-29 08:02:00 UTC` | When the request last changed. |

### `assignment_events`

Append-only history of activation, changes, and deactivation. The following column names are proposed; the spec requires the request generation, requested values, time, and reason.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `assignment-event-7` | Unique event identifier. |
| `runner_id` | `runner-P` | Runner whose assignment changed. |
| `generation` | `7` | Assignment generation created by this request. |
| `requested_version_id` | `version-B` | Version requested at that time. |
| `broker_account_id` | `account-paper` | Account requested at that time. |
| `requested_mode` | `paper` | Mode requested at that time. |
| `requested_enabled` | `true` | Whether the request enabled the runner. |
| `reason` | `User activated strategy` | Why the request was made, when known. |
| `created_at` | `2026-11-29 08:02:00 UTC` | When the request was recorded. |

### `runner_status`

The **observed** state reported by the Pi. It can differ from `assignments` while a request is waiting for the next poll, or if loading or reconciliation failed.

| Column | Example | Purpose |
| --- | --- | --- |
| `runner_id` | `runner-P` | Runner reporting its state; also the row's primary key. |
| `boot_id` | `boot-3` | Identifies this particular process start. A restart gets a new ID. |
| `observed_generation` | `7` | Latest assignment generation the Pi confirmed. |
| `loaded_version_id` | `version-B` | Version the Pi actually validated and loaded. |
| `loaded_mode` | `paper` | Mode actually loaded by the Pi. |
| `state` | `active` | Current reported state, such as `reconciling`, `active`, `paused`, or `error`. |
| `reason_code` | `NULL` | Machine-readable reason when paused or in error. |
| `message` | `NULL` | Sanitized explanation for the frontend, if needed. |
| `last_successful_poll_at` | `2026-11-29 08:03:00 UTC` | Last time the Pi successfully polled Neon. |
| `last_reconciled_at` | `2026-11-29 08:05:00 UTC` | Last completed reconciliation. |
| `heartbeat_at` | `2026-11-29 08:05:00 UTC` | Last recorded runner heartbeat. |
| `updated_at` | `2026-11-29 08:05:00 UTC` | When this status row was last updated. |

If `assignments.generation` is `8` but `runner_status.observed_generation` is `7`, the new request has not been confirmed. A stale heartbeat means the status is **unknown**, not proof that the Pi is offline.

### `runner_events`

Append-only status history. These columns are proposed; events can only be written when Neon is reachable.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `runner-event-1` | Unique event identifier. |
| `runner_id` | `runner-P` | Runner reporting the transition. |
| `boot_id` | `boot-3` | Process start that reported it. |
| `observed_generation` | `7` | Assignment generation associated with the event, if known. |
| `state` | `active` | State reached by the runner. |
| `reason_code` | `NULL` | Machine-readable reason, if applicable. |
| `message` | `Reconciliation complete` | Sanitized context. |
| `created_at` | `2026-11-29 08:03:05 UTC` | When the transition was recorded. |

### `runner_leases`

Proposed ownership record that helps keep two Pi processes from trading the same account simultaneously. The lease uses database time and requires renewal; it does not by itself fence a stale process at Webull.

| Column | Example | Purpose |
| --- | --- | --- |
| `broker_account_id` | `account-paper` | Account protected by the lease; proposed primary key. |
| `runner_id` | `runner-P` | Runner holding the lease. |
| `boot_id` | `boot-3` | Specific process start holding it. |
| `fencing_generation` | `12` | Increasing ownership generation used to reject stale database writes. |
| `expires_at` | `2026-11-29 08:06:00 UTC` | Database-time expiry unless renewed. |
| `updated_at` | `2026-11-29 08:05:00 UTC` | Last successful lease update. |

## Orders, fills, and positions

### `orders`

One row per order intent or observed order, with its latest known state. Related history belongs in `order_events` and `fills`.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `order-1` | Internal order identifier. |
| `runner_id` | `runner-P` | Runner that generated the order. |
| `boot_id` | `boot-3` | Process start that generated it. |
| `assignment_generation` | `7` | Assignment generation active when the order was created. |
| `strategy_version_id` | `version-B` | Exact version responsible for the order. |
| `broker_account_id` | `account-paper` | Account associated with it. |
| `mode` | `paper` | Paper or live; paper orders are never Webull orders. |
| `contract_id` | `EXAMPLE-BTC-15M` | Contract identifier. This is a fictional symbol. |
| `side` | `yes` | Prediction outcome purchased: YES or NO. |
| `quantity` | `2` | Number of contracts requested. |
| `order_type` | `limit` | Market or limit order. |
| `limit_price` | `0.60` | Maximum price per contract for a limit order; `NULL` for a market order. |
| `decision_at` | `2026-11-29 08:04:00 UTC` | When the strategy decided to submit. |
| `client_order_id` | `client-example-1` | Unique client-generated identifier created before submission. |
| `broker_order_id` | `paper-order-example-1` | Broker order identifier if known; this example is generated by the paper adapter. |
| `state` | `filled` | Latest normalized state; an uncertain submission is `unknown`. |
| `submitted_at` | `2026-11-29 08:04:01 UTC` | When the submission was attempted, if known. |
| `last_observed_at` | `2026-11-29 08:04:02 UTC` | When its latest state was observed. |
| `created_at` | `2026-11-29 08:04:00 UTC` | When the durable intent was recorded. |
| `updated_at` | `2026-11-29 08:04:02 UTC` | When the current order projection last changed. |

### `order_events`

Append-only observations for an order. An actual order may have multiple rows: intent recorded, submitted, accepted, and filled, for example.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `order-event-1` | Unique event identifier. |
| `order_id` | `order-1` | Order this event belongs to. |
| `event_type` | `filled` | Kind of event observed. |
| `observed_at` | `2026-11-29 08:04:02 UTC` | When the Pi observed and recorded it. |
| `broker_event_at` | `NULL` | Broker-reported event time, when available. |
| `broker_event_id` | `NULL` | Broker event identifier, when available and verified. |
| `payload` | `{ "source": "paper" }` | Sanitized event-specific details; never credentials. |
| `idempotency_key` | `paper-event-example-1` | Key used to avoid recording the same observation twice. |

### `fills`

One row per known execution. An order can fill in several pieces, so it can have multiple fill rows.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `fill-1` | Internal fill identifier. |
| `order_id` | `order-1` | Order that was executed. |
| `broker_account_id` | `account-paper` | Account where the fill occurred. |
| `broker_fill_id` | `paper-fill-example-1` | Broker execution ID if available; here it is a generated paper ID. |
| `quantity` | `2` | Contracts filled in this execution. |
| `price` | `0.58` | Execution price per contract. |
| `fee` | `0.02` | Total fee attributed to this execution. |
| `broker_executed_at` | `2026-11-29 08:04:02 UTC` | Execution time reported by the broker or paper adapter. |
| `observed_at` | `2026-11-29 08:04:02 UTC` | When the Pi recorded the execution. |

The read-only Webull probe returned aggregate filled quantity and price for an event order, but did not establish a usable U.S. endpoint for individual execution IDs. The live fill ledger therefore needs further verification; do not infer individual fills from the aggregate.

### `positions`

The latest reconciled holdings for an account, contract, and outcome. These are account totals, including external activity, rather than an automatic claim that every contract belongs to the current strategy.

| Column | Example | Purpose |
| --- | --- | --- |
| `broker_account_id` | `account-paper` | Account holding the position; part of the composite key. |
| `contract_id` | `EXAMPLE-BTC-15M` | Contract held; part of the composite key. |
| `side` | `yes` | Outcome held; part of the composite key. |
| `quantity` | `2` | Current contracts held. |
| `cost_basis` | `1.18` | Total known entry cost in USD, including the example fee; `NULL` if not reliably known. The precise live accounting convention remains to be finalized. |
| `broker_observed_at` | `2026-11-29 08:05:00 UTC` | Time of the broker or paper-adapter observation. |
| `reconciliation_run_id` | `reconcile-2` | Reconciliation that last established this position. |

## Reconciliation and risk

### `reconciliation_runs`

One row per attempt to compare the ledger with the broker or paper adapter. The runner remains paused if required state cannot be established.

| Column | Example | Purpose |
| --- | --- | --- |
| `id` | `reconcile-2` | Unique reconciliation identifier. |
| `runner_id` | `runner-P` | Runner performing the check. |
| `boot_id` | `boot-3` | Process start performing the check. |
| `broker_account_id` | `account-paper` | Account checked. |
| `assignment_generation` | `7` | Assignment being loaded while reconciling. |
| `started_at` | `2026-11-29 08:04:55 UTC` | When reconciliation started. |
| `completed_at` | `2026-11-29 08:05:00 UTC` | When it finished; `NULL` while running. |
| `status` | `complete` | `running`, `complete`, `failed`, or `needs_review`. |
| `discrepancy_summary` | `NULL` | Sanitized description of unresolved differences, if any. |
| `snapshot_metadata` | `{ "source": "paper", "complete": true }` | Non-secret details needed to assess snapshot completeness. |

### `risk_day_state`

One row per account and UTC day. It preserves the baseline and whether the daily-loss limit has latched. Exposure and per-contract order counts also depend on positions and orders; they are not represented solely by this row.

| Column | Example | Purpose |
| --- | --- | --- |
| `broker_account_id` | `account-paper` | Account whose daily risk is tracked; part of the composite key. |
| `utc_date` | `2026-11-29` | UTC day for the baseline and latch; part of the composite key. |
| `starting_marked_equity` | `1000.00` | Equity at the chosen start-of-day baseline. |
| `baseline_at` | `2026-11-29 00:00:00 UTC` | Time represented by the baseline. |
| `baseline_provenance` | `paper_adapter` | Where the baseline came from and how it was established. |
| `daily_loss_latched` | `false` | Whether the configured daily-loss limit has been reached. |
| `latched_at` | `NULL` | Time the limit latched, if it did. |
| `last_marked_equity` | `999.98` | Most recent recorded marked equity; this example includes the entry fee. |
| `updated_at` | `2026-11-29 08:05:00 UTC` | When this risk state was last updated. |

Live equity marks, baseline recovery, and cost accounting still need precise implementation decisions. If the Pi cannot reconstruct the state needed to enforce a configured risk limit, the proposed behavior is to stay paused.

## How the rows fit together

1. The user saves `version-B` under `strategy-A`. Nothing starts trading yet.
2. The user activates it. `assignments` requests generation `7`, and `assignment_events` records the change.
3. The Pi acquires a lease, validates the version, and reconciles. `runner_status` confirms generation `7` only after those checks succeed.
4. The Pi records `order-1`, then the paper adapter fills it. `order_events` records the observations and `fills` records the execution.
5. `positions` reflects the two held contracts; `risk_day_state` retains the day's equity baseline and loss-latch state.
6. After a restart, the Pi begins paused and compares its ledger against the account before it resumes. Existing positions and orders are not cancelled by that process.
