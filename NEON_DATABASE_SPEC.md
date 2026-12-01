# Tradematic Neon database and execution

The connected frontend and Pi use the same Neon Postgres database for strategy
versions, assignment and status, and the paper and live ledgers. The recorded
demo uses a separate local SQLite database, seeded with saved strategy versions
and paper history. [Frontend setup](frontend/README.md)

## Data model

| Table | Purpose |
| --- | --- |
| `tradematic_strategies` | Saved strategy names and owners |
| `tradematic_strategy_versions` | Immutable numbered versions with compiled artifacts and hashes |
| `tradematic_assignment` | Single requested version, generation, enabled flag, and paper or live mode |
| `tradematic_runner_status` | Paper runner acknowledgement, loaded version, and last successful poll |
| `tradematic_paper_account` | Simulated cash, orders and positions, and ledger revision |
| `tradematic_paper_events` | Timestamped simulated order and settlement events |
| `tradematic_broker_observations` | Webull refresh requests, timestamps, account snapshots, and per-section read status |
| `tradematic_live_runner` | Webull account binding, worker lease, runner status, and UTC-day risk state |
| `tradematic_live_orders` | Strategy order intents by client order ID, broker status and cumulative fills, official results, and broker charges |
| `tradematic_live_settlements` | Account cash settlement credits by Webull activity ID |

[Model definitions](frontend/models.py) · [Migrations](frontend/migrations/) ·
[Example rows](NEON_TABLE_MOCKUP.md)

## Assignment and paper ledger

Saving creates a version. Activating a version or changing the mode updates the
assignment generation. The Pi validates the named version and reports its
loaded state separately. The default assignment poll interval is 900 seconds.
Worker writes are checked against the active generation.

The paper worker applies simulated orders, fills, and official settlements.
The Dashboard reports realized P&L after simulated fees, cumulative fills, and
filled contracts awaiting settlement. **Reset paper account** clears the paper
ledger and events and increments the ledger revision so a worker reloads the
reset state on its next write.

## Implemented live runner

The Dashboard's **Live trading** switch changes the requested mode for the
selected strategy. The Pi uses a 45-second database lease to coordinate live
execution. Before serving new orders, the worker reads Webull balances,
positions, and open orders and reconciles outstanding strategy intents using
their exact client IDs. An unresolved intent is checked against Webull under
its original ID. The intent transaction checks the lease and assignment
generation again immediately before the broker submission path. Feed health,
fresh signals, and broker reconciliation govern whether new orders can proceed.
[Pi setup and restart commands](backend/recorder/readme.md#live-strategy-on-the-pi)

Market buys use Webull's best-available-price mode with fill-or-kill. Limit buys
use GTC with broker-managed expiry. For new orders, the live worker checks
buying power, exposure, outstanding orders, and the script's per-contract order
cap. The reservation adds ten cents per contract to the limit price or the
maximum market-order contract price. Live daily loss uses Webull net liquidation
when available and buying power plus position market value otherwise. The UTC-day
loss latch is stored in Neon and survives a same-day restart.

## Webull reconciliation

The Dashboard's **Refresh** in live mode and the reconciliation page's
**Refresh Webull** request a read-only refresh through the Pi. The reconciliation
page shows runner status, recent live strategy orders with cumulative fills and
official results, and account settlement credits.

The Dashboard computes realized strategy P&L from each settled fill's official
gross payout minus its entry cost. After-fees P&L uses the settled fills'
recorded Webull commission and fees when all those charges are available.
Account settlement credits are Webull cash entries and can also include manual
trades. A losing strategy fill settles with a zero gross payout.
