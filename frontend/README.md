# Tradematic frontend

## Offline grading demo

From a fresh checkout, run this from the repository root and open http://127.0.0.1:8000/.

```sh
uv run --frozen python frontend/manage.py runserver
```

With no `DATABASE_URL`, Django starts the **Recorded Demo**. On the first start it
creates `backend/data/tradematic_demo.sqlite3` and loads the checked-in snapshot
of saved strategy versions and paper history. The Dashboard shows the capture
date. You can save and reopen your own strategy versions on this machine. The
demo uses only local data and starts without cloud or broker credentials.

To try Market Viewer or Strategy Lab replay, select **November 18, 2026 UTC**
and use either the 15-minute or hourly prediction markets. The price sample for
that date is synthetic. The paper history is a separate snapshot from the real
paper worker. Set `TRADEMATIC_DEMO_MODE=1` before starting Django to try the same
offline workspace in a checkout that already has a cloud database configured.

## Connected workspace

Set `DATABASE_URL` and run `uv run --frozen --group recorder python frontend/manage.py runserver`.

For script syntax, supported fields, and examples, see [Writing strategies in Tradescript](STRATEGY_SCRIPTING.md).

On the local Django server, open **Market Viewer** and click **Fetch Kaggle snapshot**. The import uses `KAGGLE_DATASET` and the Kaggle credentials available to the Django process. It downloads the latest published version in the background and prepares it under `backend/data/kaggle_snapshot`. Market Viewer and Strategy Lab can use the snapshot as soon as it reports ready. The first download can be large, and coverage ends with the latest published recording. Existing local captures remain available, and duplicate observations are removed.

Tradescript saves immutable strategy versions to Postgres. Use **Saved
Strategies** to select a version and the Dashboard to switch between paper and
live trading or pause new orders. The Dashboard shows the requested mode and the
Pi's confirmation. [Pi recorder setup](../backend/recorder/readme.md#live-strategy-on-the-pi)

In paper mode, the Dashboard shows available cash, open positions, performance
by strategy version, and paper order history. **Reset paper account** clears the
simulated ledger. In live mode, the Dashboard shows realized P&L before and
after fees, filled contracts, filled contracts awaiting settlement, and working
orders. **Refresh** also requests a Webull refresh through the Pi. The
reconciliation page shows runner status, live strategy orders, and settlement
credits. [Neon database and execution](../NEON_DATABASE_SPEC.md)

Strategy management and runner-status API endpoints accept loopback requests only.

Coin replay uses minute-end Coinbase bid/ask quotes, with a prior-minute momentum or mean-reversion signal, configurable allocation and fees. It exits at the last observed bid across data gaps, which is optimistic. Prediction replay processes recorded Webull and Coinbase updates, infers asks from opposite bids, reserves shared cash for orders, and marks positions to bids before official settlement. Resting orders use a conservative trade-through approximation; actual queue position is unknown. Neither simulation models slippage or all outage effects; results are research estimates, not executable performance.

The Market Viewer import prepares 15-minute and hourly markets together. Older hourly downloads can also be prepared with `PYTHONPATH=. uv run --group recorder python frontend/prepare_hourly.py`. Hourly strikes are evaluated separately and may overlap. Entry conditions can be timed from open or close; simulated orders reach the next book update after the configured latency. Coin stop loss, take profit, and maximum holding time are evaluated on observed minute-end quotes, with optional cooldown after a risk exit.

The development server is intended for local use only; configure a secret key, hosts, authentication, and deployment settings before exposing it.

Multi-asset coin replays split starting equity equally into independent asset sleeves, then combine their equity curves; prediction replays share cash across selected assets. The Sharpe ratio is annualized using √365 and a zero risk-free rate; prediction replay uses daily marked portfolio equity, carrying the last observed mark across gaps. Win rate counts net-positive settled contracts or closed coin positions, excluding open positions.

Prediction fee options are estimates applied to recorded Kalshi quotes: fixed cents per contract, Kalshi general taker fees (0.07 × C × P × (1 − P), with cost plus fee rounded up to a centicent), or Polymarket crypto taker fees (0.05 for the analogous BTC 15-minute up/down category, otherwise 0.01; rounded to five decimal places). These are current schedule assumptions, not historical market-specific fees; Polymarket comparisons do not use Polymarket quotes. See https://kalshi.com/docs/kalshi-fee-schedule.pdf and https://docs.polymarket.com/trading/fees. Spot trading retains its configurable basis-point fee.

Prediction-market strategies from the easy builder and Tradescript use the same tick replay and shared portfolio. The replay reserves cash, marks open positions to recorded bids, models resting orders conservatively with a strict ask trade-through, and supports optional script-defined exposure, daily-loss, and per-contract order limits. Actual queue position, partial fills, and hidden liquidity are not available in the captured data. See [Writing strategies in Tradescript](STRATEGY_SCRIPTING.md) for assumptions and usage.
