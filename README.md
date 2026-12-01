# Tradematic

Tradematic is a local web workspace for inspecting crypto prediction markets,
authoring strategies, and replaying market data. Its connected Raspberry Pi
recorder captures market data and runs paper or live strategies.

## Run the recorded demo

Install [uv](https://docs.astral.sh/uv/) and run this from the repository root.

```sh
uv run --frozen python frontend/manage.py runserver
```

Open http://127.0.0.1:8000/. With no `DATABASE_URL`, the dashboard opens in
**Recorded Demo** mode. The first launch loads saved strategies and captured
paper history into local SQLite.

- **Dashboard** shows the snapshot timestamp and recorded paper trades.
- **Saved Strategies** lets you open included strategies and save new versions locally.
- **Market Viewer** and **Strategy Lab** use the bundled synthetic market sample
  for November 18, 2026 UTC. Select a 15-minute or hourly market to explore
  price history or replay a prediction strategy.

Set `TRADEMATIC_DEMO_MODE=1` to open the same local demo from a checkout configured
for Neon.

## Guides

- [Frontend setup and workspace modes](frontend/README.md)
- [Writing strategies in Tradescript](frontend/STRATEGY_SCRIPTING.md)
- [Pi recorder and strategy runner](backend/recorder/readme.md)
- [Neon data model and Webull reconciliation](NEON_DATABASE_SPEC.md)
- [Research methods](backend/research/readme.md) and [trading experiments](backend/trading/README.md)
