# BTC, ETH, and SOL 15-minute trading research

Run from the repository root. The pipeline uses the local exports under
`backend/data`. The trailing primary test and the separate November sample are
evaluated only after choosing the PPO checkpoint.

```sh
RUN=backend/research/artifacts/multi_asset_trading
uv sync --group trading
uv run --group trading python -m backend.trading.data.prepare --output "$RUN/panel.npz"
uv run --group trading python -m backend.trading.train_pricer \
  --panel "$RUN/panel.npz" --output "$RUN/pricer" \
  --mode direct --hidden 24 --epochs 4 --train-minutes 48000 --batch-size 512
uv run --group trading python -m backend.trading.train_rl \
  --panel "$RUN/panel.npz" --pricer "$RUN/pricer/pricer.pt" --output "$RUN/ppo" \
  --updates 32 --rollout 256 --environments 8 --ppo-epochs 3 --validate-every 4 \
  --policy-initialization unconditioned --reward-scale 100
uv run --group trading python -m backend.trading.evaluate \
  --panel "$RUN/panel.npz" --pricer "$RUN/pricer/pricer.pt" \
  --agent "$RUN/ppo/agent.pt" --output "$RUN/test"
uv run --group trading python -m backend.trading.data.prepare \
  --data backend/data/fifteen_minute_holdout_nov09_16 --output "$RUN/november.npz"
uv run --group trading python -m backend.trading.evaluate \
  --panel "$RUN/panel.npz" --pricer "$RUN/pricer/pricer.pt" \
  --agent "$RUN/ppo/agent.pt" --external-panel "$RUN/november.npz" \
  --output "$RUN/november"
uv run --group trading python -m pytest backend/trading/tests
```

The commands reproduce the validation-selected policy. A second run used
`--policy-initialization edge --reward-scale 10 --updates 24 --threads 3`
and wrote to `"$RUN/ppo_edge"`. Its best validation checkpoint lost $204.01.
The selected unconditioned policy held cash on validation and finished
with its starting bankroll.

## Residual pricing experiment

Stage 1 now defaults to a residual around the current Kalshi YES midpoint
in log-odds space. The residual starts at zero. At minutes without a quote,
it uses the basis-adjusted analytical probability as the anchor. The
weighted BCE and Brier objective gives tighter quotes more weight using
the fee plus half the quoted spread. Calibration rescales only the
residual. PPO checkpoints record which pricing mode they use.

```sh
uv run --group trading python -m backend.trading.train_pricer \
  --panel "$RUN/panel.npz" --output "$RUN/residual" \
  --hidden 16 --epochs 4 --train-minutes 32768 --batch-size 512
uv run --group trading python -m backend.trading.audit_pricer \
  --panel "$RUN/panel.npz" --pricer "$RUN/residual/pricer.pt" \
  --reference "$RUN/pricer/pricer.pt" --output "$RUN/residual/test"
uv run --group trading python -m backend.trading.audit_pricer \
  --panel "$RUN/panel.npz" --pricer "$RUN/residual/pricer.pt" \
  --reference "$RUN/pricer/pricer.pt" --external-panel "$RUN/november.npz" \
  --output "$RUN/residual/november"
```

The audit compares Brier loss on identical quoted rows and uses paired
UTC-day bootstrap intervals. The entry diagnostic freezes a separate
90th-percentile quoted net edge for each model and asset on validation,
selects a side at the decision minute, and prices one contract at the next
ask if the bar supports a fill. It subtracts the opening fee and settles
using the official result. The `asset_decile_audit.csv` diagnostic includes
all signals above their asset cutoff. The `fee_audit.csv` report also
requires positive predicted edge after the fee. These one-contract results
measure signal quality and allow repeated entries on a contract. Both
audit periods were examined in the original experiment.

## Data and model

Coinbase `dt` identifies the start of a one-minute candle. Its OHLCV becomes
available at `dt + 60s`. Kalshi `end_ts` identifies the end of a quote candle.
The loader verifies that it agrees with the market opening time and
`elapsed_minute`. It excludes close-time and post-expiry quotes. This export
has YES bids and asks and complement-derived NO asks. The loader also
derives NO bids using `1 - yes_ask`. Missing quotes remain missing for
execution. The primary export typically has its first quote at elapsed
minute 1, making minute 2 the earliest possible fill with a one-minute delay.

Each episode uses complete, synchronized contract triples. Official
Kalshi results are the settlement labels. The preparation audit counts
disagreements with the CSV's reported expiration value and strike. The
pricing features use Coinbase's completed OHLCV, the current contract target,
a trailing opening basis estimate, and a final-minute averaging variance
proxy. The source exports provide the CF benchmark settlement result and
reported expiration value, with no second-by-second CF index samples.

The shared temporal encoder processes 32 observed minutes per asset and
mixes the asset embeddings with attention. Stage 1 fits several independent
members using BCE plus Brier loss and calibrates their mean by asset and
minutes remaining. Member probability dispersion estimates epistemic
uncertainty. Stage 2 fine-tunes the first member with clipped PPO and an
auxiliary pricing loss. The remaining members supply the ensemble
reference. The optional edge initialization starts with smaller buy sizes
and tilts the action logits using quoted edges after fees. The sizing policy
uses a pricing transform fitted on training data. The evaluation audits that
transform and a later recalibration of the updated price head.

The timeline uses the first 55% for fitting, 10% for pricer checkpoint
selection, 5% for calibration, 5% for out-of-sample pricer validation and
PPO checkpoint selection, and 25% for the primary test. Each boundary has a
purge wide enough for the feature and model lookbacks. Training episodes are
96 consecutive windows by default. The evaluation carries wealth across
all observed windows and reports the size of any gaps.

## Execution and evaluation

Orders are sized using information available at the decision minute. They
cross the next same-contract quote, with size capped by the corresponding
bar's volume participation, cash, and per-asset, directional, and gross
risk budgets. Interim equity marks held contracts at their latest same-contract
bid less the hypothetical exit fee. A missing next quote cancels the unfilled
order. An optional
`--synthetic-spread` applies to rows with a last trade and positive volume
and without an observed quote. Fees are charged in exact integer accounting
units at two cents per contract per execution and zero at settlement.
Positions settle together at expiry and the replay credits the payout then.
The exports lack broker cash-posting timestamps and displayed depth, so
the replay estimates execution from minute quotes and trade volume.

The default trading session is 08:00–18:00 Eastern on weekdays, with
`--session continuous` available for a 24/7 Kalshi replay. Individual
historic Webull instrument availability is absent from the input exports.
[Webull trading hours and orders](https://developer.webull.com/apis/docs/trade-api/event-contract/)
[Webull fees](https://www.webull.com/help/faq/11174-Event-Contract-Fees)
[Kalshi 15-minute contract terms](https://assets.kalshi.com/contract_terms/CRYPTO15M.pdf)

The analytical baseline uses Black–Scholes on rolling spot volatility and
requires its edge over midpoint to exceed the spread plus the fee. The
neural baseline uses the Stage 1 probabilities and applies a sizing haircut
to simultaneous entries in the same direction. Both use fractional Kelly
targets and hold filled positions to expiry.

`performance.csv` reports net PnL, risk, and win rates. Settlement
breakeven is weighted by the quantity bought at each entry price plus fees.
An early exit is a win when its realized PnL after both fees is positive.
`breakdowns.csv` attributes FIFO lots by asset, time remaining at fill,
entry price, and asset-specific training volatility terciles.
`execution.csv` gives order sizes and the share of contracts closed early
or held to expiry. Daily Sharpe and Sortino use UTC calendar-day returns.
`calibration.csv` includes both available predictions and a matched subset
with observed quotes. The reliability plot uses the matched subset. Parquet
ledgers include forecast, fill, realized PnL, and intraday equity records.

## Paired tick latency replay

```sh
CAPTURE=backend/data/pi_kaggle_refresh_20261119
uv run --group trading --group recorder python -m backend.trading.tick_replay \
  --capture "$CAPTURE" --metadata "$CAPTURE/parquet_hourly" \
  --quotes "$CAPTURE/parquet_shock" \
  --coinbase-bars "$CAPTURE/parquet_own_asset/coinbase_bars.parquet" \
  --pricer "$RUN/residual/pricer.pt" \
  --cutoffs "$RUN/residual/fee_diagnostics/validation_cutoffs.csv" \
  --output "$RUN/residual/tick_latency"
```

The replay constructs the model's minute features from previously closed
Coinbase trade bars, Webull quotes and trade prints received before each
minute boundary, and strikes whose market metadata has arrived. It keeps
the BTC model, validation cutoff, side and minute boundary fixed. Each
scenario buys one contract from the recorded source-time ask at arrival,
subject to a two-second quote age limit and displayed depth of at least one
contract. Each filled order pays 2¢ and holds to official settlement.
Missing and stale books stay in the signal denominator. The common-fill
columns compare the same fills across every latency. Recorded source-time
quotes are a proxy for executable availability.

## High-frequency training pilot

```sh
uv run --group trading --group recorder python -m backend.trading.train_tick_pricer \
  --laptop backend/data/recorder/parquet \
  --test-metadata "$CAPTURE/parquet_hourly" --test-quotes "$CAPTURE/parquet_shock" \
  --output "$RUN/tick_training_pilot"
```

This BTC-only pilot fits a regularized logistic residual around the current
midpoint. The minute-context comparison uses spot moneyness as of the last
completed minute and time remaining. The tick model adds the live spot move,
250 ms, one-second and five-second returns, the return since the Webull book
was received, and displayed depth imbalance. Both models see the same
250 ms decision grid and give each settlement outcome equal total training
weight. The laptop provides chronological training and validation windows.
The later Pi capture supplies the test. Trading uses the cutoff frozen on
laptop validation, one attempt per contract, and a 2¢ fee on fills held to
settlement. The pilot writes coefficients, pricing scores and order ledgers.

## Passive round trips and the 4¢ hurdle

```sh
CAPTURE=backend/data/pi_kaggle_refresh_20261119
uv run --group trading --group recorder python -m backend.trading.passive_pair_replay \
  --laptop backend/data/recorder/parquet \
  --pi-metadata "$CAPTURE/parquet_hourly" --pi-quotes "$CAPTURE/parquet_shock" \
  --pi-raw "$CAPTURE" --output "$RUN/passive_pair_replay"
```

The replay posts one buy at the displayed bid, then posts a sell-to-close
after the entry is known. Selling at a given bid has the same payoff
economics as buying the opposite side at its complement. The experiment
tests 5¢ and 8¢ gross exit targets, the cheaper and dearer sides, and
decisions two, five, and ten minutes after opening. The first order has
two minutes to fill. Positions still open at expiry use official settlement.

An order can execute against a marketable one-contract book at its simulated
100 ms arrival. After arrival, a fill requires a strict trade-through by
the correct taker side with at least one contract. The whole printed
second must fall within the order's lifetime. Both paths price executions
at the submitted limit. The replay includes both leg fees and charges
a single fee on positions held to settlement. The laptop selects the
configuration with the highest net P&L per attempt. The Pi replay keeps
that configuration fixed. The full grid and per-order ledger are also
saved for sensitivity analysis.
