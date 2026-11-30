# Selective 15-minute direction research

The pipeline predicts whether each asset's final 15-minute close exceeds its
anchor open. Its objective is **accuracy among triggered windows**, subject to
at least 25% window coverage. This is symmetric green/red directional accuracy,
not the positive-class precision metric from a classification report. BTC, ETH,
and SOL have separate models and coverage constraints; a window means an
**asset/candle pair**, not a portfolio trade across all three assets.

## Run

From the `tradematic` checkout root:

```sh
uv sync --python 3.11
uv run python -m pytest -q
uv run ruff check backend/research
uv run python -m backend.research.run \
  --coverage-buffer 0.03 \
  --invalid-rows quarantine \
  --output backend/research/artifacts/experiment_001
```

The buffer is an optional, predeclared reserve: this command tunes for at least
28% coverage and still judges test eligibility at 25%. Omit it to optimize at
exactly the 25% validation floor. It cannot guarantee future coverage. No
threshold is refitted to test scores or labels. A frozen policy below 25% on a
test fold is explicitly **ineligible**. Increasing the buffer after seeing test
results would require a fresh, untouched test period.

On this Mac, LightGBM needs the existing OpenMP runtime in `/opt/anaconda3/lib`:

```sh
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib uv run python -m pytest -q
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib uv run python -m backend.research.run \
  --coverage-buffer 0.03 --invalid-rows quarantine \
  --output backend/research/artifacts/experiment_001
```

That environment setting only applies to the command. For another machine,
follow the [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).
No system package install is performed by this project. If a sandbox cannot
access the default uv cache, use `uv --cache-dir /private/tmp/tradematic-uv-cache`
in place of `uv` after syncing the environment.

Defaults: three expanding walk-forward folds, 28 test days each, 14 calibration
days, 14 threshold-tuning days, and a 120-minute gap between partitions. Each
fold fits 30 LightGBM classifiers (one per asset and horizon), with 160 trees,
15 leaves, minimum 80 observations per leaf, and L2 regularization. Hyperparameters
are fixed in advance. `--calibration isotonic` selects isotonic instead of Platt
calibration; this is an experiment choice, not an automatically selected test winner.
`--features-only` saves the audited data and snapshots without fitting.

## Observation contract and target

Input rows must be **start-stamped** minute bars. `dt` is parsed as UTC; naive
timestamps are assumed UTC. `dt` is authoritative, and `minute` must agree. The
provided `hour` can be a timestamp and is not assumed to be an integer. Invalid
OHLCV and missing symbols fail loudly by default. `--invalid-rows quarantine`
turns those whole bars into missing minutes, with counts and timestamps in the
audit. It does not repair their prices. Wrong nonempty symbols, off-grid times,
and duplicate timestamps always fail. The provided files contain one truncated
BTC OHLCV row and one SOL row with a missing symbol, so the example command
enables quarantine explicitly.

For a window starting at \(t_0\), row offset \(j=0,\ldots,14\) covers
\([t_0+j,t_0+j+1)\). That row's OHLCV becomes available at \(t_0+j+1\).
The loader exposes both `elapsed=j` and **`k=j+1` completed minutes**. Thus:

| Decision | Last observable row | Remaining minutes |
| --- | --- | --- |
| k=0 | Anchor open only; no minute OHLCV | 15 |
| k=1 | Offset 0, the first minute | 14 |
| k=10 | Offset 9, the tenth minute | 5 |
| Label | Offset 14 final close | 0 |

Using offset 10's close for a decision at k=10 would leak one minute. The final
label is \(Y=\mathbf1[C_{14}>O_0]\), available at \(t_0+15\).
Exact dojis are excluded explicitly; missing target minutes exclude the candle
from the evaluable universe. Counts are preserved in `data_audit.json` and
`window_audit.parquet`. Every remaining test candle counts in coverage, including
candles without ready features. Missing minutes are reindexed as NaN, never
filled with future or previous prices. The universe uses the common date span
of all three assets; BTC's extra tail outside ETH/SOL history is not evaluated.

Features receive bars only, never final closes, labels, or future completeness
flags. The separate label join happens in training. A streaming consumer can
call `build_features` on a prefix ending inside the current window; it does not
need that window's eventual label. At k=0, this implementation abstains and
reports zero actions; no fictitious anchor-only Brownian probability is trained.

## Mathematical blueprint

Write \(d_k=C_{k-1}/O_0-1\), \(r_t=\log(C_t/C_{t-1})\), and
\(\hat\sigma_0=\operatorname{sd}(r_{t_0-60:t_0-1})\), using at least 40
observations. This volatility is calculated from **pre-window data** and frozen
at the anchor. It is an online causal statistic, not a scaler fit over the
full dataset. A floor of \(10^{-7}\) avoids division by zero. No global imputation,
standardization, or volatility fitting uses validation or test rows.

| Family | Implemented statistic | Continuation / fade interpretation to test |
| --- | --- | --- |
| Anchor distances | \(z_k=d_k/(\hat\sigma_0\sqrt{k})\), \(b_k=d_k/(\hat\sigma_0\sqrt{15-k})\) | Large \(\lvert b_k\rvert\) means a reversal must cover more historical volatility units; the essential baseline edge. |
| Excursions | \(u_k=\max_{j<k}H_j/O_0-1\), \(a_k=1-\min_{j<k}L_j/O_0\); log ratio \(\log[(u_k+\epsilon)/(a_k+\epsilon)]\), balance \((u_k-a_k)/(u_k+a_k+\epsilon)\) | One-sided excursion plus price near its extreme supports continuation; a large excursion followed by retracement suggests fading. |
| Occupancy / chop | \(k^{-1}\sum_{j<k}\mathbf1[C_j>O_0]\), midpoint occupancy, nonzero sign transitions | Persistent occupancy and few crossings indicate a clean drive; repeated crossings indicate open-pinned chop. Zero closes carry the last nonzero sign for crossing counts. |
| Weighted geometry | Fit \(d_j=\alpha j+\beta j^2\), through \(d_0=0\), weighted by bar volume; velocity \(\alpha\), curvature \(2\beta\), endpoint velocity \(\alpha+2k\beta\), divided by \(\hat\sigma_0\) | Acceleration in the displacement direction supports continuation; deceleration/opposite curvature suggests exhaustion. k=1 uses linear displacement and zero curvature. |
| Path efficiency | Signed \(\log(C_t/C_{t-L})/\sum_{i=t-L+1}^{t}|r_i|\), L=5,10,15,30; analogous anchor-window statistic | High signed efficiency identifies directed paths; low absolute efficiency identifies two-way churn. |
| Variance ratio | \(\operatorname{Var}_{60}(\log(C_t/C_{t-5}))/(5\operatorname{Var}_{60}(r_t))\) | Values above/below one proxy persistence/reversion. Overlapping returns and a short sample mean this is not an inferential Lo–MacKinlay test. |
| Tail / wick signature | Trailing 15-return skewness and excess kurtosis; \(\log[\sum V(H-\max(O,C))/O\,/\,\sum V(\min(O,C)-L)/O]\) | Heavy upper wicks during a positive drive suggest rejected highs; lower wicks during a negative drive suggest rejection of lows. High kurtosis alone has no direction. |
| Previous extremum timing | Earliest high/low minute in the **previous complete** 15m candle | Late extremes may continue or exhaust; let training interactions with present displacement distinguish them. Incomplete previous candles yield NaN. |
| Cross-asset alignment | Same-side flag; sum/dispersion of \(b_k\); each peer's \(b_k\); peer mean minus own \(b_k\) | Synchronized moves can reinforce continuation. A lagging asset may catch up, or reflect asset-specific weakness; alignment alone does not establish causality. |
| Beta residuals | \(\beta_{ab,t}=\operatorname{Cov}_{120}(r_a,r_b)/\operatorname{Var}_{120}(r_b)\), shifted one bar; \((R_{a,L}-\beta R_{b,L})/(\hat\sigma_a\sqrt L)\), L=1,3,5; lagged peer returns | A negative residual with positive peer displacement is a candidate catch-up signal; persistent negative residuals may indicate genuine divergence. Betas require at least 60 prior pairs and are clipped to ±5. |
| Volume synchrony | Trailing prior-60 log-dollar-volume z-score; count above 2; entropy of cross-sectional positive-z shares | Common volume ignition can confirm a market-wide drive; concentrated ignition may identify a leader or an idiosyncratic shock. |
| Flow / pressure | \(\delta_j=V_j(2C_j-H_j-L_j)/(H_j-L_j+\epsilon)\); cumulative delta, delta/volume, trailing-15 delta and difference from pre-window delta fraction | Flow aligned with displacement supports continuation; price/flow disagreement suggests fading or absorption. Flat bars contribute zero signed flow. |
| Impact | Mean \(\lvert r\rvert/(VC)\) over ten bars; \((I_+-I_-)/(I_++I_-+\epsilon)\) | Direction-dependent thinness can amplify a move or reveal fragile price impact. Dollar volume makes the three asset scales more comparable. Zero-volume impacts remain missing. |
| Clock structure | UTC day/week sine/cosine; quarter-hour position; top-of-hour flag; DST-aware US-open clock; historical CME-close clock; 00/08/16 UTC funding-clock distance | Liquidity regime interactions, without claiming that a time flag causes continuation or fading. |

Rolling efficiency, variance ratio, skewness, and wick pressure are also frozen
from just before the window as separate pre-window signatures. Other rolling
statistics update using only information available at the decision time.

The signed-volume feature is a **CLV pressure proxy**, not measured aggressive
order flow or genuine VPIN. Amihud and impact asymmetry are OHLCV proxies, not
estimated structural Kyle lambda. Minute OHLCV cannot reveal event order,
spread, queue depth, aggressor identity, or within-minute crossings.

Time flags are deliberately clock proxies rather than full exchange calendars.
US-open flags respect New York DST around 09:30 weekdays, but not holidays or
special sessions ([NYSE hours](https://www.nyse.com/trade/hours-calendars)).
The historical CME 16:00 Chicago close flag is disabled after the
[May 29, 2026 transition to 24/7 crypto trading](https://www.cmegroup.com/media-room/press-releases/2026/6/01/cme_group_announceslaunchof247cryptocurrencyfuturesandoptionstra.html).
Funding flags describe conventional eight-hour boundaries, not actual Coinbase
spot funding events or a venue-specific perpetual schedule.

## Baseline, training, and stopping

Under zero-drift Gaussian independent future increments,
\[
P(Y=1\mid\mathcal F_{t_0+k})\approx\Phi(b_k).
\]
This is a remaining-increment Gaussian/barrier-distance proxy, often informally
called a Brownian-bridge baseline. A literal bridge conditions on a known
endpoint, which is not available here. The probability of **ever crossing**
the anchor before expiry is also different from the terminal-color probability.
The baseline always follows current displacement and ranks \(\lvert b_k\rvert\).
Native distances are retained for exact ranking to avoid Gaussian CDF saturation.

Each fold has four ordered partitions:

1. **Train:** fit asset/horizon-specific LightGBM models on ready snapshots.
2. **Calibration:** fit Platt logistic regression on raw model log odds, or
   isotonic regression on raw probabilities. Models are not retrained on this
   partition. This separation follows the
   [scikit-learn calibration guidance](https://scikit-learn.org/stable/modules/calibration).
3. **Policy tuning:** learn confidence cutoffs and choose the fixed horizon.
4. **Test:** replay the frozen models, calibrators, horizon, and thresholds once.

Each partition retains only windows whose labels finish before its end; windows
crossing boundaries are purged. A 120-minute gap exceeds the 15-minute target
horizon. Past prices from embargo periods can be used for causal test features;
their labels are never used to fit the preceding partition. Later folds may
train on earlier test outcomes after those labels become historical. All three
assets share time boundaries, preventing the same timestamp's labels entering
training for another asset while it is tested.

For calibrated probability \(p_k\), confidence is \(q_k=\max(p_k,1-p_k)\).
At fixed k, enumerate every distinct tuning confidence cutoff, admitting all
ties, and maximize \(\sum\mathbf1[\hat Y=Y,A]/\sum\mathbf1[A]\) subject to
\(\sum\mathbf1[A]\ge\lceil cN\rceil\). Evaluate each k=1..10 independently.
Choose \(k^*\) on tuning precision, breaking ties toward earlier k. The test
frontier is descriptive; its winner is not retroactively selected as \(k^*\).

The dynamic policy uses
\[
T=\inf\{k\in\{1,\ldots,10\}:q_k\ge\tau_k\},
\quad A=\mathbf1[T\le10].
\]
If the set is empty, abstain. A window locks at its first passage. An unused
minute has threshold infinity (serialized as JSON `null`). The threshold vector
is optimized on **window** outcomes and first-passage coverage, using a bounded
25-quantile grid, three initializations, and up to three coordinate passes.
This is a local search, not a proof of globally optimal stopping. A dynamic
policy may correctly degenerate to a single fixed horizon if earlier action
does not improve its objective. The distance baseline receives the same fixed
and dynamic policy search, so dynamic gains are not credited merely for having
more chances to cross a threshold.

Thresholds learned from a finite historical distribution cannot guarantee 25%
coverage under an arbitrary future distribution. A requirement to guarantee it
would need an explicit online quota/fallback policy that changes the requested
abstention rule, or retrospective test-distribution cutoffs. Neither is silently
added. The code reports failures rather than calling them valid results.

## Outputs and interpretation

All generated outputs are ignored by git; the source and uv lockfile are portable.
Existing experiment directories are never overwritten.

| Output | Meaning |
| --- | --- |
| `report.md` | Frozen-policy results, retrospective identical-25% frontier, limitations |
| `policy_metrics.csv` | All fixed k, validation-selected k*, dynamic, baseline; pooled and per-fold coverage eligibility |
| `matched_25_frontier.csv` | Same ceil(25% × windows) count for ML and distance at every fixed k |
| `precision_differences.csv` | ML-minus-distance precision and seven-day block-bootstrap descriptive 95% interval |
| `trigger_minute_metrics.csv` | Actual triggered-window accuracy and frequency at k=0..10; zero at k=0 |
| `calibration_metrics.csv` | Test Brier score, log loss, all-ready directional accuracy by asset/fold/k |
| `shap_triggered.csv` | TreeSHAP summaries from up to 1,000 triggered windows per selected policy/asset/fold |
| `decisions.parquet`, `oos_probabilities.parquet` | Replayable per-window actions and per-minute test scores |
| `matched_25_decisions.parquet` | Retrospective ranked diagnostic selections, explicitly separate from actions |
| `features.parquet`, `window_audit.parquet` | Causal snapshots and separate target/data-quality universe |
| `models/`, `policies.json` | Fold-specific estimators, calibrators, fixed selections, and learned stopping thresholds |
| `manifest.json`, `folds.json`, `data_audit.json` | Parameters, versions, input/source SHA-256s, split bounds, missing/doji counts |

Exact test top-25% ranking is useful for measuring discrimination at identical
coverage, but its cutoff knows the test score distribution. It is **not a
deployable policy**. It uses no test outcomes for ranking and is never used to
repair frozen coverage. Bootstrap comparisons of frozen policies may have
different coverage; consult the exact-25% rows for count-matched comparisons.
Confidence ties in diagnostic rankings use chronological order, whereas causal
thresholds admit all equal-confidence windows.

The seven-day circular moving-block bootstrap resamples the same calendar-day
blocks for both policies, carrying daily hits and trigger counts. It respects
short-term serial dependence better than treating 1m snapshots or the three
assets as independent trials. Intervals remain descriptive, unadjusted for
multiple horizons/assets, and sensitive to block length. Positive absolute
precision, or a favorable unadjusted interval at one cherry-picked k, does not
establish alpha. Require valid coverage, improvement over distance at matched
coverage, fold stability, and new untouched replication.

Native [LightGBM TreeSHAP](https://lightgbm.readthedocs.io/en/stable/Python-API.html)
explains the underlying model's raw log odds. A separate Platt/isotonic mapping
does not preserve that additive interpretation on calibrated probability.
Samples are drawn without reference to correctness and include winners and
losers. No feature-importance ranking establishes economic causation.

The tests perturb every future OHLCV value across all assets and compare every
available feature; they also replay truncated prefixes, remove minutes, inject
dojis/duplicates, test threshold ties and first-passage locking, and check purge
and embargo boundaries. They do not validate live bar arrival latency. Labels
describe candle color relative to the old anchor; a correct late prediction
does not imply a profitable trade from the current price.

## SOL signals over Kalshi quotes

Replay the existing frozen out-of-sample SOL actions without retraining:

```sh
uv run python -m backend.research.kalshi_overlay \
  --research backend/research/artifacts/walk_forward_v1_audited \
  --candles backend/data/kalshi/candles_SOLUSD.csv \
  --markets backend/data/kalshi/markets_SOLUSD.csv \
  --fee-mode flat --flat-fee-per-contract 0.02 \
  --output backend/research/artifacts/kalshi_sol_overlay_flat_2c
```

`markets_SOLUSD.csv` supplies actual settlement outcomes and UTC market opens;
Coinbase candle labels are not substituted for Kalshi results. Green signals
buy YES at `yes_ask`; red signals buy NO at `no_ask`. Positions are held to
settlement. Per the user's assumption, the default is one contract with a
**flat $0.02 purchase fee per contract and no resolution fee**. Fees apply once
to each assumed purchase, whether the contract eventually wins or loses, and
also apply when evaluating the positive-proxy-EV entry filter. `--quantity`
scales both contracts and purchase fees. This supersedes earlier fee scenarios.

For reproducibility of those earlier scenarios, `--fee-mode probability`
enables the old `--fee-rate` and `--fee-rounding` parameters. They are inactive
in flat-fee mode. Use a new output directory for every run.

Kalshi's 15-minute settlement compares the CF Benchmarks average in the minute
before close with the average in the minute before open. Our Coinbase label
compares the first minute's opening trade with the final minute's closing
trade. Both the averaging method and the underlying price feed differ. The
minute OHLCV files cannot isolate how much each causes an observed disagreement.

The overlay compares ML and distance fixed-selected/dynamic policies. It
reports all signals and a separately labeled positive-proxy-EV filter, with
0/1-minute execution-delay and 0/1/2-cent adverse-price sensitivities. The EV
filter compares the existing Coinbase probability to the Kalshi ask plus fees;
it is not a probability calibrated for Kalshi, and it can reduce coverage below
25%. Rejected signals never trigger a second time. Retrospective top-25%
rankings are excluded from the trading overlay.

Exact timestamp joins never fill missing quotes or use a later quote at the
original signal time. Results are hypothetical quote-level settlement
markouts: these files lack resting sizes, queue history, bar publication
latency, and confirmed fills. Reports preserve gross/net P&L, fee assumptions,
settlement-label differences, execution coverage, missing quotes, and skip
reasons. `summary.csv` includes per-fold results and seven-day bootstrap
intervals; `aligned_decisions.parquet` is the full audit trail.

## SOL specialists for uncertain Kalshi markets

```sh
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib uv run python -m backend.research.run_uncertainty \
  --output backend/research/artifacts/uncertainty_sol_v2
```

This experiment predicts **actual Kalshi YES/NO settlement** on listed SOL
contracts. It uses no authenticated benchmark data. The current contract's
known `floor_strike` is a feature; `expiration_value` and `result` never enter
feature construction. Valid Kalshi targets remain in the universe even when
the corresponding Coinbase candle is a doji or has later missing prices.

The primary uncertain-state definition is a YES bid/ask midpoint between
20 and 80 cents and a spread no wider than 10 cents. Secondary 30–70 and
40–60 bands are reported without selecting a winner from their test results.
All decisions use completed-minute k=1..10. Models pool the ten horizons with
k and remaining time as features. Inverse within-window weights give each
training/calibration window equal total weight despite differing counts of
observable uncertain states.

The predeclared comparisons are:

| Candidate | Information / architecture |
| --- | --- |
| `market_raw` | Current quote midpoint, no fitting |
| `market_platt` | Regularized logistic model of market log odds, spread, k, and log-odds × k |
| `market_tree` | Small LightGBM model of Kalshi quote history, spread, volume, and k |
| `path_tree` | Market information plus original causal path/cross-asset features and actual-strike distances |
| `classic_tree` | Adds volatility-normalized SMA/EMA gaps and slopes, MACD/signal/histogram, and Bollinger position/width |
| `technical_tree` | Adds the forward-only Kalman local-linear filter to the same feature set |
| `technical_linear` | Regularized logistic regression with the complete feature set |
| `technical_extra_trees` | Shallow randomized-tree forest with the complete feature set |
| `technical_residual` | LightGBM correction to market log odds, explicitly restoring the market offset at inference |
| `technical_all_states` | Same features/LightGBM as `technical_tree`, trained across all market probabilities with the same spread cap |

Specialists train only on uncertain states. The all-state control is calibrated
on the same uncertain-state calibration partition as the specialists. All
calibrators are Platt mappings fit after the classifier, on a disjoint time
period. Linear-model imputation and scaling fit training rows only. Parameters
and indicator spans are fixed before scoring; no indicator or architecture is
tuned on test outcomes. SMA/EMA spans are 5/15/30/60 minutes; MACD uses 12/26/9;
Bollinger geometry uses 20 minutes. The Kalman filter uses a two-state level
and velocity model, lagged 60-minute return variance as observation variance,
and fixed process-noise ratios of 0.01 for level and 0.001 for velocity. It
resets at gaps and never smooths backward from future observations.

Three purged expanding folds retain the original 28-day test lengths, separate
14-day calibration and tuning periods, and 120-minute embargoes. The best
market-only baseline, augmented model, and overall champion are selected on
**tuning Brier score** for each fold before test replay. An augmented model is
allowed to lose to the baseline. The model comparison uses window-weighted
Brier/log loss, calibration diagnostics, and paired seven-day block-bootstrap
differences. Forecast accuracy alone is not the selection objective.

Execution uses the existing flat **two-cent purchase fee**, no resolution fee,
and one contract held to actual settlement. For probability p, YES value is
`p - yes_ask - 0.02`; NO value is `1 - p - no_ask - 0.02`. Either side can be
chosen, including a side with less than 50% model probability if its price is
low enough. A fixed small margin grid is tuned using realized net P&L per
listed validation window. Dynamic policies lock at first passage; fixed
policies choose k and margin on tuning only. Policies may abstain entirely.
If a winning cutoff has no validation trades, it becomes explicit abstention
rather than an unsupported finite threshold that could start trading later.

The original **25% coverage constraint uses all listed test contracts**, not
only uncertain snapshots or executed trades. Both selective-profit policies
and coverage-constrained policies are reported. If no positive-value cutoff
reaches 25% validation coverage, the constrained result is explicitly marked
infeasible and shows the maximum available coverage. Test eligibility must
also be checked separately in each fold. No adverse-value actions are forced
to manufacture coverage. Execution stress charges one/two extra cents to the
same frozen actions without selecting a different set of trades.

The run saves `report.md`, `forecast_metrics.csv`, `reliability.csv`,
`brier_differences.csv`, `policy_metrics.csv`, `fixed_frontier.csv`, and
`execution_stress.csv`, plus models, raw predictions/actions, feature groups,
input/source hashes, and the selection record. These artifacts are ignored by
git. The tests include future-data perturbation, exclusion of settlement
columns, missing quote clocks, forward-filter prefix replay, restoration of
the market residual offset, fee accounting, and coverage infeasibility.

This follow-up reuses calendar periods already examined in the earlier
research. Its fold computations remain chronological, but its findings are
**exploratory**, with unadjusted multiple-comparison intervals. A new untouched
period is required for confirmation. The minute files do not prove fills,
quote publication latency, resting depth, or original unrevised benchmark
values. Extra indicators transform existing observations; their usefulness
must be established by the controlled comparisons above.

## Frozen-model calibration experiment and new test data

```sh
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib uv run python -m backend.research.calibration_study
uv run python -m backend.research.public_data backfill
DYLD_FALLBACK_LIBRARY_PATH=/opt/anaconda3/lib uv run python -m backend.research.calibration_study \
  --fresh-dir backend/data/fresh_20260815_20260912
uv run python -m backend.research.public_data record --seconds 60
```

The first command **freezes** the original chosen classifiers, feature sets,
imputers, scalers and architecture choices from `uncertainty_sol_v2`. It fits
only new post-hoc calibrators on each original calibration partition and tunes
the unchanged stopping policies on the separate original tuning partition.
The original model files are hash-checked and never overwritten or refitted.

| Calibration arm | Controlled change |
| --- | --- |
| `legacy_weighted` | Original saved pooled Platt mapping |
| `pooled_unweighted` | Same Platt family, one unit of calibration weight per observed state |
| `per_minute` | Separate unweighted Platt mappings at k=1..10; pooled fallback for fewer than 100 samples or a one-class bin |
| `context` | Regularized logistic calibration of existing raw model score, market log odds, time, spread and fixed interactions |

The context arm adds no new price information or technical features. It
conditions the mapping on variables that affect trade selection: current
model/market disagreement, market-price level and trigger time. Every
calibrator is fit before its fold's tuning and test dates. Calibration-arm
selection minimizes **unweighted tuning Brier**, matching the prospective
state sample, rather than choosing the most profitable test result. The
original window-weighted forecast score remains a secondary diagnostic.

The original inverse within-window calibration weights depend on how many
eligible states the completed historical window contained. This changes the
sampling target and can distort prospective probabilities. Unweighted and
per-minute mappings test that concern without changing classifier training.
The source classifiers retain their original training weights, so this
experiment isolates post-hoc probability correction.

`fixed_actions_calibration.csv` compares all mappings on exactly the same
original windows, sides, entry prices and trigger times. It measures
probability correction independently of changed trade selection. The usual
replayed policies are also evaluated, with selection-dependent reliability by
minute, market-price band and model/market disagreement. These diagnostic bins
are not automatically converted into additional trading rules.

`protocol.json`, `selection.json` and `frozen_final.joblib` are written before
scoring the new interval. The predeclared new test is **August 15–September 12,
2026 UTC**, after the locally available SOL/Kalshi research history. Its final
pipeline uses only the original last fold's classifier, calibration data and
tuning dates. It performs no fit or policy selection on the new interval.
Old-period results remain explicitly exploratory. Every calibration arm is
reported on the new data; `selected` always refers to the arm chosen on the
old tuning period, never a new-period winner.

The backfill uses public Kalshi market/candlestick endpoints, including the
archive, plus public Coinbase one-minute candles. Original files remain
unchanged. Additional Coinbase history is appended into separate full-history
files to preserve exactly the same EMA/Kalman state. Raw successful responses
are cached with request URLs, receive times and atomic writes. Resume checks
that cached requests match their parameters. Public batch requests budget the
full rectangular ticker-count × requested-minute-span under the API limit.
Archived decimal-dollar strings and legacy integer-cent prices are parsed
separately. Null quotes remain absent; no future or synthetic quote is used to
fill a missing observation. Dataset manifests retain hashes and missing-data
counts, and evaluation reports actual listed/observable market coverage.

Outputs are under `backend/research/artifacts/calibration_sol_v1/`; the new
evaluation goes into its `fresh/` subdirectory. An already scored new period
cannot be overwritten. Forecast metrics, fee-aware decisions, predicted versus
realized selected-trade edge, conditional reliability, execution stress and
source/frozen-model manifests are saved. The two-cent purchase fee and zero
resolution fee remain fixed, with 25% coverage checked separately from returns.

The bounded live recorder captures public BTC/ETH/SOL Coinbase best-book
snapshots and the active SOL Kalshi book (up to ten levels). It stores request
send and response receive timestamps, raw payloads and round-trip times. This
is a data-quality smoke capture, not a complete event stream or a historical
fill simulator. It places no orders, requires no credentials, and exits after
the requested duration or the contract's close. Persistent collection is a
separate operational task; this command does not install a daemon or schedule.

## 15-minute settlement replay

```sh
uv run python -m backend.research.settlement_replay \
  --history backend/data \
  --history backend/data/fresh_20260815_20260912 \
  --recording backend/data/recorder \
  --recording backend/data/pi_kaggle \
  --output backend/research/artifacts/settlement_replay_100ms
```

The model estimates the probability of official BTC, ETH, and SOL settlement
at 10, 5, and 2 minutes to close. It combines the contract midpoint with the
Coinbase move from the minute before the contract opened, scaled by recent
volatility and time remaining. The pre-open Coinbase bar's open/close average
approximates the starting index level. A separate logistic model at each
checkpoint is fit to settled Kalshi contracts that closed before July 1, 2026
UTC. The replay compares this model with the raw midpoint and fitted
midpoint-only and spot-only models. Direction is scored against the official
Kalshi YES/NO result at the same eligible checkpoints for every model. An
exact 50% forecast earns half credit. [Kalshi crypto settlement rules](https://help.kalshi.com/en/articles/13823838-crypto-markets)

The first eligible signal per contract attempts to buy one YES or NO at a
limit equal to the displayed ask and holds to settlement. An eligible signal
requires an estimated profit of at least 2¢ per contract after the 2¢ opening
fee and a spread of at most 5¢. Historical candle closes are quote proxies
without depth. Tick decisions use completed Coinbase minutes and receive-time
Webull books at most two seconds old. The tick replay assumes 100 ms from
decision to execution and checks the latest received book for an ask at or
below the limit and displayed size of at least one contract. The historical
delay uses the next minute's close quote as a stress scenario. Both are
simulated fills. [Webull event contract fees](https://www.webull.com/help/faq/11174-Event-Contract-Fees)

The historical holdout includes 15,164 contracts with matched forecasts
and 44,587 scored checkpoints. Directional accuracy was 81.72% for spot
alone, 82.15% for the midpoint, and 82.21% for spot plus midpoint. The
combined model lost 0.64¢ per historical displayed-quote fill after fees.
The 100 ms tick replay produced nine combined-model fills on the laptop
and six on the Pi, for a total loss of $1.28. Fourteen of those fills
used the same book update at signal and simulated execution. The laptop
capture includes the U.S. morning, and both recordings are exploratory.

For later captures, reuse the same history and cutoff and pass the new
converted Parquet directory via `--recording` with a new `--output` directory.
`results.csv` reports fills, repeated-book fills, net and gross P&L, and
historical seven-day block-bootstrap intervals. `forecasts.csv` compares
directional accuracy and Brier scores on matched observations, with a
breakdown by decision time. `decisions.parquet` records order attempts,
prices, observed depth, outcomes, and fill status. `config.json` records
the settings and fitted model coefficients.

### Final-minute settlement experiment

```sh
uv run python -m backend.research.last_minute_replay \
  --recording backend/data/recorder \
  --recording backend/data/pi_kaggle \
  --output backend/research/artifacts/last_minute_replay_100ms
```

This replay evaluates entries with 45, 30, and 15 seconds remaining. At each
checkpoint it combines the observed portion of the final-minute Coinbase
midpoint average with a flat projection from the current midpoint. The
probability model compares that projection with the pre-open Coinbase average
and allows for recent spot volatility and a fixed two-basis-point standard
deviation for changes in the Coinbase-to-index basis. It gives equal weight
to the spot estimate and the contract midpoint. The current-spot control uses
the same blend and uncertainty but substitutes the current Coinbase midpoint
for the projected average.

Coinbase samples use receive times and a two-second freshness limit. The
replay requires complete pre-open and observed final-minute sample windows.
Both models use the same fee, entry threshold, and delayed limit fill rules
as the earlier tick replay. `coverage.csv` shows how many contracts had
usable spot data, two-sided quotes, or both at each checkpoint.

The two local captures produced usable inputs for 17 contracts and seven
simulated fills at 100 ms for the partial-average model. Six had a recorded
settlement and gained 26¢ in total. All seven fills used the same book
update at signal and simulated execution.

## Hourly strike ladders

```sh
uv run python -m backend.research.hourly_ladder \
  --history backend/data \
  --recording backend/data/recorder \
  --recording backend/data/pi_kaggle_refresh_20261119/parquet_hourly \
  --output backend/research/artifacts/hourly_ladder_20261119
```

The hourly replay covers one-hour BTC, ETH, and SOL above-strike contracts
at 30, 15, and 5 minutes to close. Each asset and expiry has one numeric
settlement value. At each checkpoint the model fits a Student-t distribution
to the remaining log price move from the last completed Coinbase minute to
official settlement, normalized by recent volatility and time remaining.
The probability above a strike is the distribution's right tail, which
decreases as strikes rise. [Kalshi crypto settlement rules](https://help.kalshi.com/en/articles/13823838-crypto-markets)

The market baseline projects observed midpoints onto a decreasing curve
and fits a monotone probability calibration. A learned convex blend of
the two curves uses the same market calibration. The distribution trains
on expiries before July 10, 2026 UTC. Quote calibration and blend weights
use July 10–23, and historical replay starts July 24. Forecast scores
average within each asset and expiry before averaging across expiries.

Each policy can attempt one entry per asset and expiry. It uses the first
checkpoint with enough estimated edge and chooses the largest estimated
edge across strikes at that time. The order buys one contract at a limit
equal to the observed ask and holds to official settlement. Entries
require 2¢ of estimated edge after the 2¢ opening fee, at most a 5¢ spread,
and a YES midpoint between 10¢ and 90¢. The historical replay reports
displayed-quote and next-minute limit scenarios. The recorder replay uses
receive-time books, a 100 ms delay, and displayed depth of at least one
contract. The minute and tick results are simulated quote-based fills.
[Webull event contract fees](https://www.webull.com/help/faq/11174-Event-Contract-Fees)

`forecasts.csv` reports direction accuracy and Brier score. Its 35–65¢
segment restricts scoring to close calls on the same observations.
`results.csv` reports P&L, fill counts, and historical block-bootstrap
intervals. `decisions.parquet` contains the chosen strikes and
`config.json` records the fitted parameters and input paths. Convert
additional raw captures with `backend.recorder.convert` before passing
their Parquet directories via `--recording`.

## Execution checks and November strategy search

The hourly Coinbase candidate buys one contract per asset and expiry at most. It
evaluates the 30-, 15-, and 5-minute checkpoints in order. A Student-t model
of the remaining price move gives a settlement probability for every strike.
The policy buys the side with the largest qualifying edge at the first eligible
checkpoint. The model and thresholds are in the original hourly ladder config.

The venue-clock audit freezes the previously selected orders, keeps their
displayed limits, and prices each order against the latest venue-timestamped book
at decision time plus 100 ms. Source-time bids establish simulated execution,
while receive-time data determine the signal. The venue timestamp describes a
published snapshot. Exchange-level book changes between snapshots are unobserved.
One stress uses the next distinct venue timestamp within one second. A separate
test leaves the limit resting for two seconds and counts opposite-aggressor
trades strictly through the limit totaling at least one contract. It charges the
full limit price and requires the reported trade second to fit entirely inside
the order lifetime. This measures a narrower set of possible fills. The
recorder block interval resamples four-hour blocks inside each capture.
[Webull trade-side definitions](https://developer.webull.com/apis/docs/market-data-api/enumerations/)

```sh
uv run --group recorder python -m backend.research.hourly_execution \
  --decisions backend/research/artifacts/hourly_ladder_20261119/decisions.parquet \
  --recording backend/data/recorder/parquet \
  --recording backend/data/pi_kaggle_refresh_20261119/parquet_hourly \
  --output backend/research/artifacts/hourly_execution_20261119
uv run python -m backend.research.hourly_holdout \
  --start 2026-11-09 --end 2026-11-16 \
  --data backend/data/hourly_holdout_nov09_16 \
  --model backend/research/artifacts/hourly_ladder_20261119/config.json \
  --output backend/research/artifacts/hourly_holdout_nov09_16
```

The holdout uses public one-minute quotes from the listed hourly strikes in
that week, official market results, and Coinbase minute bars. It applies the
saved density parameters without a fit or threshold search. Orders are
evaluated at the displayed ask and at the next minute's ask subject to the
original limit. Minute data have no displayed depth or 100 ms price history.
Each command expects a new output directory. Downloaded public responses are
cached in the data directory for reuse.

| Research module | Hypothesis and execution |
| --- | --- |
| `strike_pairs` | Buy lower-strike YES and higher-strike NO on the same asset and expiry when the combined ask plus fees is at most 99¢. Score each leg separately, including unhedged losing fills. |
| `linked_expiries` | Use a co-expiring market's bid and ask to estimate the probability at a different strike under a range of Coinbase volatility scales. Trade the hourly and 15-minute targets as separate policies. |
| `passive_settlement` | Estimate settlement after a posted bid is crossed. Fit on pre-June historical endpoint fills and choose the offset and margin in June, with a 50-settled-fill minimum. |
| `expiry_buffer` | Compare projected final-minute settlement to the published strike, with a running Coinbase-to-index adjustment estimated from observed 15-minute opening strikes. Buy a side at up to 90¢ when its buffer exceeds three estimated standard deviations. |
| `directional_entries` | Select a spot-following price and standardized-distance band before June. Independently test dislocations one minute after open when Coinbase is near the anchor. |
| `expiry_flip` | On each 15-minute market, detect the first qualifying one-second move of at least two basis points that changes the sign of the projected final-minute mean. Check receive-clock, venue-clock, and trade-print executions. |

Use `--help` on each module for its inputs. `expiry_flip --since` accepts a UTC
timestamp to score only newly opened contracts in a growing recorder snapshot.
For example, the cutoff after the local Pi capture is `2026-11-19T07:00:00Z`.
All research replays charge Webull's 2¢ opening fee per filled contract and
hold to official settlement.
[Webull's fee schedule](https://www.webull.com/help/faq/11174-Event-Contract-Fees)

For the next recorder upload, the same model can select and score entries
directly from a converted capture. The cutoff excludes every hourly contract
that opened before the end of the current Pi snapshot. The earlier observations
in that directory remain available for volatility warm-up.

```sh
uv run --group recorder python -m backend.research.hourly_execution \
  --model backend/research/artifacts/hourly_ladder_20261119/config.json \
  --recording backend/data/NEXT_CAPTURE/parquet \
  --since 2026-11-19T07:00:00Z \
  --output backend/research/artifacts/hourly_execution_next
```

### Results through November 19, 2026

The frozen hourly spot model produced the following net P&L for one contract
per fill. Each execution scenario replays its own eligible fills.

| Data and execution | Scored fills | Net P&L |
| --- | ---: | ---: |
| July–August minute archive, displayed quote | 1,108 | −$6.59 |
| July–August minute archive, next-minute limit | 566 | −$6.33 |
| November 9–15 public holdout, displayed quote | 369 | −$4.21 |
| November 9–15 public holdout, next-minute limit | 193 | +$4.36 |
| November recorder, venue book at 100 ms | 89 | +$4.55 |
| November recorder, next distinct venue update | 80 | +$2.43 |
| November recorder, trade strictly through a two-second resting limit | 10 | +$0.73 |

The public holdout had 471 asset-expiries with matched forecasts. Its 193
delayed fills received $13.87 of price improvement relative to the entry
limits. Charging those same fills the full limit produces −$9.51. Charging
the full limit on the recorder's 89 venue-clock fills produces +$4.51.
The archive covers the full quoted ladder, while the recorder subscribes to a
changing subset of strikes near the market.

The recorder had 56 winning fills. One-contract P&L was +$2.33 on the laptop
and +$2.22 on the Pi. The descriptive four-hour block interval for net profit
per fill spans −6.75¢ to +17.55¢. Decisions between 08:00 and 18:00 Eastern
lost $3.48 on 29 fills. The other 60 fills gained $8.03. The historical
next-minute replay had losses outside those hours. This leaves the economic
edge unresolved.

The final-minute flip reproduced its prior +$2.30 on four receive-clock
fills. Only one of five signals filled in the venue-clock replay, gaining
$0.29. The strict trade-print test selected the same signal and gained $0.21
at its limit.

### Subsecond scalps on 15-minute contracts

```sh
uv run python -m backend.research.subsecond_scalp \
  --development backend/data/recorder/parquet \
  --evaluation backend/data/pi_kaggle_refresh_20261119/parquet_shock \
  --output backend/research/artifacts/subsecond_15m_venue_20261119
```

Decisions use individual received Coinbase midpoint changes or Webull quote
updates at millisecond resolution. The primary replay allows 100 ms for each
order to reach the venue and 100 ms for an acknowledgement. A marketable
entry limit must buy one unit at or below the signal ask. An aggressive exit
sells at the observable venue bid with at least one unit. Both legs cost 2¢.
Missing exit bids are retried every 100 ms for up to two seconds and any
remaining inventory is carried to official settlement. The report includes
these exceptions and counts trades completed within one second of the signal.

The development grid tests a two-basis-point Coinbase impulse over 250 ms,
or a one-basis-point impulse aligned with at least a 2:1 contract bid-size
imbalance, at 250, 500 and 750 ms holding periods. The rule with the highest
net profit per filled entry on the laptop, subject to 30 fills across ten
contracts, is carried to the Pi. A loss-making development winner is retained
for diagnosis. Latency sensitivities rerun that rule without changing it.

A separate exploratory rule measures the Coinbase move since receipt of the
current contract quote. It estimates the change in settlement probability
from the contract midpoint, recent Coinbase volatility and the time left in
the settlement average. The predicted move must cover the displayed spread,
both fees and an extra cent. After an entry it can sell earlier than 750 ms
in response to a newly received bid that covers both fees and an extra cent.
The sale still incurs routing latency. A passive variant posts inside wide
spreads and requires the venue quote to move strictly through a resting limit
to infer a fill. All executions are simulations using published snapshots.
The recorder's observed contract-book packets were 313 ms apart at the median.

### Polymarket wallet entry-price analysis

Run the public-data script from the checkout root.

```sh
uv run python -m backend.research.polymarket_wallet \
  0xa6657ab4eb9d92c8bbfb1d1d52ce7205e4ca01e3 \
  --days 30 --timezone America/Chicago \
  --output backend/research/artifacts/polymarket_wallet_latest
```

The defaults are below 35¢ for low-priced entries, 35¢ through just under
65¢ for medium-priced entries, and 65¢ and above for high-priced entries.
Use `--low-below` and `--high-from` to adjust the bands. Use
`--slug-regex=-15m-` for 15-minute markets or `--as-of` to set a data cutoff.

Each entry groups fills on the same outcome in the same market, local
entry date and price band. The combined low/medium view counts each such
outcome once per date. Official payouts determine wins and losses. The
script excludes unresolved entries from win rates and P&L. It records
observed sales, inventory changes and purchases on both sides alongside
the entry-cohort results. P&L estimates the value of holding purchased shares
to resolution, using the reported cash spent on each buy. Wallet-level
fees, rebates outside the reported buy amounts, and portfolio cash flows
are outside that estimate.

The script writes `summary.csv`, `daily.csv`, `weekly.csv`, `entries.csv`
and `run.json`. The output directory must be new. The report uses the
[public account activity feed](https://docs.polymarket.com/api-reference/feeds/list-account-activity)
and [resolution lookup](https://docs.polymarket.com/api-reference/markets/get-resolution-state).

To estimate buying the opposite outcome, pass a wallet-report directory to
the inverse replay. This requires a report generated with the first-fill
price and per-fill fee basis.

```sh
uv run python -m backend.research.polymarket_inverse \
  --input backend/research/artifacts/polymarket_wallet_latest \
  --output backend/research/artifacts/polymarket_inverse_latest
```

The replay uses the complement of the wallet's fill price and the reported
binary payout. The two sizing rules match the wallet's share quantities
or spend $1 including fees at the first qualifying fill for each entry.
Use `--fee-rate` for a different taker fee schedule. The default 0.07 crypto
fee rate applies to price times one minus price, per share. Use
`--flat-fee 0.02` to model a 2¢ opening fee for every share. The report
stresses a further one, two, and three cents per share on the same
modeled fills. Complement prices are hypothetical, and the report can
estimate the maximum extra cost those fills can absorb. [Polymarket fees](https://docs.polymarket.com/trading/fees)

The proportional replay filters for 15-minute slugs and copies a fixed
percentage of each qualifying wallet fill on the opposite side. It keeps
the flat 2¢ fee, holds to official settlement, and uses the same entry
dates as the wallet report with its partial final day excluded.

```sh
uv run python -m backend.research.polymarket_scaled_copy \
  --report backend/research/artifacts/polymarket_wallet_latest \
  --bankroll 25 \
  --output backend/research/artifacts/polymarket_scaled_copy_latest
```

The report compares proportional fills, fills that meet the published order
minimum, and fills limited by available cash. It also tests accumulating
scaled fills within each market and side until the total reaches the
minimum. The batch uses the complement of the latest wallet fill price.
Settlement cash becomes available at the official resolution timestamp
in the replay. The report records total cash spent over the interval,
maximum cost per market, peak unsettled cost, and starting cash required.
Its archived inputs contain the public fill times, minimum sizes and
settlement clocks for the replay.

### Position sizing on frozen hourly entries

```sh
uv run python -m backend.research.hourly_sizing \
  --output backend/research/artifacts/hourly_sizing_equal_spend_latest
```

The replay keeps the same filled orders and compares one contract, fixed
cash, size proportional to estimated net edge, and size proportional to the
Kelly target for a binary payout. A fifth arm recalibrates probabilities on
the July–August next-minute fills before calculating the Kelly target.
Multipliers use the earlier sample's mean score and are capped at
0.25–3 times the base quantity. When the calibration gives the whole
development sample zero Kelly allocations, that arm uses the flat-size
baseline for comparison.

The equal-spend P&L column rescales each completed replay to the cash
deployed by its flat-share counterpart. This is a retrospective
comparison of allocation quality. It assumes the original fills at
the same prices for the modeled sizes. The at-limit stress charges
each fill the original limit.

### Position sizing on 15-minute entries

```sh
uv run python -m backend.research.fifteen_minute_sizing \
  --output backend/research/artifacts/fifteen_minute_sizing_latest
```

The settlement replay uses the frozen spot and spot-plus-book models at
10, 5, and 2 minutes to expiry. The later Pi capture is repriced on the
venue clock 100 ms after the decision. The scalp replay uses the original
750 ms trades and reconstructs each signal from received quotes. Size is
proportional to the model's estimated edge for settlement trades or the
reconstructed signal strength for scalps. The baseline also reports flat
cash and, for settlement trades, a Kelly weight. Weights are anchored to
the earlier sample and capped at 0.25–3 times base size.

The figures compare the same filled trades at equal cumulative cash
deployed. Fractional weighting assumes fill prices and depth survive the
size change. The limit-price stress removes simulated price improvement
on the original set of fills.

### Testing 15-minute entry signals before sizing

```sh
uv run python -m backend.research.fifteen_minute_signal_holdout \
  --output backend/data/fifteen_minute_holdout_nov09_16
uv run python -m backend.research.fifteen_minute_signal \
  --extra-history backend/data/fifteen_minute_holdout_nov09_16 \
  --output backend/research/artifacts/fifteen_minute_signals_latest
```

The study compares an order-book model with two extensions. The first adds
Coinbase distance from the contract opening level and recent changes in
that distance. The second adds quote divergence and contemporaneous signals
from the other two assets. The models evaluate each side separately at
10, 5, and 2 minutes from expiry. Training uses data before June 2026.
Thresholds are selected on June data with a 60-fill minimum and positive
P&L in both halves of the month.

One training target estimates settlement probability on all valid displayed
quotes. The other estimates it on the orders that survived the historical
one-minute limit check. A separate model estimates that fill probability.
The policy chooses at most one order attempt per contract and ranks
simultaneous opportunities by predicted after-fee return times estimated
fill probability. Historical returns are scored at the original order
limit and at the observed ask. Recorder fills use venue timestamps at
100 ms.

The sizing comparison holds selected and filled entries fixed and caps
relative quantities at 0.25–3.0 times the base amount. It compares equal
total cash spent and assumes the original fills at the modeled quantities.
The confidence bands come from validation predictions. A failed validation
arm can appear in the report as a diagnostic comparison.

### Own-asset features for 15-minute entries

```sh
uv run --group recorder python -m backend.research.fifteen_minute_own_asset \
  --output backend/research/artifacts/fifteen_minute_own_asset_latest
```

Each model starts with the order book and the same asset's Coinbase
movement. The path model adds directional efficiency, time spent above
the opening level, crossings, and location within the observed range.
The volatility model adds the five-to-sixty-minute volatility ratio,
the share of recent variance concentrated in the largest move, and the
contract range relative to volatility. The volume model adds recent
volume surprise and a pressure proxy based on where each bar closed
within its high–low range. The combined model uses all three families.

Only completed Coinbase bars feed the models. Recorder bars are built
from unique trades received before their minute ended. The published
historical minute bars and the recorder bars may differ when packets
arrive late. The common validation exercise uses June, and all extensions
carry their selected threshold into July–September, the Nov 9–15
archive, and the later recorder captures. The minute stress prices
the eligible fills at their original order limits. The 100 ms replay
uses venue timestamps.

### Coinbase bar lengths for 15-minute entries

```sh
uv run --group recorder python -m backend.research.fifteen_minute_bar_lengths \
  --output backend/research/artifacts/fifteen_minute_bar_lengths_latest
```

The experiment compares 1-, 2-, 3-, 5-, 10-, and 15-minute Coinbase OHLCV
bars for the asset underlying each contract. Each arm adds the same
four features to the existing model. The open-to-close move and
high–low range are scaled by preceding volatility. The other features
are close location in the range and volume relative to preceding median
minute volume.

Rolling bars end at the decision clock. Clock-aligned bars use the
latest completed UTC interval. The two definitions coincide for one
minute. A clock-aligned 15-minute bar observed inside an open contract
comes from the previous interval. A gap in the required Coinbase minutes
leaves a missing feature. The all-rolling arm adds all six lengths to the
same model.

The models are trained before June and use June to set entry thresholds.
The same 10-, 5-, and 2-minute entry checkpoints carry into the later
archives and recorder replays. The report gives filled counts, P&L and
per-fill returns, while the forecast-score report evaluates the same
state-side observations across feature groups.

### Twenty-candle charts at six Coinbase intervals

```sh
uv run --group recorder python -m backend.research.fifteen_minute_charts \
  --output backend/research/artifacts/fifteen_minute_20_bar_charts_latest
```

The chart feature arm uses 20 non-overlapping candles at each of 1, 2, 3,
5, 10, and 15 minutes. Each window ends at the last completed clock-aligned
bar available at the decision. The rolling 3-minute variants use a window
of 20 non-overlapping bars ending at the decision itself. The 15-minute
chart requires five hours of Coinbase history. Every model is evaluated on
the same snapshots with complete chart coverage.

The engineered features describe the trend and its fit, recent momentum,
higher highs and lows, price within the range, breakouts, pullback depth,
compression, relative volume, and recent candle pressure. A separate
model receives the normalized OHLC sequence of the raw 3-minute chart.
The chart-only outcome model sees the chart shapes, trade side, and time
remaining. It receives the actual contract ask for the trading decision.
The other chart models add their features to the existing Coinbase and
contract-book baseline.

Directional accuracy and Brier score use the same YES snapshots for each
model. The report also scores selected trades with the previous June
selection protocol and charges the opening fee. The November archive and
recorder captures were used in earlier experiments. Bar feature comparisons
on these periods are exploratory.

### Trading early ETH and SOL swings

```sh
uv run python -m backend.research.fifteen_minute_opening_swings \
  --output backend/research/artifacts/fifteen_minute_opening_executions_latest
```

The replay starts when the recorder receives a usable two-sided book
within the first minute after open. Entry signals occur in the next 30
seconds. It tests following and fading the first 5¢ move from the
initial midpoint. The reversal rule waits for a 5¢ move back from the
observed extreme. Two additional rules test following a move backed by
at least one basis point of Coinbase movement, and fading a move with
at most half a basis point of Coinbase movement.

The order buys at or below the signal ask if the venue book offers
one contract after 100 ms. Exits sell at the venue bid after 750 ms,
five seconds, or fifteen seconds. A separate fifteen-second arm sends
the exit early when a received bid would cover both 2¢ fees and a cent
of profit. Order routing still takes 100 ms. The laptop selects the
least-negative or most profitable unfiltered rule with 30 fills or more
for one check on the Pi. The full Pi table includes the other settings
as diagnostic comparisons.
