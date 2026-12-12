## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
export NASDAQ_DATA_LINK_API_KEY=...   # Sharadar Core US Equities bundle
export FRED_API_KEY=...               # free, https://fred.stlouisfed.org/docs/api/api_key.html
.venv/bin/ltforecast ingest sharadar  # or --from-dir ~/Downloads for hand-downloaded SHARADAR_*.zip
.venv/bin/ltforecast ingest fred
.venv/bin/ltforecast build            # data/core/<table>/year=YYYY/*.parquet
.venv/bin/ltforecast check            # exits 1 on any FAIL; writes data/reports/{coverage,spot_check}.csv
.venv/bin/ltforecast labels           # data/core/{labels,benchmark_daily,barrier_labels}
.venv/bin/ltforecast features         # data/core/{features_raw,features}; data/reports/feature_{ic,shift_test}.csv
.venv/bin/ltforecast baselines        # data/models/oof/<baseline>.parquet; data/reports/baselines.csv
.venv/bin/ltforecast train            # data/models/oof/forecast.parquet; data/reports/train_report.{md,json}
.venv/bin/ltforecast fit-final        # data/models/final/ (every model refit on all development rows)
.venv/bin/ltforecast robustness       # data/reports/robustness.{md,json} (plan-7 tests on the development OOF)
.venv/bin/ltforecast forecast AAPL    # one stock's report from data/models/final [--date D] [--json]
.venv/bin/ltforecast holdout --i-understand-this-runs-once   # ONCE: data/holdout/RESULT.json + the deployment
.venv/bin/ltforecast monthly          # refresh -> build -> check -> labels -> features -> score -> archive -> monitor
.venv/bin/ltforecast monitor          # data/reports/monitor_<as_of>.{md,json} [--as-of D]
.venv/bin/ltforecast retrain --through 2026-12-31   # annual: data/models/candidates/<run_id>/, then promote or keep
.venv/bin/pytest
```

Without vendor keys, `.venv/bin/ltforecast ingest synthetic [--n-stocks 300 --start 2000-01-03 --end 2025-12-31 --seed 0]`
replaces the two downloads with simulated vendor-shaped data that carries a modest planted signal
(parameters are recorded in `data/raw/SYNTHETIC.json`); every later command runs unchanged.
Real and synthetic raw data never mix: `ingest synthetic` refuses to overwrite vendor raw files unless
given `--force`, and `ingest sharadar` / `ingest fred` refuse to write over synthetic raw data unless
given `--replace-synthetic` (which deletes all synthetic raw files first). `build` records where the
core tables came from in `data/core/PROVENANCE.json` (`{"synthetic": true, ...}` plus a printed
SYNTHETIC DATA warning, or `{"synthetic": false}`).

Config: `config/universe.yaml` (universe filters, holdout dates, PIT, delisting and label rules),
`config/features.yaml` (the feature catalog), `config/model.yaml` (validation rules, the
pre-registered success criteria and the Phase 5-6 model settings). `baselines`, `train` and `fit-final`
read the `model.yaml` next to `--config` (or `--model-config`); `--fast` applies the file's `fast`
block (fewer seeds, no tuning grid, fewer Monte Carlo paths) and never changes folds, purge or criteria.
The `robustness`, `production` and `monitor` sections of `model.yaml` hold the Phase 7-10 thresholds.
They were set before any of those runs and are never tuned. They are left out of the model-config hash,
so editing a monitor threshold does not invalidate trained models, and `fast` cannot override them.
Every later command reads the same `--config` / `--model-config`; `robustness`, `holdout` and `retrain`
take `--fast` to match a `train --fast`.

## Labels (`labels.py`, `levels.py`)

One row per in-universe (stock, month end); horizons 3m/6m/12m = 63/126/252 trading days.

- `fwd_ret_h`: total return from `closeadj`. A delisting inside the window earns the assumed delisting
  return on the next trading day; the proceeds then sit in the benchmark until the window ends.
- `bench_ret_h`: a daily cap-weighted index of the universe. Members are the stocks in the universe at
  the previous month end, weighted by their previous-day market cap (`benchmark_daily`).
- `excess_h = log(1+fwd) − log(1+bench)`. `excess_w_h` is winsorized 1/99% per date.
  `rank_h` is the per-date percentile; `target = rank_12m` is the training label.
- `label_end_h` is the last day of each window, which Phase 4 uses to purge overlapping training rows.
  `period` marks each row dev / gap / holdout / live.
- Null labels: a window that runs past the data, or a stock whose prices stop without a delisting.
- `barrier_labels`: 25 TP/SL pairs per entry. Closes are checked daily. A gap through a level fills at
  the open; otherwise the fill is at the level. **σ is trailing 12m realized vol for now**, and becomes
  the forecast vol in Phase 6, when these labels get rebuilt.

## Features (`features/`)

One row per in-universe (stock, month end). `config/features.yaml` is the catalog: 36 features in ten
families, each with its definition, source fields, lookback, availability lag and citation.

- `features_raw`: the unranked values plus one `src_date_<family>` per family, the latest date of any
  input behind that row. The build fails if a source date is after the prediction date.
- `features`: what the models read. Stock features are ranked across stocks on each date into
  (−0.5, 0.5); value and quality also get a within-sector rank (`<name>_sr`). Missing stays null, with a
  `has_<family>` flag; linear models impute 0, the median rank. Ranks are never sign-flipped: the
  expected sign is in the catalog. The four context features are date-level and left unranked.
- Fundamentals are the latest fiscal period whose filing was usable at t (filing date + 1 trading
  day), as the market saw it then, and go null once the filing is older than 550 days. Price features
  use data through the month-end close only. Share counts and EPS are put on one split basis.
- `ltforecast features` also writes two development-period reports: the univariate rank IC of every
  feature (`feature_ic.csv`) and the shift test (`feature_shift_test.csv`), which flags a feature whose
  IC clearly improves when its value is made one month staler, in whichever direction the feature
  predicts (`orientation`, from the data; `gain` and `gain_tstat` are the oriented improvement and its
  Newey-West t-stat), so a feature and its negation get the same verdict. `leakage.shuffle_labels` permutes the
  labels within each date for the random-label test.

## Validation (`dataset.py`, `validation/`)

- `dataset.modeling_frame` joins features to labels and returns development rows only. Gap and holdout
  rows need a `HoldoutToken`, which nothing before the Phase 9 evaluation can issue.
- `splitter.walk_forward_folds`: expanding window, one test year per fold from 2010, with 12 purged
  months plus a 1-month embargo between the last training date and the test year. Inner validation is
  the last 24 training months, purged the same way. `assert_purged` checks every training label ends
  before the first test date.
- `runner.walk_forward` fits a fresh model per fold and scores the test rows from a frame with every
  label column removed.
- `metrics.py`: monthly rank IC with a Newey-West t-stat (12 lags), decile table and top-minus-bottom
  spread by year, calibration, interval coverage, size and regime breakdowns, deflated Sharpe, and
  `check_criteria` against the thresholds in `config/model.yaml`. Those thresholds are pre-registered
  and are never tuned.
- `experiments.log_run` appends every run to `experiments/runs.csv` (config hash, git commit, metrics,
  trial count); the trial count feeds the deflated Sharpe.

## Baselines (`models/baselines.py`)

- B0 predicts 0 for everyone (IC exactly 0); B1 is one signed factor (momentum 12-1, gross
  profitability, earnings yield); B2 averages the signed ranks of five themes (value, quality,
  momentum, low vol, low investment) with nothing fitted; B3 is a ridge on every ranked feature with
  alpha chosen by inner-validation IC.
- `ltforecast baselines` walks all six through the same purged folds as the main model. B2 is the bar:
  if the main model cannot beat it, B2 ships.

## Main model and TP/SL levels (`pipeline.py`, `models/`, `calibrate.py`, `exits.py`, `hitprob.py`, `explain.py`)

`ltforecast train` runs every step on development rows only, on the same walk-forward folds:

- Point forecast: LightGBM regression vs lambdarank at the base settings (optional 16-point grid), then
  an ensemble of 5 LightGBM seeds + B3 + B2, weighted on inner validation and shrunk halfway to equal
  weights. `rank_pct` is the per-date percentile.
- `prob` = P(12m excess > 0) from an isotonic map fit on earlier folds whose labels had ended.
- `sigma_hat`: a HAR-style ridge of log 12m realized vol. `q10/q50/q90`: LightGBM quantiles plus a
  conformal offset from the last 36 matured months, so the 10-90% range targets 80% coverage.
- TP/SL: the top quintile is simulated each month with 20 bps costs and gap fills; one global
  (k_tp, k_sl) pair is chosen by mean net Sharpe across folds subject to drawdown no worse than holding.
  If it does not beat holding, the levels are reported as risk reference levels. Trailing-stop and
  signal exits are reported alongside. Criterion 6 follows plan 0's "match or beat": on the held-out
  folds the pair's net Sharpe >= hold's and its max drawdown is no worse, and the hit probabilities are
  calibrated within 5 points (the hold pair passes by identity). The Newey-West beats-hold test (t >= 2)
  only decides EXIT ORDERS vs RISK REFERENCE (`metrics.judge_tpsl`, shared with the holdout). The barrier labels are rebuilt with sigma = `sigma_hat`.
- `p_tp/p_sl/p_none`: a Monte Carlo table (bootstrapped residuals per volatility bucket, drift from
  q50 + an assumed 6% market return) and a multiclass LightGBM, whichever has the lower OOF Brier score
  (or their average).
- `data/reports/train_report.md` checks all six pre-registered criteria, says whether the ensemble
  beats B2 (paired Newey-West IC test) and what to ship, and gives the deflated Sharpe with the trial
  count from `experiments/runs.csv`. A re-run of the same config on the same code logs 0 trials.
  Results on synthetic data are stamped SYNTHETIC DATA.

`ltforecast fit-final` refits everything on all development rows into `data/models/final/` (pickles with
JSON sidecars, `metadata.json` with git commit, `trained_through`, config hash, data fingerprint, trial
count). In code, `pipeline.load_final` + `pipeline.score` produce the forecast columns for any prediction
dates without reading labels; each row records `trained_through`. `score` also returns the B2 columns
(`b2_score`, `b2_rank_pct`, and `b2_prob` from its own isotonic map, `isotonic_b2.pkl`, fitted under the
same maturity rules), so B2 can be deployed in place of the ensemble.

Which model is live is recorded in `data/models/deployment.json`: `ensemble`, `b2` or `none` (NOT
DEPLOYED: reports show no rank or probability), with who decided (`train`, `holdout`, `kill_switch`,
`retrain`), why and when. Every change is also appended to `deployment_history.jsonl`. Until the holdout
decides, the train report's recommendation is used, except that a holdout which opened its labels and
wrote no result means `none`.

## Robustness (`robustness.py`, plan 7)

`ltforecast robustness` runs 12 tests on development rows only (the OOF of `train` plus dev labels) and
writes `data/reports/robustness.{md,json}`. Each test reports pass, fail or not_run with its numbers and
the pass condition; not_run always says why. A "What failed" section lists every fail and not_run. The
command exits 0 when tests fail, because documenting the failures is the point; it exits 1 only when it
cannot run (no train outputs, or stale ones).

- IC per sub-period, per size tercile and the sector make-up of the top-minus-bottom spread (a date, or
  date x tercile, needs `robustness.min_ic_names` names for its IC to count).
- Family ablation (each feature family dropped) and a shuffled-label permutation: single-seed LightGBM
  walk-forwards at the winner settings. Each run is a logged trial in `experiments/runs.csv`.
- The model-level shift test, equal-weight and sector-neutral benchmarks, and an annually rebalanced
  top-quintile portfolio after costs and turnover.
- TP/SL: the chosen pair vs hold by regime, with stops filled at the next open and 2x costs
  (`exits.fixed(..., stop_fill="next_open")`), and its ±1 grid-step neighbours.
- The vendor swap is not_run (single data vendor).

## Ticker report (`report.py`, plan 8)

`ltforecast forecast TICKER [--date D] [--json]` scores the whole universe cross-section of the date (default:
the latest complete month-end, as `monthly`; a `--date` inside the running month falls back to the previous
complete month-end) with `data/models/final` and prints one stock's report:

- the active model's rank and P(beat), with the realized rate and a Wilson interval of its OOF bucket
  (the development OOF and dev labels; after a promoted retrain, the candidate's OOF and the labels of
  every period matured by that retrain's `through`, read only once the holdout `RESULT.json` exists);
- the 10/50/90% excess-return range and forecast vs universe-median volatility;
- TP/SL prices with hit probabilities, reward:risk and expected value after costs, under EXIT ORDERS or
  RISK REFERENCE LEVELS. EXIT ORDERS needs the walk-forward verdict `exit_orders` and, once the holdout
  has run, `RESULT.json` showing the same pair beat plain holding (`report.tpsl_verdict`; the JSON carries
  `verdict_basis` and the walk-forward `train_verdict`);
- the top three drivers each way, and live model health from the latest monitor report.

It always ends with "Treat as one input, not a decision". The plan's Streamlit dashboard is deferred
(streamlit is not installed).

## Holdout (`holdout.py`, plan 9)

`ltforecast holdout --i-understand-this-runs-once` is the only code that opens the holdout labels, and it
runs once per holdout range: per data directory, and per repository through the experiment log
(`experiments/runs.csv`, best effort). Without the flag it prints what it would do and exits 2. It refuses,
before writing anything, if:

- `data/holdout/RESULT.json` exists. It then prints the stored result and exits 1.
- `data/holdout/LABELS_OPENED.json` exists (an earlier run opened the labels and wrote no result), or the
  experiment log shows the same range was opened from another data directory. Restore that directory's
  `RESULT.json`, `LABELS_OPENED.json` and deployment files instead of re-running. A synthetic rehearsal
  never blocks real data, but it does block a second synthetic rehearsal of the same range from this
  repository (e.g. after `rm -rf data`), because the log lives outside `data/`.
- `--fast` is given on data not marked synthetic, unless `--allow-fast-on-real-data` is also given.
- `src/`, `config/` or `pyproject.toml` has uncommitted changes. It lists the files.
- The holdout's 12m labels have not matured. It gives the date when they will be.
- The train outputs come from another commit, config, data or code. The code hash (`src/`, `config/`,
  `pyproject.toml`, `uv.lock`) is recorded by `train` and `fit-final`. Re-run `train`.

Otherwise it freezes the commit, the config hashes and, on real data only, a local `holdout-YYYYMMDD`
tag. It then:

1. refits on all development rows if `models/final` does not match;
2. scores the holdout;
3. only then creates `LABELS_OPENED.json` (exclusive), logs the opening, sets the deployment to `none`
   ("not concluded") and opens its labels;
4. checks the six criteria with the same code as `train`. On the holdout, criterion 2 counts 12-month
   blocks from the holdout start (Nov -> Oct) rather than calendar years; a trailing block under 6 months
   is left out. Criterion 6 is the match-or-beat rule above, and the walk-forward column is re-judged
   from `train_report.json` with it (`original_status` keeps what the report said).

If the run fails after the labels were opened, it writes `holdout/ABORTED.json` and a NOT DEPLOYED
deployment, then re-raises. It never writes `RESULT.json` in that case, so retrain stays locked; the
holdout is spent and must be resolved by hand.

Decision, quoted in the report:

- `deploy_ensemble`: the ensemble passes all six criteria in walk-forward and on the holdout, and beats
  B2 (paired Newey-West t >= 2).
- `deploy_b2`: otherwise, if the ensemble's holdout IC beats B0 (mean > 0, t >= 2). B2's own
  holdout IC is reported but does not enter the rule.
- `no_deploy`: otherwise.

It writes `RESULT.json` (write-once), `holdout/forecast.parquet`, `reports/holdout_report.md`, one
experiment-log row and the deployment, which names the evaluated `models/final` run_id. Do not tweak and
re-test on the holdout. Once `RESULT.json` or `LABELS_OPENED.json` exists, `train`, `fit-final` and the
baselines refuse to write the live models (use `retrain`), and any `models/final` other than the deployed run_id scores as NOT
DEPLOYED (unofficial).

## Production and monitoring (`production.py`, `monitor.py`, plan 10)

`ltforecast monthly [--date D] [--no-refresh] [--checks enforce|warn]` runs these steps:

1. Download Sharadar and FRED again (real data only).
2. Run build, check, labels and features. Any FAIL aborts unless `--checks warn`, which is for tiny test
   universes. In this gate `universe_count_stability` is judged only on the change into the latest
   month-end(s); an older jump is reported as a warn (`ltforecast check` still judges the full history).
3. Score the latest complete month-end with the final models and the deployed model's columns.
4. Archive the predictions to `data/predictions/date=YYYY-MM-DD/run=<UTC>.parquet` (exclusive create,
   read-only) with a row in `data/predictions/log.jsonl` (sha256, commit, model, checks).
5. Run `monitor` and write `reports/monthly_<date>.md`. A re-run of a date that already has an official
   run writes `reports/runs/monthly_<date>_run=<UTC>.md` and leaves the official report alone.

A run is OFFICIAL only if all three hold: it is the first run for its date, the date is the latest month-end
of the price data, and the date is after the models' `trained_through`. Re-runs and backfills are archived
but never monitored. A `--checks warn` run whose checks FAILED on data not marked synthetic is never
official and does not count as the date's first run.

`ltforecast monitor [--as-of D]` reads only official rows and labels matured by `as_of`:

- the rolling 12-month live 3m and 6m IC;
- PSI of raw feature values vs the development period;
- universe and non-null coverage;
- interval and P(beat) calibration;
- TP/SL hit-rate drift and stop clusters (a month's stop share > 3x its trailing mean; after a year with
  no stop hits, any stop hit alerts).

Until there is enough history, each metric says "not yet measurable (needs N more months)". Kill switch:
a rolling live 3m IC mean < 0 with Newey-West t < −2 over ≥ 12 matured months switches the ensemble to
B2 (`decided_by="kill_switch"`). It never switches back on its own. Only rows logged with the ensemble active
and dated after the last kill switch count, and a backdated `--as-of` (older than the latest official
prediction) never changes the deployment. The JSON's `kill_switch.action` says what happened: `none`,
`switched`, `no_change` or `historical_no_action`.

`ltforecast retrain --through D` is refused until the holdout has run. It trains a candidate on every period
with 12m labels matured by `D` into `data/models/candidates/<run_id>/`. It promotes the candidate only if
both hold on the dates both OOFs cover:

- its mean IC >= the incumbent's − 0.005;
- it passes at least as many criteria.

Promotion swaps in `models/final` and archives the old one in `models/archive/`. Either way, the decision
goes to `models/retrain_log.jsonl`. After a promotion, `models/oof` and `train_report.json` still describe
the old model; `fit-final` refuses to overwrite the promoted final after the holdout. The ticker report's
historical IC and its historical-calibration bucket follow the promoted candidate (its report and OOF,
with the labels of every period matured by the retrain's `through`).

The code never installs cron. A crontab that runs the monthly job at 06:00 on the 2nd weekday of each
month (approximately the 2nd trading day; holidays are not checked: the guard counts weekdays) and the
retrain each January (`logs/` must exist; `%` is escaped for cron):

```cron
0 6 * * 1-5    cd /path/to/system && [ "$(.venv/bin/python -c 'import datetime as d;t=d.date.today();print(sum(d.date(t.year,t.month,k).weekday()<5 for k in range(1,t.day+1)))')" = 2 ] && .venv/bin/ltforecast monthly >> logs/monthly.log 2>&1
0 6 15 1 *     cd /path/to/system && .venv/bin/ltforecast retrain --through "$(($(date +\%Y)-1))-12-31" >> logs/retrain.log 2>&1
```

## Point-in-time rules enforced in code

- Fundamentals: SF1 `AR*` dimensions only, first filing per period wins, usable from
  `datekey` + 1 trading day (`pit/asof.py`; `asof_join` asserts no row is used before it was public).
- Universe: unadjusted price > $5, market cap > $300M in `cpi_base_date` dollars deflated by the
  CPI *as released* on each date, 63-day ADV > $1M, Sharadar common-stock categories. Delisted names included.
- Macro: CPI from ALFRED first releases; observations older than ALFRED's vintage history fall back to
  observation date + `release_lag_days` and are flagged `first_release = false`.

## Vendor assumptions to verify on the first real ingest

These are encoded in code/config but were only tested against synthetic data. `ltforecast check` (and
the monthly gate) now tests each one that one data snapshot can test; a FAIL stops `monthly` unless
`--checks warn`.

| # | Assumption | If it is wrong | Check | Status |
|---|---|---|---|---|
| 1 | `DAILY.marketcap` is in **millions** (`universe.marketcap_unit`) | the $300M floor moves by the unit error: the universe is empty or unfiltered | `marketcap_unit`: median market cap / (unadjusted close x latest ARQ `sharesbas`) within x2 of 1 | FAIL |
| 1b | ...and is computed from filings known on that date | look-ahead in the size filter and the size features | none (needs DAILY vintages) | **unverified** |
| 2 | `SEP.volume` is split-adjusted like `SEP.close` | ADV, the $1M liquidity floor, amihud and turnover are off by the cumulative split factor before each split | `volume_split_basis`: dollar volume continuous across splits (median \|r\| <= 0.5, >= 5 splits) | FAIL (WARN under 5 splits) |
| 2b | the price side of the split adjustment | | `split_consistency` | WARN |
| 3 | `ACTIONS` uses the same tickers as `TICKERS(table=SEP)` | splits and dividends are dropped or credited to the company that reused the ticker | `actions_coverage`: split/dividend rows on an unknown ticker or outside its price history <= 5% | FAIL (WARN > 1%) |
| 3b | delisting codes are the ones in `delisting:` | an unlisted code gets `unknown_as` (-30%): a renamed merger code charges -30% to every takeover | `actions_coverage`: delisted universe members without a classified reason <= 50% | FAIL (WARN > 10%) |
| 4 | sector/industry are point-in-time | see below | `sector_coverage` (missing sectors only) | **cannot be fixed with this vendor** |
| 5 | SF1 AR* share counts and per-share values are as first reported, on the split basis of their filing date | every split-adjusted share count, EPS and DPS feature is wrong around splits | `share_basis` | FAIL (was WARN) |

If `share_basis` fails on real data, the counts are restated: remove the split division in
`features.investment.split_adjusted_context` (also used by the Piotroski score in `features/quality.py`)
and `features.earnings.split_adjusted_eps_context`. SF1 `sharefactor` is not a split-basis marker.
If `marketcap_unit` fails, the printed median ratio is the factor to apply to `universe.marketcap_unit`.

## Known gaps

What the pipeline does not do, what each gap can bias, and what guards it.

1. **Sectors are current-only.** `TICKERS.sector` is today's classification, applied to every past month.
   A company that changed sector (a reclassification or a change of business) is ranked
   against its present-day peers in 2005. That leaks a little future information into the within-sector
   ranks of value and quality (`<name>_sr`), and blurs the `sectors` and sector-neutral robustness tests.
   Guard: `family_ablation` also walks the model forward without every `_sr` column and reports that IC
   (report only: it never changes the pre-registered verdict, but it is one more logged trial). If the IC
   falls materially without them, treat the `_sr` gain as possibly look-ahead. Fix: a point-in-time
   classification source (e.g. historical SIC from SEC filings).
2. **Point-in-time market cap is assumed, not tested (1b).** Only the unit is checked.
3. **No second data vendor.** Robustness test 9 (`vendor_swap`) is `not_run`. Prices, fundamentals and
   delistings all come from Sharadar, so a vendor-wide error is invisible to every other test.
   Partial guard: `data/reports/spot_check.csv` lists 20 random (ticker, date, close) rows to compare by
   hand against another source after each build.
4. **Delisting returns are assumed.** Sharadar has none, so performance delistings get -30% and mergers
   0% (`delisting:`). Mis-coded delistings are caught by `actions_coverage`; the -30% itself is a
   literature value (Shumway 1997), not measured.
5. **Holidays in the cron guard.** The monthly cron line counts weekdays, not trading days.
6. **No dashboard.** The plan's Streamlit dashboard is deferred; the ticker report is CLI/JSON only.
