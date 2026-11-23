"""The data steps of the pipeline as plain functions: build -> check -> labels -> features.

The CLI commands `build`, `check`, `labels` and `features` delegate here (same output), and the
monthly production job (Phase 10) calls them directly. Every step takes the loaded `Config` and an
optional `echo(str)` that receives the progress lines the CLI prints (default: silent); none of them
exits the process or imports typer. Each returns a small summary dict (`run_checks`: the results).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from ltforecast.store import Store

if TYPE_CHECKING:
    import datetime as dt

    from ltforecast.config import Config
    from ltforecast.quality import CheckResult

Echo = Callable[[str], None]


def _silent(_: str) -> None:
    pass


def build_core(cfg: Config, *, echo: Echo | None = None) -> dict:
    """Core point-in-time tables and the monthly universe from data/raw, plus data/core/PROVENANCE.json.
    Returns {"rows": {table: n}, "universe_months", "universe_median", "provenance"}."""
    from ltforecast.ingest import synthetic
    from ltforecast.pit import tables
    from ltforecast.quality import universe_counts
    from ltforecast.universe import build_universe

    echo = echo or _silent
    store = Store(cfg.data_dir)
    rows: dict[str, int] = {}

    actions = store.scan_raw("sharadar", "ACTIONS").collect()
    securities = tables.build_securities(store.scan_raw("sharadar", "TICKERS").collect(), actions, cfg.delisting)
    store.write("securities", securities)
    rows["securities"] = securities.height
    echo(f"securities: {securities.height:,} ({securities['delisted_date'].is_not_null().sum():,} delisted)")

    prices = tables.build_prices(store.scan_raw("sharadar", "SEP"), actions, securities)
    store.write("prices_daily", prices)
    rows["prices_daily"] = prices.height
    echo(f"prices_daily: {prices.height:,}")

    fund = tables.build_fundamentals(store.scan_raw("sharadar", "SF1"), securities, cfg.pit.sf1_dimensions)
    store.write("fundamentals_pit", fund)
    rows["fundamentals_pit"] = fund.height
    echo(f"fundamentals_pit: {fund.height:,}")

    mcap = tables.build_marketcap(store.scan_raw("sharadar", "DAILY"), securities, cfg.universe.marketcap_unit)
    store.write("marketcap_daily", mcap)
    rows["marketcap_daily"] = mcap.height

    macro = store.scan_raw("fred", "OBSERVATIONS").collect()
    store.write("macro_pit", macro)
    rows["macro_pit"] = macro.height

    universe = build_universe(prices, securities, mcap, macro, cfg.universe, cfg.dates.history_start)
    store.write("universe", universe)
    rows["universe"] = universe.height
    n = universe_counts(universe)["n"]
    echo(f"universe: {n.len()} months, median {n.median():.0f} stocks/month")

    # provenance of the core tables: later phases (holdout, report, production) read it
    provenance = {"synthetic": False}
    if synthetic.raw_is_synthetic(store):
        provenance = {"synthetic": True, **json.loads(synthetic.marker_path(store).read_text())}
        echo("WARNING: SYNTHETIC DATA. The core tables are built from simulated data, not vendor data.")
    path = store.root / "core" / "PROVENANCE.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance, indent=2) + "\n")
    return {"rows": rows, "universe_months": n.len(), "universe_median": n.median(), "provenance": provenance}


def run_labels(cfg: Config, *, echo: Echo | None = None) -> dict:
    """Forward-return and triple-barrier labels from the core tables (plan section 2): writes
    benchmark_daily, labels, barrier_labels. Returns {"labels": n rows, "labelled": {horizon: n},
    "barrier_labels": n rows}."""
    from ltforecast.labels import build_labels, delisting_returns
    from ltforecast.levels import barrier_labels, trailing_sigma

    echo = echo or _silent
    store = Store(cfg.data_dir)
    rules = cfg.labels
    prices = store.scan("prices_daily").collect()
    securities = store.scan("securities").collect()

    lab, bench = build_labels(
        prices,
        store.scan("universe").collect(),
        store.scan("marketcap_daily").collect(),
        securities,
        rules,
        cfg.delisting,
        cfg.dates,
    )
    store.write("benchmark_daily", bench)
    store.write("labels", lab)
    labelled = {}
    for name in rules.horizons:
        n = lab[f"fwd_ret_{name}"].is_not_null().sum()
        labelled[name] = int(n)
        echo(f"labels {name}: {n:,} of {lab.height:,} rows")

    b = rules.barriers
    calendar = bench["date"]
    entries = (
        lab.filter(pl.col(f"fwd_ret_{b.horizon}").is_not_null())
        .select("security_id", "date")
        .join(trailing_sigma(prices, b.sigma_window, b.sigma_min_obs), on=["security_id", "date"], how="left")
    )
    bar = barrier_labels(
        prices,
        entries,
        delisting_returns(securities, cfg.delisting, calendar),
        calendar,
        rules.horizons[b.horizon],
        b,
    )
    store.write("barrier_labels", bar)
    echo(f"barrier_labels: {bar.height:,} rows ({len(b.k_tp) * len(b.k_sl)} TP/SL pairs)")
    return {"labels": lab.height, "labelled": labelled, "barrier_labels": bar.height}


def run_features(cfg: Config, *, echo: Echo | None = None) -> dict:
    """features_raw and features (plan section 3), then the univariate IC and shift-test reports on
    development rows only. Returns {"features": n rows, "dev_rows": n, "shift_flagged": [names],
    "reports": dir}."""
    from ltforecast.dataset import modeling_frame
    from ltforecast.features.build import SF1_METRICS, build_features
    from ltforecast.features.catalog import load_catalog
    from ltforecast.features.leakage import shift_test, univariate_ic
    from ltforecast.features.panel import make_context

    echo = echo or _silent
    store = Store(cfg.data_dir)
    catalog = load_catalog()
    raw, feats = build_features(make_context(store, cfg, metrics=SF1_METRICS), catalog)
    store.write("features_raw", raw)
    store.write("features", feats)
    echo(f"features: {feats.height:,} rows, {len(catalog.names())} features, {len(catalog.model_columns())} model columns")

    # Reports use development rows only: modeling_frame never reads gap or holdout labels.
    frame = modeling_frame(store, cfg, catalog, periods=("dev",))
    cols = catalog.linear_columns()
    signs = pl.DataFrame({"feature": catalog.names(), "sign": [catalog.spec(n).sign for n in catalog.names()]})
    ic = univariate_ic(frame, cols).join(signs, on="feature", how="left")
    shift = shift_test(frame, cols)
    reports = store.root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    ic.write_csv(reports / "feature_ic.csv")
    shift.write_csv(reports / "feature_shift_test.csv")
    flagged = shift.filter(pl.col("flagged"))["feature"].to_list()
    echo(f"univariate IC and shift test on {frame.height:,} dev rows -> {reports}")
    echo(f"shift test: {', '.join(flagged) + ' FLAGGED (IC improves when lagged a month)' if flagged else 'no feature flagged'}")
    return {"features": feats.height, "dev_rows": frame.height, "shift_flagged": flagged, "reports": reports}


def run_checks(cfg: Config, *, echo: Echo | None = None, report_dir: Path | None = None,
               today: dt.date | None = None) -> list[CheckResult]:
    """Data-quality tests (`quality.run_all`); echoes one line per check and where the reports went.
    Returns the results; the caller decides what a "fail" means (the CLI exits 1)."""
    from ltforecast.quality import run_all

    echo = echo or _silent
    store = Store(cfg.data_dir)
    results = run_all(store, cfg, report_dir, today=today)
    for r in results:
        echo(f"[{r.status.upper():4}] {r.name}: {r.detail}")
    echo(f"coverage and spot-check reports in {report_dir or store.root / 'reports'}")
    return results
