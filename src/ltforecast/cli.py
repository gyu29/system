"""ltforecast command line: ingest -> build -> check -> labels -> features -> baselines -> train -> fit-final
-> robustness -> forecast -> holdout -> monthly / monitor / retrain.

The clock is read here only (`check`, `holdout`, `monthly`, `retrain`) and passed down, so the library
functions are testable at any date."""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import polars as pl
import typer

from ltforecast.config import DEFAULT_CONFIG, load_config
from ltforecast.ingest import fred, sharadar, synthetic
from ltforecast.pit import tables
from ltforecast.store import Store

app = typer.Typer(no_args_is_help=True, help="Long-horizon stock return forecasting")
ingest_app = typer.Typer(no_args_is_help=True, help="Download vendor data into data/raw")
app.add_typer(ingest_app, name="ingest")

ConfigOpt = typer.Option(DEFAULT_CONFIG, "--config", help="Path to universe.yaml")
ModelConfigOpt = typer.Option(
    None, "--model-config", help="Path to model.yaml (default: model.yaml next to --config, else config/model.yaml)"
)
FastOpt = typer.Option(False, "--fast", help="Small run: fewer seeds, no tuning grid, fewer Monte Carlo paths")
ReplaceSyntheticOpt = typer.Option(
    False, "--replace-synthetic", help="Delete the synthetic raw data in data/raw before writing vendor data"
)


def _guard_vendor_write(store: Store, replace_synthetic: bool) -> None:
    """Refuse a vendor write over synthetic raw data (a mixed raw set), unless asked to replace it."""
    try:
        synthetic.guard_vendor_write(store, replace_synthetic)
    except RuntimeError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1) from e


@ingest_app.command("sharadar")
def ingest_sharadar(
    table: list[str] = typer.Option(list(sharadar.TABLES), "--table", help="Tables to download"),
    from_dir: Path | None = typer.Option(None, help="Load hand-downloaded SHARADAR_<TABLE>*.zip/csv files instead"),
    replace_synthetic: bool = ReplaceSyntheticOpt,
    config: Path = ConfigOpt,
) -> None:
    store = Store(load_config(config).data_dir)
    _guard_vendor_write(store, replace_synthetic)
    for t in table:
        if from_dir:
            matches = sorted(from_dir.glob(f"SHARADAR_{t}*"))
            if not matches:
                raise typer.BadParameter(f"no SHARADAR_{t}* file in {from_dir}")
            df = sharadar.load_export(matches[-1], t)
        else:
            typer.echo(f"requesting {t} export ...")
            df = sharadar.download_table(t)
        path = store.write_raw("sharadar", t, df)
        typer.echo(f"{t}: {df.height:,} rows -> {path}")


@ingest_app.command("fred")
def ingest_fred(replace_synthetic: bool = ReplaceSyntheticOpt, config: Path = ConfigOpt) -> None:
    cfg = load_config(config)
    store = Store(cfg.data_dir)
    _guard_vendor_write(store, replace_synthetic)
    # Two years before history_start, so trailing macro features exist from day one.
    start = cfg.dates.history_start.replace(year=cfg.dates.history_start.year - 2)
    frames = []
    for s in cfg.macro:
        df = fred.fetch_series(s, start)
        no_vintage = df.filter(~pl.col("first_release")).height
        typer.echo(f"{s.id}: {df.height:,} obs ({no_vintage} without a first-release vintage)")
        frames.append(df)
    store.write_raw("fred", "OBSERVATIONS", tables.build_macro(frames))


@ingest_app.command("synthetic")
def ingest_synthetic(
    n_stocks: int = typer.Option(300, help="Number of simulated securities"),
    start: str = typer.Option("2000-01-03", help="First price date (YYYY-MM-DD)"),
    end: str = typer.Option("2025-12-31", help="Last price date (YYYY-MM-DD)"),
    seed: int = typer.Option(0, help="Random seed; the data is deterministic given the seed"),
    force: bool = typer.Option(False, "--force", help="Overwrite vendor raw data already in data/raw"),
    config: Path = ConfigOpt,
) -> None:
    """Write simulated vendor-shaped data (with a planted signal) into data/raw, in place of the downloads."""
    import datetime as dt

    store = Store(load_config(config).data_dir)
    frames = synthetic.generate(n_stocks, dt.date.fromisoformat(start), dt.date.fromisoformat(end), seed)
    params = {"n_stocks": n_stocks, "start": start, "end": end, "seed": seed}
    try:
        marker = synthetic.write_raw(store, frames, params, force=force)
    except FileExistsError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1) from e
    for name, df in frames.items():
        typer.echo(f"{name}: {df.height:,} rows")
    typer.echo(f"synthetic data, not vendor data: parameters in {marker}")


@app.command()
def build(config: Path = ConfigOpt) -> None:
    """Build core point-in-time tables and the monthly universe from data/raw."""
    from ltforecast.steps import build_core

    build_core(load_config(config), echo=typer.echo)


@app.command()
def labels(config: Path = ConfigOpt) -> None:
    """Build forward-return and triple-barrier labels from the core tables (plan section 2)."""
    from ltforecast.steps import run_labels

    run_labels(load_config(config), echo=typer.echo)


@app.command()
def features(config: Path = ConfigOpt) -> None:
    """Build features_raw and features (plan section 3), then the univariate IC and shift-test reports."""
    from ltforecast.steps import run_features

    run_features(load_config(config), echo=typer.echo)


@app.command()
def check(config: Path = ConfigOpt) -> None:
    """Run data-quality tests. Exits non-zero if any check fails."""
    from ltforecast.steps import run_checks

    import datetime as dt

    results = run_checks(load_config(config), echo=typer.echo, today=dt.date.today())
    if any(r.status == "fail" for r in results):
        raise typer.Exit(1)


def _model_config_path(config: Path, model_config: Path | None) -> Path:
    """model.yaml: --model-config, else the one next to universe.yaml, else the repo default."""
    from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG

    if model_config is None:
        beside = Path(config).parent / "model.yaml"
        model_config = beside if beside.exists() else DEFAULT_MODEL_CONFIG
    return Path(model_config)


def _model_config(config: Path, model_config: Path | None, fast: bool):
    from ltforecast.modelconfig import load_model_config

    return load_model_config(_model_config_path(config, model_config), fast=fast)


def _synthetic_warning(store: Store) -> None:
    from ltforecast.pipeline import provenance

    if provenance(store).get("synthetic"):
        typer.echo("WARNING: SYNTHETIC DATA. Results say nothing about real markets.")


@app.command()
def baselines(fast: bool = FastOpt, config: Path = ConfigOpt, model_config: Path | None = ModelConfigOpt) -> None:
    """Walk the plan-5 baselines (B0-B3) forward; writes data/models/oof/<name>.parquet and
    data/reports/baselines.csv."""
    from ltforecast.features.catalog import load_catalog
    from ltforecast.pipeline import LiveModelsLocked, reports_dir, run_baselines

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    try:
        table, _ = run_baselines(store, cfg, _model_config(config, model_config, fast), load_catalog())
    except LiveModelsLocked as e:
        _fail(str(e))
    _synthetic_warning(store)
    for row in table.iter_rows(named=True):
        typer.echo(f"{row['model']:<26} mean IC {row['mean_ic']:+.4f}  NW t {row['nw_tstat']:+.2f}")
    typer.echo(f"baselines -> {reports_dir(store) / 'baselines.csv'}")


@app.command()
def train(fast: bool = FastOpt, config: Path = ConfigOpt, model_config: Path | None = ModelConfigOpt) -> None:
    """Walk-forward training of the plan-6 models on development rows; writes
    data/models/oof/forecast.parquet and data/reports/train_report.{json,md}."""
    from ltforecast.features.catalog import load_catalog
    from ltforecast.pipeline import LiveModelsLocked
    from ltforecast.pipeline import train as run_train

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    try:
        result = run_train(store, cfg, _model_config(config, model_config, fast), load_catalog())
    except LiveModelsLocked as e:
        _fail(str(e))
    _synthetic_warning(store)
    for c in result.report["criteria"]:
        typer.echo(f"[{c['status'].upper():4}] {c['n']}. {c['name']}: {c['detail']}")
    typer.echo(f"ensemble beats B2: {'yes' if result.report['beats_b2'] else 'no'}; "
               f"recommendation: {result.recommendation}; trials logged: {result.report['trial_count']}")
    typer.echo(f"forecast -> {result.paths['forecast']}; report -> {result.paths['report_md']}")


@app.command("fit-final")
def fit_final(fast: bool = FastOpt, config: Path = ConfigOpt, model_config: Path | None = ModelConfigOpt) -> None:
    """Refit every model on all development rows (after `train`); writes data/models/final/."""
    from ltforecast.features.catalog import load_catalog
    from ltforecast.pipeline import LiveModelsLocked
    from ltforecast.pipeline import fit_final as run_fit_final

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    try:
        out = run_fit_final(store, cfg, _model_config(config, model_config, fast), load_catalog())
    except LiveModelsLocked as e:
        _fail(str(e))
    _synthetic_warning(store)
    typer.echo(f"final models (trained through {cfg.dates.dev_end}) -> {out}")


def _date(value: str | None, flag: str) -> "dt.date | None":
    import datetime as dt

    if value is None:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError as e:
        raise typer.BadParameter(f"{flag} must be YYYY-MM-DD, got {value!r}") from e


def _repo_dir() -> Path:
    """The git work tree `holdout` freezes: this repository (tests point it at a tmp repo)."""
    from ltforecast.config import REPO_ROOT

    return REPO_ROOT


def _fail(message: str, code: int = 1) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


@app.command()
def robustness(fast: bool = FastOpt, config: Path = ConfigOpt, model_config: Path | None = ModelConfigOpt) -> None:
    """Plan-7 robustness tests on the development OOF of `train`; writes data/reports/robustness.{json,md}.
    Exits 0 even when tests fail (documenting failures is the point); 1 only if the run itself breaks."""
    from ltforecast import robustness as R
    from ltforecast.features.catalog import load_catalog

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    try:
        results = R.run_all(store, cfg, _model_config(config, model_config, fast), load_catalog())
    except (FileNotFoundError, ValueError) as e:
        _fail(str(e))
    json_path, md_path = R.write_reports(store, results)
    _synthetic_warning(store)
    for r in results:
        typer.echo(f"[{r.status.upper()}] {r.name}: {r.detail}")
    counts = {s: sum(r.status == s for r in results) for s in R.STATUSES}
    typer.echo(", ".join(f"{n} {s}" for s, n in counts.items()) + f"; report -> {md_path} and {json_path}")


@app.command()
def forecast(
    ticker: str = typer.Argument(..., help="Ticker, case-insensitive"),
    date: str | None = typer.Option(None, "--date", help="Prediction date YYYY-MM-DD (default: latest complete month-end, as monthly)"),
    as_json: bool = typer.Option(False, "--json", help="Print the forecast as JSON"),
    config: Path = ConfigOpt,
    model_config: Path | None = ModelConfigOpt,
) -> None:
    """Plan-8 ticker report from data/models/final: rank, P(beat), range, TP/SL levels, drivers, health."""
    from ltforecast.features.catalog import load_catalog
    from ltforecast.report import render_json, render_text, ticker_forecast

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    day = _date(date, "--date")
    try:
        f = ticker_forecast(store, cfg, _model_config(config, model_config, False), load_catalog(), ticker, day)
    except (ValueError, FileNotFoundError) as e:  # TickerError is a ValueError
        _fail(str(e))
    # render_text prints the SYNTHETIC DATA banner itself
    typer.echo((render_json(f) if as_json else render_text(f)).rstrip("\n"))


@app.command()
def holdout(
    i_understand: bool = typer.Option(
        False, "--i-understand-this-runs-once", help="Required: the holdout is evaluated once per data directory"
    ),
    fast: bool = typer.Option(False, "--fast", help="Use the fast model settings (only to match a `train --fast`)"),
    allow_fast_on_real_data: bool = typer.Option(
        False, "--allow-fast-on-real-data",
        help="With --fast on data not marked synthetic: spend the one-time holdout on the fast models anyway"),
    config: Path = ConfigOpt,
    model_config: Path | None = ModelConfigOpt,
) -> None:
    """Plan-9 one-time holdout evaluation and go / no-go decision (once per holdout range per data directory and,
    via the experiment log, per repository). Without the flag: print the plan, exit 2."""
    import datetime as dt
    import json

    from ltforecast import holdout as H
    from ltforecast.dataset import HoldoutLockedError
    from ltforecast.features.catalog import load_catalog
    from ltforecast.modelconfig import load_model_config

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    mpath = _model_config_path(config, model_config)
    mcfg = load_model_config(mpath, fast=fast)
    if not i_understand:
        typer.echo(H.plan_text(store, cfg, mcfg))
        raise typer.Exit(2)
    try:
        res = H.evaluate_holdout(store, cfg, mcfg, load_catalog(), repo_dir=_repo_dir(), model_config_path=mpath,
                                 config_path=Path(config), now=dt.datetime.now(dt.UTC),
                                 allow_fast=allow_fast_on_real_data)
    except H.HoldoutAlreadyEvaluated as e:
        stored = H.read_result(store)
        typer.echo(f"error: {e}", err=True)
        if stored is not None:
            typer.echo(json.dumps(stored, indent=2, sort_keys=True))
        elif H.opened_path(store).exists():
            typer.echo(f"no {H.result_path(store)}: an earlier run opened the holdout labels and did not finish; "
                       "the holdout is spent and is never evaluated again")
        raise typer.Exit(1) from e
    except (H.HoldoutRefused, HoldoutLockedError, FileNotFoundError) as e:
        _fail(str(e))
    _synthetic_warning(store)
    for c in res.result.get("criteria", []):
        typer.echo(f"[{str(c['status']).upper():4}] {c['n']}. {c['name']}: {c['detail']}")
    typer.echo(f"decision: {res.decision.outcome} (active model {res.decision.active}): {res.decision.reason}")
    typer.echo(f"freeze: commit {res.freeze.commit[:12]}; {res.freeze.tag_note}")
    for name, path in res.paths.items():
        typer.echo(f"{name} -> {path}")


@app.command()
def monthly(
    date: str | None = typer.Option(None, "--date", help="Month-end to score (default: the latest complete one)"),
    no_refresh: bool = typer.Option(False, "--no-refresh", help="Skip the vendor download"),
    checks: str = typer.Option("enforce", "--checks", help="enforce (abort on any FAIL) or warn (tiny test universes; a warn run "
                                "whose checks FAILED on data not marked synthetic is archived but never official)"),
    config: Path = ConfigOpt,
    model_config: Path | None = ModelConfigOpt,
) -> None:
    """Plan-10 monthly job: refresh -> build -> check -> labels -> features -> score -> archive -> monitor."""
    import datetime as dt

    from ltforecast import production
    from ltforecast.features.catalog import load_catalog

    if checks not in production.CHECK_MODES:
        raise typer.BadParameter(f"--checks must be one of {', '.join(production.CHECK_MODES)}")
    cfg = load_config(config)
    store = Store(cfg.data_dir)
    day = _date(date, "--date")
    try:
        production.monthly(store, cfg, _model_config(config, model_config, False), load_catalog(), date=day,
                           refresh=not no_refresh, now=dt.datetime.now(dt.UTC), checks=checks, echo=typer.echo)
    except production.ChecksFailed as e:
        _fail(str(e))
    except (ValueError, FileNotFoundError) as e:
        _fail(str(e))
    _synthetic_warning(store)


@app.command()
def monitor(
    as_of: str | None = typer.Option(None, "--as-of", help="Monitoring date (default: the latest complete month-end)"),
    config: Path = ConfigOpt,
    model_config: Path | None = ModelConfigOpt,
) -> None:
    """Plan-10 monitoring of the official prediction log: live IC, PSI, coverage, calibration, TP/SL drift,
    kill switch; writes data/reports/monitor_<as_of>.{json,md}."""
    from ltforecast import monitor as mon
    from ltforecast import production
    from ltforecast.features.catalog import load_catalog

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    day = _date(as_of, "--as-of")
    if day is None:
        day = production.default_date(store, production.latest_month_end(production.price_calendar(store)))
    rep = mon.run(store, cfg, _model_config(config, model_config, False), load_catalog(), as_of=day)
    js = rep.to_json()
    _synthetic_warning(store)
    typer.echo(f"monitor as of {js['as_of']}; active model {js['active_model']}")
    for h, sec in js["live_ic"].items():
        typer.echo(f"live {h} IC [{sec['status']}]: {sec['detail']}")
    typer.echo(f"kill switch: {mon.kill_switch_state(js['kill_switch'])}: {js['kill_switch']['detail']}")
    for a in js["alerts"]:
        typer.echo(f"[{a['severity'].upper()}] {a['name']}: {a['detail']}")
    if not js["alerts"]:
        typer.echo("no alerts")
    for name, path in rep.paths.items():
        typer.echo(f"{name} -> {path}")


@app.command()
def retrain(
    through: str = typer.Option(..., "--through", help="As-of date YYYY-MM-DD: rows whose 12m labels matured by it"),
    fast: bool = FastOpt,
    config: Path = ConfigOpt,
    model_config: Path | None = ModelConfigOpt,
) -> None:
    """Plan-10 annual retrain into data/models/candidates/<run_id>/ and the pre-set promotion rule. Allowed
    only after the holdout evaluation."""
    import datetime as dt

    from ltforecast import production
    from ltforecast.dataset import HoldoutLockedError
    from ltforecast.features.catalog import load_catalog

    cfg = load_config(config)
    store = Store(cfg.data_dir)
    day = _date(through, "--through")
    try:
        res = production.retrain(store, cfg, _model_config(config, model_config, fast), load_catalog(), through=day,
                                 now=dt.datetime.now(dt.UTC), echo=typer.echo)
    except (HoldoutLockedError, FileNotFoundError, FileExistsError) as e:
        _fail(str(e))
    _synthetic_warning(store)
    typer.echo(f"{'PROMOTED' if res.promoted else 'kept the incumbent'}: candidate {res.run_id} -> {res.candidate_dir}")
    if res.archive_dir is not None:
        typer.echo(f"previous final models archived -> {res.archive_dir}")


if __name__ == "__main__":
    app()
