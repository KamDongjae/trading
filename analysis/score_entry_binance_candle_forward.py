"""Freeze a Binance candle score and read independent later archive outcomes."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_setups as study
from score_entry_net_policy_audit import TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


BUNDLE = study.archive.CACHE / "binance_candle_score_forward.joblib"
EXTENDED_BUNDLE = study.archive.CACHE / "binance_candle_score_extended_forward.joblib"
AGREEMENT_PLAN = study.archive.CACHE / "binance_candle_agreement_forward.joblib"
OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_forward.json"


def rising_long_breakouts(rows):
    return rows.loc[rows.verdict.eq("LONG") & rows.setup.eq("close_breakout") & rows.market_regime.eq("up")]


def signal_recipe():
    stages = (study.add_readback, study.indicators, study.signal_mask, study.year_rows, study.score,
              study.archive.history, study.archive.candle_readback, study.archive.market_states,
              study.archive.archive_panel, study.archive.with_outcomes, study.archive.entry_returns)
    specification = repr((study.FEATURES, study.archive.COOLDOWN, [inspect.getsource(stage) for stage in stages]))
    return hashlib.sha256(specification.encode()).hexdigest()


def save_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    joblib.dump(data, tmp, compress=3)
    try:
        os.link(tmp, path)
    except FileExistsError:
        return joblib.load(path)
    finally:
        tmp.unlink()
    return data


def freeze():
    if BUNDLE.is_file():
        saved = joblib.load(BUNDLE)
        print("Already frozen", saved["report"]["registered_at_kst"], saved["report"]["revision"], flush=True)
        return saved
    reference = json.loads(study.OUTPUT.read_text(encoding="utf-8-sig"))
    with threadpool_limits(limits=4):
        archive = study.load_panel()
        training = archive.loc[archive.complete_at.lt(study.TRAIN_END)]
        assert training.timestamp.lt(study.TRAIN_END).all()
        models, sources = study.fit_models(training)
        earlier_tests = study.score(archive.loc[archive.timestamp.ge(study.TRAIN_END)], models)
    selected = earlier_tests.loc[earlier_tests.probability.ge(TARGET)]
    fixed = study.collect(selected.loc[selected.timestamp.ge(study.HOLDOUT_START)])
    if sources != reference["training"] or fixed != reference["policies"]["fixed_55"]:
        raise ValueError("Frozen candle score must reproduce the independently timed archive result")
    verification = {str(year): {"all": observed_target(rows.net_pct),
                                "up_long_breakout": observed_target(rising_long_breakouts(rows).net_pct)}
                    for year, rows in selected.groupby(selected.timestamp.dt.year)}
    meta = {"revision": joblib.hash((models, study.FEATURES, sources, TARGET)), "registered_at_kst": kst_now().isoformat(),
            "threshold": TARGET, "training_data_end_exclusive_kst": study.TRAIN_END.isoformat(),
            "fee_per_side": study.archive.FEE, "slippage_per_side": study.archive.SLIP,
            "validation": verification, "training": sources, "signal_recipe": signal_recipe()}
    saved = save_once(BUNDLE, {"report": meta, "models": models, "features": tuple(study.FEATURES)})
    print("Frozen", saved["report"]["registered_at_kst"], saved["report"]["revision"], flush=True)
    return saved


def readback(saved, forecast, now):
    meta = saved["report"]
    if saved["features"] != tuple(study.FEATURES):
        raise ValueError("Candle input schema differs from the frozen score schema")
    if meta["signal_recipe"] != signal_recipe():
        raise ValueError("Candle signal construction differs from the frozen trial")
    if (meta["fee_per_side"], meta["slippage_per_side"]) != (study.archive.FEE, study.archive.SLIP):
        raise ValueError("Forward archive costs must match the frozen comparison")
    registered = pd.Timestamp(meta["registered_at_kst"])
    if now < registered:
        raise ValueError("Forward archive observation precedes trial registration")
    tape = pd.read_pickle(forecast)["ts"]
    signal_times = tape + pd.Timedelta(hours=1)
    pending = signal_times.loc[signal_times.gt(registered) & signal_times.le(now)]
    report = {"stage": "forward_archive_replay", "observed_at_kst": now.isoformat(), "frozen": meta,
              "forecast_path": str(forecast), "latest_archive_signal_hour_kst": signal_times.max().isoformat(),
              "scored_settled": 0, "accepted_55": observed_target(pd.Series(dtype=float)),
              "up_long_breakout_55": observed_target(pd.Series(dtype=float))}
    if pending.empty:
        return {**report, "status": "awaiting_new_archive"}
    known = pending.loc[pending + pd.Timedelta(hours=4) <= now]
    if known.empty:
        return {**report, "status": "awaiting_four_hour_outcomes"}
    rows = [study.year_rows(int(year), forecast_path=forecast) for year in sorted(tape.loc[known.index].dt.year.unique())]
    rows = pd.concat(rows, ignore_index=True)
    rows = rows.loc[rows.timestamp.gt(registered) & rows.complete_at.le(now)]
    if rows.empty:
        return {**report, "status": "awaiting_settled_candidates"}
    with threadpool_limits(limits=4):
        scored = study.score(rows, saved["models"])
    selected = scored.loc[scored.probability.ge(meta["threshold"])]
    return {**report, "status": "collecting", "scored_settled": len(scored),
            "accepted_55": observed_target(selected.net_pct),
            "up_long_breakout_55": observed_target(rising_long_breakouts(selected).net_pct),
            "one_position_55": observed_target(study.holdout.disjoint(selected).net_pct),
            "score_order": score_win_order(scored, "probability", (*study.CONTEXT, "block_start"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=study.holdout.FORECAST_2026)
    args = parser.parse_args()
    report = readback(freeze(), args.forecast, kst_now())
    write_json(OUTPUT, report)
    print(report["status"], report["latest_archive_signal_hour_kst"], report["scored_settled"], flush=True)


if __name__ == "__main__":
    main()
