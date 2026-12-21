"""Independently replay a proposed Binance stop report against its saved simulation."""

import argparse
from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import binance_backtest16 as backtest
import loss_cases as baseline


BASE_FIELDS = ("n", "loss_n", "touch_n", "liq5_n", "pnl5")
COVERAGE_ADDITIONS = ("outside_backtest_span_n", "in_span_mismatch_n", "ambiguous_n")


def baseline_statistics(report):
    model = report["model_5x"]
    return {**{key: report["all"][key] for key in BASE_FIELDS},
            "account_matches": model["account_matches"], "modeled_touch_n": model["touch_n"]}


def synthetic_checks(candidate):
    hour = pd.Timestamp("2000-01-01")

    def position(before, through, amount, pnl, fee, liq=False):
        return {"ts": hour, "side": "short", "entry_price": 100,
                "adverse_price_before_exit": before, "adverse_price_through_exit": through,
                "amount": amount, "pnl": pnl, "liq": liq, "entry_fee_pct": fee, "exit_fee_pct": fee}

    rows = [position(105, 105, 100, 10, .5), position(111, 111, 50, 20, .5), position(120, 120, 200, -180, 1, True)]
    levels = candidate.stop_sim(rows)["stops"]
    for key, count, cash in (("0.1", 2, -78.5), ("0.12", 1, -54.), ("0.15", 1, -72.)):
        assert levels[key]["stopped_n"] == count and math.isclose(levels[key]["pnl3"], cash), key
    boundary = {}
    for label, liquidated in (("b", True), ("c", False), ("liq_nan", float("nan"))):
        result = candidate.stop_sim([position(105, 110, 100, -90, .5, liquidated)])
        stop = result["stops"]["0.1"]
        assert stop["stopped_n"] == stop["uncertain_n"] == 1
        assert result["baseline_liq3"] == stop["uncertain_liq_n"] == int(liquidated is True) and stop["liq3"] == 0
        boundary[label] = {key: stop[key] for key in ("stopped_n", "uncertain_n", "uncertain_liq_n", "liq3")}
    empty = candidate.summarize(pd.DataFrame(), pd.DataFrame(), hour)["stop_sim"]
    assert empty["status"] == "skipped"
    return {"a_inputs": [{key: row[key] for key in ("adverse_price_before_exit", "amount", "pnl", "entry_fee_pct", "exit_fee_pct")}
                         for row in rows],
            "a_stop": {key: {"stopped_n": row["stopped_n"], "pnl3": round(row["pnl3"], 2)} for key, row in levels.items()},
            **boundary, "empty": empty}


def compare(old, new):
    reduced = deepcopy(new)
    replay = reduced.pop("stop_sim")
    coverage = reduced["model_5x"]["account_match_coverage"]
    additional = {key: coverage.pop(key) for key in COVERAGE_ADDITIONS}
    expected = {"outside_backtest_span_n": coverage["binance_valid_n"] - coverage["in_backtest_entry_span_n"],
                "in_span_mismatch_n": coverage["in_backtest_entry_span_n"] - coverage["same_hour_n"],
                "ambiguous_n": coverage["same_hour_n"] - coverage["matched_n"]}
    assert expected == additional
    assert all(n >= 0 for n in additional.values())
    assert sum(additional.values()) + coverage["matched_n"] == coverage["binance_valid_n"]
    assert json.dumps(old, sort_keys=True) == json.dumps(reduced, sort_keys=True)
    return replay, {**additional, **{key: coverage[key] for key in ("source_n", "matched_n", "binance_valid_n")}}


def representative_stop(stop_sim, trades):
    for row in trades.to_dict("records"):
        try:
            price = float(row["entry_price"])
            adverse = float(row["adverse_price_before_exit"])
            fees = [float(row.get(key, math.nan)) for key in ("entry_fee_pct", "exit_fee_pct")]
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(price) or price <= 0 or not math.isfinite(adverse):
            continue
        if (adverse / price - 1) * (1 if row["side"] == "short" else -1) <= .10 or not all(math.isfinite(x) for x in fees):
            continue
        expected = -(.30 + sum(fees) * 3 / 100) * float(row["amount"])
        actual = stop_sim([row])["stops"]["0.1"]
        assert actual["stopped_n"] == 1 and actual["uncertain_n"] == 0
        assert math.isclose(actual["pnl3"], expected, abs_tol=1e-9)
        return {"expected_pnl3": expected, "candidate_pnl3": actual["pnl3"]}
    raise ValueError("No actual qualifying stop with recorded fees in this simulation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline_blob")
    args = parser.parse_args()
    slot = datetime.fromisoformat(args.run_id)
    candidate = args.candidate.resolve()
    pinned = json.loads((ROOT / "results" / f"{slot.date().isoformat()}.json").read_bytes())["runs"][args.run_id]
    source = candidate.read_bytes()
    expected = baseline_statistics(pinned["loss_cases"])
    recorded_coverage = pinned["loss_cases"]["model_5x"]["account_match_coverage"]
    cache = ROOT / "results/.cache"
    window = json.loads((cache / "prediction-window.json").read_bytes())
    if window != [pinned["data_start"], pinned["data_end"]]:
        raise ValueError("The prediction cache does not match the pinned simulation window")
    latest = pd.Timestamp(pinned["data_end"])
    original, get_preds, load_dir = baseline.summarize_backtest, backtest.b14.get_preds, backtest.b2.load_dir
    prediction_file = cache / Path(backtest.b14.PRED_PKL).name
    checks = {}

    def pinned_candles(*args, **kwargs):
        return {key: frame.loc[frame.index <= latest] for key, frame in load_dir(*args, **kwargs).items()
                if not frame.empty and frame.index[0] <= latest}

    def pinned_predictions(*args, **kwargs):
        assert args[4].isoformat() == window[0] and args[5].isoformat() == window[1]
        with patch.object(backtest.b14, "PRED_PKL", str(prediction_file)):
            return get_preds(*args, reuse_cache=True, cache_only=True)

    def summaries(trades, preds, split, **kwargs):
        old = original(trades, preds, split, **kwargs)
        assert baseline_statistics(old) == expected
        spec = importlib.util.spec_from_file_location("isolated_loss_report_candidate", candidate)
        proposed = importlib.util.module_from_spec(spec)
        diagnostics = StringIO()
        with redirect_stdout(diagnostics), redirect_stderr(diagnostics):
            spec.loader.exec_module(proposed)
            proposed._self_check_mismatch()
            checks["synthetic_checks"] = synthetic_checks(proposed)
            new = proposed.summarize_backtest(trades, preds, split, **kwargs)
            checks["actual_individual_stop"] = representative_stop(proposed.stop_sim, trades)
        assert "mismatch self-check: 12/12 passed" in diagnostics.getvalue()
        replay, coverage = compare(old, new)
        for field in ("source_n", "binance_valid_n", "matched_n"):
            assert coverage[field] == recorded_coverage[field], field
        account_source = old["model_5x"]["account_match_coverage"].get("source", {})
        checks["account_snapshots"] = {"published_kst": recorded_coverage.get("source", {}).get("account_snapshot_kst"),
                                        "replayed_kst": account_source.get("account_snapshot_kst")}
        assert replay["n"] == expected["n"] == len(trades) and replay["funding_included"] is False
        assert sum(replay["held_source_counts"].values()) == sum(replay["cost_source_counts"].values()) == len(trades)
        for outcome in replay["stops"].values():
            assert outcome["uncertain_liq_n"] <= outcome["uncertain_n"] <= outcome["stopped_n"]
            assert not (replay["held_source_counts"]["missing"] and outcome["passes"])
        checks.update(actual_stop_sim=replay, actual_account_match_coverage=coverage, actual_trades_verified=len(trades))
        return old

    profile = pinned["server_profile"]
    with TemporaryDirectory(dir=candidate.parent) as temporary:
        target = Path(temporary) / "replayed.json"
        argv = ["binance_backtest16.py", "--months", str(pinned["months"]), "--result-json", str(target),
                "--require-prediction-cache", "--min-listing-days", str(profile["min_listing_days"]),
                "--atr-max", str(profile["atr_max"]), "--server-baseline-cut", str(profile["baseline_cut"]),
                "--entry-rule", pinned["entry_rule"], "--cuts", str(pinned["candidates"][0]["cut"]),
                "--p-up-max", str(pinned["p_up_max"]), "--take-profit-pct", str(pinned["take_profit_pct"])]
        with (patch.object(sys, "argv", argv), patch.object(backtest.b2, "load_dir", pinned_candles),
              patch.object(backtest.b14, "get_preds", pinned_predictions), patch.object(baseline, "summarize_backtest", summaries)):
            assert backtest.main() == 0
        result = json.loads(target.read_bytes())
    if "error" in result["loss_cases"]:
        raise ValueError(result["loss_cases"]["error"])
    for field in ("data_start", "data_end", "prediction_start", "prediction_end", "split", "p_up_max", "take_profit_pct"):
        assert result[field] == pinned[field], field
    assert checks["actual_trades_verified"] == expected["n"]
    assert candidate.read_bytes() == source
    text = source.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    script_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    candidate_hash = sha256(source).hexdigest()
    def emit(label, value):
        print(label, json.dumps(value, allow_nan=False))
    emit("verification_script_sha256", script_hash)
    emit("candidate_sha256", candidate_hash)
    emit("baseline_blob", args.baseline_blob)
    cases = checks["synthetic_checks"]
    emit("a_inputs", cases["a_inputs"])
    for level, outcome in cases["a_stop"].items():
        emit("a_stop", {"level": level, **outcome})
    for name in ("b", "c", "liq_nan", "empty"):
        emit(name, cases[name])
    emit("d", {"existing_output_identical": True, **expected})
    emit("e", checks["actual_stop_sim"])
    emit("f_real", {**checks["actual_account_match_coverage"], **checks["account_snapshots"]})
    print(json.dumps({"status": "actual_replay_passed", "run_id": args.run_id,
                      "verified_at_kst": datetime.now(timezone(timedelta(hours=9))).isoformat(),
                      "candidate_sha256": candidate_hash, "candidate_text_sha256": sha256(text.encode()).hexdigest(),
                      "verification_script_sha256": script_hash,
                      "baseline_statistics": expected, "existing_output_identical": True, "separate_isolated_import_passed": True,
                      "candidate_self_check_completed": True, "actual_anonymized_row_confirmed": True, "diagnostics": checks}, allow_nan=False))
    print("OK")


if __name__ == "__main__":
    main()
