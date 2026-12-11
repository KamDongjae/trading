"""Calibrate the chosen direction on earlier paid parent/model disagreements."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_expanded_pair_selection as paired
import score_entry_binance_candle_funded_extreme_direction_replay as extreme
import score_entry_binance_candle_funded_unrecorded_direction as gaps
from score_entry_context_calibration import fit_cells, offsets
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


SOURCE = paired.score
OUT = paired.OUT.with_stem("score_entry_binance_candle_funded_disagreement_calibration")
METHODS = ("raw", "pooled", "by_regime_side")
FRAME = [*paired.TOP.CLOCK, "cohort", "contract", "verdict", "probability", "original_side", "original_probability", "net_pct", "original_net_pct"]
IDENTITY = ["signal_at", "contract", "timestamp", "complete_at", "market_regime"]


def dated(rows):
    return SOURCE.STUDY.CALIBRATION.history.intervals(pd.DataFrame(rows))


def read_sources(settings):
    names = {"paired_2026": paired.OUT, "unrecorded_2026": gaps.OUT, "extremes_2025": extreme.OUT}
    reports, references = {}, {}
    for name, path in names.items():
        raw = path.read_bytes()
        report = json.loads(raw)
        if report["status"] != "settled" or any(report[key] != settings[key] for key in ("revision", *SOURCE.COSTS)):
            raise ValueError("All input reports must be fully paid using the same original clock and costs")
        reports[name] = report
        references[name + "_sha256"] = sha256(raw).hexdigest()
    paired_report, gap_report, early = (reports[name] for name in names)
    if (paired_report["sources"]["exact_label_model"] != gap_report["expanded_revision"]
            or early["cutoff_kst"] != SOURCE.REPLAY.BEFORE_2025.isoformat()
            or pd.Timestamp(early["fit"]["expanded"]["latest_exit_kst"]) >= SOURCE.REPLAY.BEFORE_2025):
        raise ValueError("The 2025 forecasts and 2026 scoring revision must preserve the frozen vintages")
    control, trial = (dated(paired_report["settled_choices"][key]).set_index("signal_at", drop=False).sort_index()
                      for key in ("original", "fixed_contract"))
    if not control[[*IDENTITY, "scope"]].equals(trial[[*IDENTITY, "scope"]]):
        raise ValueError("The paired controls must identify the identical contracts and dates")
    trial = trial.assign(original_side=control.verdict, original_probability=control.probability, original_net_pct=control.net_pct)
    held = pd.concat([trial[[*FRAME, "scope"]], dated(gap_report["settled_orders"])[FRAME].assign(scope="unrecorded_2026")], ignore_index=True)
    held = held.sort_values("timestamp")
    if (held.timestamp.shift(-1).lt(held.complete_at).any() or held.signal_at.lt(SOURCE.REPLAY.BEFORE_2026).any()
            or not np.isfinite(held[["probability", "original_probability", "net_pct", "original_net_pct"]]).all(axis=None)):
        raise ValueError("Every 2026 comparison must have disjoint clocks and exact same-contract returns")
    return dated(early["settled_positions"])[FRAME], held, references


def training_rows(before_2025, calibration, extremes):
    fitted = SOURCE.expansion.fit_label_model(before_2025, "funded_label")
    with threadpool_limits(limits=1):
        heads = fitted.predict_proba(calibration[SOURCE.expansion.FEATURES])
    rows = calibration.assign(original_side=calibration.verdict, original_probability=calibration.probability,
                              original_net_pct=calibration.net_pct)
    scored = SOURCE.AUDIT.revised(rows, heads)[FRAME]
    repeated = extremes.loc[extremes.signal_at.isin(scored.signal_at)]
    if len(repeated):
        reference = scored.set_index("signal_at").loc[repeated.signal_at]
        basis = ["contract", "verdict", "timestamp", "complete_at", "market_regime"]
        if (not repeated[basis].reset_index(drop=True).equals(reference[basis].reset_index(drop=True))
                or not np.allclose(repeated[["probability", "net_pct"]], reference[["probability", "net_pct"]], rtol=0., atol=1e-10)):
            raise ValueError("Reused earlier contracts must preserve their out-of-time expanded score")
    unique = pd.concat([scored, extremes.loc[~extremes.signal_at.isin(scored.signal_at)]], ignore_index=True).sort_values("timestamp")
    if (unique.signal_at.lt(SOURCE.REPLAY.BEFORE_2025).any() or unique.timestamp.shift(-1).lt(unique.complete_at).any()
            or not (unique.complete_at + SOURCE.REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(SOURCE.REPLAY.BEFORE_2026).all()):
        raise ValueError("The new score correction must use only disjoint settled 2025 outcomes")
    flips = unique.loc[unique.verdict.ne(unique.original_side)].assign(logged_net=lambda rows: rows.net_pct)
    return unique, flips


def methods(rows, pooled, cells):
    delta = pd.Series([cells[state][side]["shift"] for state, side in rows[["market_regime", "verdict"]].itertuples(index=False, name=None)],
                      index=rows.index, dtype=float)
    return {"raw": rows, "pooled": rows.assign(probability=expit(offsets(rows.probability) + pooled)),
            "by_regime_side": rows.assign(probability=expit(offsets(rows.probability) + delta))}


def run():
    settings, hashes, _, original, pool = SOURCE.study_data()
    earlier, calibration, _, fit = SOURCE.chronological_sets(original, pool)
    extremes, held, references = read_sources(settings)
    training, flips = training_rows(earlier, calibration, extremes)
    if len(flips) < SOURCE.REPLAY.MIN_CALIBRATION:
        raise ValueError("Use enough earlier verified disagreements to fit a conditional calibration")
    pooled, cells = fit_cells(flips)
    held = held.loc[held.verdict.ne(held.original_side)]
    observed = kst_now()
    results = {scope: {name: gaps.assess(scored, observed) for name, scored in methods(rows, pooled, cells).items()}
               for scope, rows in held.groupby("scope")}
    if set(results) != {"top_sides", "disjoint_archive", "unrecorded_2026"}:
        raise ValueError("All three frozen scopes need independent funded direction disagreements")
    passed = [name for name in METHODS if all(item[name]["changed_direction_admissions"]["passes_forward_validation"] for item in results.values())]
    states = {state: [name for name in METHODS if all(item[name]["changed_direction_by_regime"][state]["passes_forward_validation"]
                                                     for item in results.values())] for state in SOURCE.STATES}
    report = {**settings, "status": "settled", "observed_at_kst": observed.isoformat(), "sources": {**hashes, **references}, "fit": fit,
              "earlier_clocks": len(training), "earlier_disagreements": len(flips), "latest_calibration_exit_kst": flips.complete_at.max().isoformat(),
              "pooled_raw_score_cut": float(expit(logit(TARGET) - pooled)), "regime_side_cut": {state: cells[state] for state in SOURCE.STATES},
              "results": results, "passes_all_samples": passed, "passes_all_samples_by_regime": states,
              "protocol": "Fit the score correction only on direction disagreements priced in 2025, from a forecast model fitted before that year. "
                          "Use the frozen 2026 score with either one shared log-odds correction or a regularized correction by market regime and direction. "
                          "Compare the corrected 55-point threshold with the raw threshold and the original direction on exactly the same paid clocks."}
    write_json(OUT, report)
    print("Earlier disagreements and repeated qualifying corrections", len(flips), passed, states, flush=True)


if __name__ == "__main__":
    run()
