"""Compare model agreement and chronological candle-score choices by market context."""
import argparse
import json

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as forward
import score_entry_binance_candle_score_stability as stability
import score_entry_binance_candle_setups as study
import score_entry_binance_candle_vintages as vintages
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_agreement.json"
POLICIES = ("agreement", "original", "extended", "mean", "union")
LOOKBACKS = (6, 18)


def add_combinations(scored, second):
    result = scored.rename(columns={"probability": "original"}).copy()
    result["extended"] = second.reindex(result.index)
    assert result.extended.notna().all()
    result["agreement"] = result[["original", "extended"]].min(axis=1)
    result["mean"] = result[["original", "extended"]].mean(axis=1)
    result["union"] = result[["original", "extended"]].max(axis=1)
    return result


def accepted(rows, mode):
    selected = rows.loc[rows[mode].ge(TARGET)]
    return selected.assign(probability=selected[mode])


def supported(rows):
    months = rows.block_start.unique()
    if len(rows) < MIN_CALIBRATION or len(months) < 2 or not target_hit(rows.net_pct):
        return None
    one = study.holdout.disjoint(rows)
    if len(one) < MIN_CALIBRATION or not target_hit(one.net_pct):
        return None
    omissions = [rows.loc[rows.block_start.ne(month)] for month in months]
    if not all(target_hit(omit.net_pct) and target_hit(study.holdout.disjoint(omit).net_pct) for omit in omissions):
        return None
    return {"n": len(rows), "one_position_n": len(one), "sum_net_pct": float(rows.net_pct.sum()),
            "one_position_net_pct": float(one.net_pct.sum()),
            "minimum_net_excluding_month_pct": min(float(omit.net_pct.sum()) for omit in omissions)}


def choose(history):
    reference = accepted(history, "agreement")
    eligible = []
    for mode in POLICIES:
        rows = accepted(history, mode)
        proof = supported(rows)
        if proof is None:
            continue
        change = rows.loc[~rows.index.isin(reference.index)]
        if mode != "agreement":
            # Require evidence from entries added outside agreement.
            if len(study.holdout.disjoint(change)) < MIN_CALIBRATION or not target_hit(change.net_pct):
                continue
            if len(change.block_start.unique()) < 2:
                continue
            replaced = reference.loc[~reference.index.isin(rows.index)]
            raw_gain = float(change.net_pct.sum() - replaced.net_pct.sum())
            slot_gain = proof["one_position_net_pct"] - float(study.holdout.disjoint(reference).net_pct.sum())
            if raw_gain <= 0 or slot_gain <= 0:
                continue
            proof = {**proof, "added": observed_target(change.net_pct), "removed": observed_target(replaced.net_pct),
                     "gain_versus_agreement_pct": raw_gain, "one_position_gain_versus_agreement_pct": slot_gain}
        eligible.append(((proof["minimum_net_excluding_month_pct"], proof["one_position_n"]), mode, proof))
    if not eligible:
        return None
    _, mode, proof = max(eligible, key=lambda item: item[0])
    return {"mode": mode, **proof}


def walk(scores, months):
    holdout = scores.loc[scores.timestamp.ge(study.HOLDOUT_START)]
    periods = holdout.timestamp.dt.to_period("M").dt.start_time
    verified, fallback, timeline = [], [], []
    for started, current in holdout.groupby(periods, sort=True):
        earlier = scores.loc[scores.complete_at.lt(started) & scores.timestamp.ge(started - pd.DateOffset(months=months))]
        assert earlier.timestamp.lt(started).all()
        cells = dict(tuple(earlier.groupby(study.CONTEXT, observed=True)))
        decisions = {}
        for key, offered in current.groupby(study.CONTEXT, observed=True):
            picked = choose(cells.get(key, earlier.iloc[:0]))
            if picked is None:
                fallback.append(accepted(offered, "agreement"))
                continue
            decisions["/".join(key)] = picked
            result = accepted(offered, picked["mode"])
            verified.append(result)
            fallback.append(result)
        timeline.append({"period_kst": started.isoformat(), "latest_outcome_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                         "specified_routes": decisions})
    empty = holdout.iloc[:0].assign(probability=pd.Series(dtype=float))
    return {"evidence_only": stability.concentration(pd.concat(verified) if verified else empty),
            "with_agreement_fallback": stability.concentration(pd.concat(fallback) if fallback else empty), "decisions": timeline}


def annual_report(scores):
    a = scores.original.ge(TARGET)
    b = scores.extended.ge(TARGET)
    distributions = {"both": scores.loc[a & b], "original_only": scores.loc[a & ~b],
                     "extended_only": scores.loc[b & ~a]}
    original = accepted(scores, "original")
    portfolios = {mode: stability.concentration(accepted(scores, mode)) for mode in POLICIES}
    for mode, report in portfolios.items():
        new = accepted(scores, mode)
        before = study.holdout.disjoint(original)
        after = study.holdout.disjoint(new)
        groups = sorted(scores.block_start.unique())
        report["omission_delta_vs_original"] = {month.isoformat(): {
            "raw_pct": float(new.loc[new.block_start.ne(month), "net_pct"].sum()
                             - original.loc[original.block_start.ne(month), "net_pct"].sum()),
            "one_position_pct": float(study.holdout.disjoint(new.loc[new.block_start.ne(month)]).net_pct.sum()
                                      - study.holdout.disjoint(original.loc[original.block_start.ne(month)]).net_pct.sum())}
            for month in groups}
        report["selected_one_position_overlap"] = len(before.index.intersection(after.index))
    return {"fixed": portfolios, "disagreement": {key: {"all": observed_target(rows.net_pct),
                  "by_cell": {"/".join(cell): observed_target(sample.net_pct) for cell, sample in rows.groupby(study.CONTEXT, observed=True)}}
                for key, rows in distributions.items()},
            "rank_order": {mode: score_win_order(scores, mode, (*study.CONTEXT, "block_start")) for mode in POLICIES}}


def register():
    report = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
    original = joblib.load(forward.BUNDLE)["report"]
    extended = joblib.load(forward.EXTENDED_BUNDLE)["report"]
    revisions = [original["revision"], extended["revision"]]
    recipe = forward.signal_recipe()
    if report["fixed_revisions"] != revisions or any(b["signal_recipe"] != recipe or b["threshold"] != TARGET
                                                    for b in (original, extended)):
        raise ValueError("The agreement trial must match the two archived score comparisons")
    findings = {year: {"all": flags["fixed"]["agreement"]["all"],
                       "one_position": flags["fixed"]["agreement"]["one_position"]}
                for year, flags in report["annual"].items()}
    plan = {"registered_at_kst": kst_now().isoformat(), "original_revision": revisions[0], "extended_revision": revisions[1],
            "rule": "both_scores_at_fixed_cut", "threshold": TARGET, "status": "comparison_only", "archive": findings}
    saved = forward.save_once(forward.AGREEMENT_PLAN, plan)
    if (saved["original_revision"], saved["extended_revision"], saved["threshold"]) != (*revisions, TARGET):
        raise ValueError("An agreement trial has already been registered for other scores")
    report["forward_registration"] = saved
    write_json(OUTPUT, report)
    print("Agreement comparison registered", saved["registered_at_kst"], flush=True)


def yearly_refits():
    report = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
    results = {}
    with threadpool_limits(limits=4):
        rows = pd.concat([vintages.load_earlier(), study.load_panel()], ignore_index=True)
        for year in (2024, 2025, 2026):
            cutoff = pd.Timestamp(f"{year}-01-01")
            test = rows.loc[rows.timestamp.dt.year.eq(year)]
            training = rows.loc[rows.complete_at.lt(cutoff)]
            assert training.timestamp.lt(cutoff).all()
            models, meta = study.fit_models(training)
            recent = training.loc[training.timestamp.ge(cutoff - pd.DateOffset(years=2))]
            second, recent_meta = study.fit_models(recent)
            forecasts = add_combinations(study.score(test, models), study.score(test, second).probability)
            annual = annual_report(forecasts)
            if year == 2025:
                for rebuilt, reference in (("original", "extended"), ("extended", "original"), ("agreement", "agreement")):
                    if annual["fixed"][rebuilt]["all"] != report["annual"]["2025"]["fixed"][reference]["all"]:
                        raise ValueError("The 2025 temporal refit did not reproduce its matching frozen model")
            results[str(year)] = {"training_end_exclusive_kst": cutoff.isoformat(), "expanding_training": meta,
                                  "two_year_training": recent_meta, **annual}
            print(year, {key: (v["all"]["n"], v["all"]["wins"], round(v["all"]["sum_net_pct"], 2))
                         for key, v in annual["fixed"].items()}, flush=True)
    report["yearly_refit_stress"] = {"protocol": "The original column is an expanding annual fit and the extended column is an annual fit on the previous two years. Both use outcomes closed before the test year. Fixed agreement always requires both 55 percent scores.",
                                     "years": results}
    write_json(OUTPUT, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true", help="Freeze the agreement rule for separate forward measurement")
    mode.add_argument("--yearly-refits", action="store_true", help="Compare time-ordered annual score refits on earlier archives")
    args = parser.parse_args()
    if args.register:
        return register()
    if args.yearly_refits:
        return yearly_refits()
    base = joblib.load(forward.BUNDLE)
    extended = joblib.load(forward.EXTENDED_BUNDLE)
    metadata = [b["report"] for b in (base, extended)]
    if any(m["signal_recipe"] != forward.signal_recipe() for m in metadata):
        raise ValueError("Both variants must use the frozen candle signal definition")
    with threadpool_limits(limits=4):
        archive = study.load_panel()
        held_out = archive.loc[archive.timestamp.ge(study.TRAIN_END)]
        original = study.score(held_out, base["models"])
        second = study.score(held_out, extended["models"])
        combined = add_combinations(original, second.probability)
        annual = {str(year): annual_report(rows) for year, rows in combined.groupby(combined.timestamp.dt.year)}
        for mode, known in zip(("original", "extended"), metadata):
            for year, view in annual.items():
                if view["fixed"][mode]["all"] != known["validation"][year]["all"]:
                    raise ValueError(f"The archived {mode} result for {year} differs from its registered comparison")
        adaptive = {str(months): walk(combined, months) for months in LOOKBACKS}
    write_json(OUTPUT, {"stage": "retrospective_walk_forward_research", "fixed_revisions": [m["revision"] for m in metadata],
                        "fee_per_side": study.archive.FEE, "slippage_per_side": study.archive.SLIP,
                        "target_win_rate": TARGET, "annual": annual, "adaptive_2026_by_lookback_months": adaptive,
                        "protocol": "Re-score the same archived candle signals with both frozen classifiers and unchanged 4h fills/costs. Compare the fixed 55% cut on each score, their minimum, average and maximum. For each month, setup/side/state, independently evaluate only already settled predictions from the past six or eighteen months. A switch from agreement needs enough nonoverlapping added trades, 55% and profit in those additions, positive raw and single-position gain, and stable aggregate results omitting each earlier month. The two adaptive arms differ by whether they fall back to model agreement when local support is absent. No live or forward decision was changed."})
    for year, view in annual.items():
        print(year, {key: (s["all"]["n"], s["all"]["wins"], round(s["all"]["sum_net_pct"], 2),
                          s["one_position"]["n"], round(s["one_position"]["sum_net_pct"], 2))
                     for key, s in view["fixed"].items()}, flush=True)
    for months, view in adaptive.items():
        print(months, {key: (s["all"]["n"], s["all"]["wins"], round(s["all"]["sum_net_pct"], 2))
                       for key, s in view.items() if key != "decisions"}, flush=True)


if __name__ == "__main__":
    main()
