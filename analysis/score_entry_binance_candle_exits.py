"""Compare early exits on the same frozen Binance candle entries and costs."""
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_agreement as agreement
import score_entry_binance_candle_forward as forward
import score_entry_binance_candle_setups as study
from score_entry_binance_hourly_exit_paths import price_paths, simulate
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_exits.json"
BASE = "fixed_4h"
EXPANDED = "context_top_half_percent"
TAKES = (2, 3, 4, 5, 6, 8, 10)
STOPS = (2, 3, 5, 8)
POLICIES = {BASE: (None, None), **{f"take_{pct}": (pct, None) for pct in TAKES},
            **{f"stop_{pct}": (None, pct) for pct in STOPS},
            **{f"take_{take}_stop_{stop}": (take, stop) for take in (3, 5, 6, 10) for stop in STOPS}}


def get_entries():
    bundles = [joblib.load(path) for path in (forward.BUNDLE, forward.EXTENDED_BUNDLE)]
    meta = [bundle["report"] for bundle in bundles]
    recipe = forward.signal_recipe()
    if any(item["signal_recipe"] != recipe or item["threshold"] != TARGET for item in meta):
        raise ValueError("Frozen models do not match the candle entry or 55% score cut")
    revisions = [item["revision"] for item in meta]
    reference = json.loads(agreement.OUTPUT.read_text(encoding="utf-8-sig"))
    if revisions != reference["fixed_revisions"]:
        raise ValueError("Frozen models differ from the previously checked comparison")

    with threadpool_limits(limits=4):
        rows = study.load_panel()
        rows = rows.loc[rows.timestamp.ge(study.TRAIN_END)]
        first, second = [study.score(rows, bundle["models"]) for bundle in bundles]
    scored = agreement.add_combinations(first, second.probability)
    prior = scored.loc[scored.complete_at.lt(study.HOLDOUT_START)]
    cuts = prior.groupby(study.CONTEXT, observed=True).agreement.quantile(.995)
    eligible = scored.join(cuts.rename("context_cut"), on=study.CONTEXT, validate="many_to_one")
    broader = eligible.loc[eligible.agreement.ge(eligible.context_cut)]
    entries = {mode: agreement.accepted(scored, mode) for mode in ("original", "extended", "agreement")}
    entries[EXPANDED] = broader.assign(probability=broader.agreement)

    for mode in ("original", "extended", "agreement"):
        for year, sample in entries[mode].groupby(entries[mode].timestamp.dt.year):
            if observed_target(sample.net_pct) != reference["annual"][str(year)]["fixed"][mode]["all"]:
                raise ValueError(f"The {mode} score did not reproduce the earlier {year} entries")
    return entries, revisions, {"/".join(cell): float(cut) for cell, cut in cuts.items()}


def pair_metrics(baseline, trial):
    if not baseline.index.equals(trial.index):
        raise ValueError("Exit comparisons must share the same entry rows in the same order")
    before = baseline.net_pct
    after = trial.net_pct
    gain = after - before
    by_month = gain.groupby(baseline.block_start).sum()
    without_month = {m.date().isoformat(): float(gain.sum() - value) for m, value in by_month.items()}
    wins = int(after.gt(0).sum())
    return {**observed_target(after), "losses": int(after.lt(0).sum()),
            "losses_avoided_net": int(before.lt(0).sum()) - int(after.lt(0).sum()),
            "additional_wins": wins - int(before.gt(0).sum()), "delta_net_pct": float(gain.sum()),
            "without_best_trade_net_pct": float(after.drop(after.idxmax()).sum()) if len(trial) else None,
            "delta_without_largest_improvement_pct": float(gain.sum() - gain.max()) if len(gain) else None,
            "delta_net_pct_omitting_each_entry_month": without_month,
            "worst_month_omission_delta_pct": min(without_month.values(), default=None)}


def compare(entries, paths):
    usable = entries.loc[entries.index.isin(paths)].copy()
    usable["fill_price"] = [paths[key][0, 0] for key in usable.index]
    baseline = simulate(usable, paths, None, None)
    if not np.allclose(baseline.net_pct, usable.net_pct, atol=1e-12, rtol=0):
        raise ValueError("The unchanged four-hour exit did not reproduce the entry archive returns")
    if not baseline.complete_at.equals(usable.complete_at):
        raise ValueError("The unchanged four-hour exit did not reproduce the entry archive timing")
    # Reserve the same four-hour capital slot for all policies so exits cannot change entry selection.
    slot = study.holdout.disjoint(baseline).index
    policies = {}
    for name, (take, stop) in POLICIES.items():
        trial = simulate(usable, paths, take, stop)
        ambiguous = trial.loc[trial.both_in_one_bar]
        alternate_net = trial.net_pct.copy()
        if len(ambiguous):
            alternate_net.loc[ambiguous.index] = simulate(usable.loc[ambiguous.index], paths, take, stop, take_first=True).net_pct
        policies[name] = {"all": pair_metrics(baseline, trial),
                          "fixed_slot": pair_metrics(baseline.loc[slot], trial.loc[slot]),
                          "exit_reasons": trial.exit_reason.value_counts().to_dict(),
                          "both_barriers_same_hour": len(ambiguous),
                          "take_first_sensitivity": {"all": observed_target(alternate_net),
                                                     "fixed_slot": observed_target(alternate_net.loc[slot])}}
    return {"entered": len(entries), "complete_ohlc": len(usable), "instruments": int(usable.ticker.nunique()),
            "policies": policies}


def passes(policy):
    for arm in ("all", "fixed_slot"):
        view = policy[arm]
        omissions = view["delta_net_pct_omitting_each_entry_month"]
        if (view["n"] < MIN_CALIBRATION or not view["meets_55_and_positive_net_in_this_sample"]
                or view["delta_net_pct"] <= 0 or len(omissions) < 2 or min(omissions.values()) <= 0
                or view["delta_without_largest_improvement_pct"] <= 0):
            return False
    return True


def frozen_exit(annual):
    history = annual["2025"]["policies"]
    candidates = [name for name, view in history.items() if name != BASE and passes(view)]
    selected = max(candidates, key=lambda name: history[name]["fixed_slot"]["worst_month_omission_delta_pct"], default=BASE)
    protected = annual["2026"]["policies"][selected]
    return {"policy_selected_on_2025_only": selected, "qualified_2025": candidates,
            "independently_confirmed_2026": selected != BASE and passes(protected),
            "fixed_slot_2026": protected["fixed_slot"]}


def later_open_control(entries):
    fixed = pd.concat([rows for name, rows in entries.items() if name != EXPANDED])
    unique = fixed.drop_duplicates(subset=["ticker", "timestamp"]).copy()
    hour = pd.Timedelta(hours=1)
    unique["timestamp"] += hour
    paths = price_paths(int(unique.timestamp.dt.year.max()), unique)
    candles = {(unique.at[key, "ticker"], unique.at[key, "timestamp"]): path for key, path in paths.items()}
    result = {}
    for name, rows in entries.items():
        if name == EXPANDED:
            continue
        annual = {}
        for year, group in rows.groupby(rows.timestamp.dt.year):
            by_entry = {key: candles[(row.ticker, row.timestamp + hour)] for key, row in group.iterrows()
                        if (row.ticker, row.timestamp + hour) in candles
                        and row.complete_at + hour < pd.Timestamp(f"{year + 1}-01-01")}
            before = group.loc[group.index.isin(by_entry)]
            shifted = before.assign(timestamp=before.timestamp + hour,
                                    fill_price=[by_entry[key][0, 0] for key in before.index])
            after = simulate(shifted, by_entry, None, None)
            slot = study.holdout.disjoint(before).index
            if not slot.equals(study.holdout.disjoint(after).index):
                raise ValueError("Shifting all fills by one hour should retain the same single-position entries")
            annual[str(year)] = {"matched_entries": len(before), "unmatched_entries": len(group) - len(before),
                                 "original_open": observed_target(before.net_pct), "later_open": pair_metrics(before, after),
                                 "original_open_fixed_slot": observed_target(before.loc[slot, "net_pct"]),
                                 "later_open_fixed_slot": pair_metrics(before.loc[slot], after.loc[slot])}
        result[name] = annual
    return {"protocol": "Replay the same frozen 55% admissions with a one-hour delay to the entry timestamp and four hours held from that later fill. The delayed historical cohort assumes a score could have been recorded in the signal hour and does not claim historical publication. Require full OHLC and both exits inside the entry year.",
            "years_by_score": result}


def main():
    entries, revisions, cuts = get_entries()
    unique = pd.concat(entries.values()).drop_duplicates(subset=["ticker", "timestamp"])
    paths_by_candle = price_paths(int(unique.timestamp.dt.year.max()), unique)
    covered = {(unique.at[key, "ticker"], unique.at[key, "timestamp"]): path for key, path in paths_by_candle.items()}
    print("Checked underlying four-hour OHLC paths", len(covered), "of", len(unique), flush=True)
    results = {}
    for name, rows in entries.items():
        paths = {key: covered[(r.ticker, r.timestamp)] for key, r in rows.iterrows() if (r.ticker, r.timestamp) in covered}
        annual = {str(year): compare(sample, paths) for year, sample in rows.groupby(rows.timestamp.dt.year)}
        results[name] = {"annual": annual, "frozen_exit": frozen_exit(annual)}
        for year, view in annual.items():
            print(name, year, view["complete_ohlc"], {rule: (v["all"]["wins"], round(v["all"]["sum_net_pct"], 2))
                  for rule, v in view["policies"].items() if rule in (BASE, "take_5", "take_6", "stop_5")}, flush=True)
    write_json(OUTPUT, {"stage": "archived_exit_comparison", "fixed_revisions": revisions,
                        "fee_per_side": study.archive.FEE, "slippage_per_side": study.archive.SLIP, "target_win_rate": TARGET,
                        "minimum_calibration_trades": MIN_CALIBRATION, "gross_underlying_grid_pct": POLICIES,
                        "expanded_cuts_from_2025": cuts, "results": results, "later_open_control": later_open_control(entries),
                        "protocol": "Compare the same next-open trades and fixed round-trip costs across exit policies. All units are unlevered. Use one-hour OHLC within four hours. Worsen stop gaps to the observed open and cap take gaps at the requested target. For intrabar double touches, report stop-first with a take-first sensitivity. The single-position arm reserves identical four-hour slots under every exit policy. In the broader sensitivity cohort, use the 2025 99.5th percentile of the lower model score within setup, direction and market regime, then apply those thresholds unchanged to 2026. Choose an exit from 2025 only when both arms reach 55% and positive total, with positive paired gains after dropping any entry month or the single biggest paired improvement, two or more entry months, and the existing minimum sample size. Apply the resulting rule unchanged in the 2026 holdout. Other 2026 grid values are descriptive. This is research using archived prices and excludes exchange funding and live execution."})


if __name__ == "__main__":
    main()
