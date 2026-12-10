"""Train candle scores for four hours starting at the first open after publication."""
import hashlib
import inspect
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as forward
import score_entry_binance_candle_score_stability as stability
import score_entry_binance_candle_setups as study
import score_entry_binance_candle_vintages as vintages
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_delayed.json"
CACHE = study.archive.CACHE / "binance_candle_delayed_labels_4h.joblib"
HOUR = pd.Timedelta(hours=1)
LOOKBACK_MONTHS = 12
REGIMES = tuple(state for state in STATES if state != "unknown")
MONOTONE_FEATURES = ["signal_strength", "atr_pct", "volume_ratio", "market_strength", "ema_breadth",
                     *(f"state_{state}" for state in REGIMES)]


def quote_windows(bars, signals):
    stamp = signals.to_numpy(dtype="datetime64[ns]")[:, None]
    times = pd.DatetimeIndex((stamp + np.arange(5, dtype="timedelta64[h]")).ravel())
    values = bars.reindex(times)[["open", "close", "volume"]].to_numpy(dtype=float).reshape(-1, 5, 3)
    valid = (np.isfinite(values) & (values > 0)).all(axis=2)
    return pd.DataFrame({"entry_0": values[:, 0, 0], "exit_0": values[:, 3, 1],
                         "entry_1": values[:, 1, 0], "exit_1": values[:, 4, 1],
                         "both_windows_complete": valid.all(axis=1)}, index=signals.index)


def attach_delayed_outcomes(rows):
    years = rows.timestamp.dt.year
    vintage = years.where(years.lt(2024), years.max())
    parts = []
    for (ticker, through_year), group in rows.groupby([rows.ticker, vintage], sort=False):
        bars = study.archive.history(int(through_year), ticker)
        parts.append(quote_windows(bars, group.timestamp))
    windows = pd.concat(parts).reindex(rows.index)
    _, original = study.archive.entry_returns(rows.verdict, windows.entry_0, windows.exit_0)
    gross, delayed = study.archive.entry_returns(rows.verdict, windows.entry_1, windows.exit_1)
    same_year = (rows.complete_at + HOUR).lt(pd.to_datetime((years + 1).astype(str), format="%Y"))
    matched = pd.Series(np.isclose(original, rows.net_pct, rtol=0, atol=1e-10), index=rows.index)
    valid = same_year & windows.both_windows_complete & matched
    days = []
    for year, index in rows.groupby(years, sort=True).groups.items():
        sample = windows.loc[index]
        available = same_year.loc[index] & sample.both_windows_complete
        mismatches = int((available & ~matched.loc[index]).sum())
        if mismatches:
            raise ValueError(f"{year} has {mismatches} price windows inconsistent with the original four-hour labels")
        days.append({"year": int(year), "candidates": len(index), "both_windows_complete": int(valid.loc[index].sum()),
                     "excluded_at_year_boundary": int((~same_year.loc[index]).sum()),
                     "excluded_for_incomplete_windows": int((same_year.loc[index] & ~sample.both_windows_complete).sum())})
    accepted = rows.loc[valid]
    result = accepted.assign(signal_at=accepted.timestamp, timestamp=accepted.timestamp + HOUR,
                             complete_at=accepted.complete_at + HOUR, original_net_pct=accepted.net_pct,
                             gross_pct=gross.loc[valid], net_pct=delayed.loc[valid])
    return result, days


def load_labeled_archive():
    code = inspect.getsource(quote_windows) + inspect.getsource(attach_delayed_outcomes)
    snapshots = []
    for path, rebuild in ((vintages.EARLIER_CACHE, vintages.load_earlier), (study.CACHE, study.load_panel)):
        # Replay the existing candidate snapshot while the collector appends to current price files.
        snapshots.append(joblib.load(path)["rows"] if path.is_file() else rebuild())
    raw = pd.concat(snapshots, ignore_index=True)
    candidate_fingerprint = joblib.hash(raw)
    recipe = hashlib.sha256(code.encode()).hexdigest()
    identity = joblib.hash((candidate_fingerprint, study.cache_key(), recipe))
    if CACHE.is_file():
        saved = joblib.load(CACHE)
        if saved["identity"] == identity:
            print("Using matched, cached opening and delayed four-hour labels", flush=True)
            return saved["rows"], saved["coverage"], candidate_fingerprint
    rows, coverage = attach_delayed_outcomes(raw)
    print("Delayed outcomes", coverage, flush=True)
    current = joblib.hash((candidate_fingerprint, study.cache_key(), recipe))
    if current == identity:
        temp = CACHE.with_name(f"{CACHE.name}.{os.getpid()}.tmp")
        joblib.dump({"identity": identity, "rows": rows, "coverage": coverage}, temp, compress=3)
        temp.replace(CACHE)
    return rows, coverage, candidate_fingerprint


def monotone_scores(training, offers):
    scored = offers.assign(probability=np.nan)
    for key, group in training.groupby(study.CONTEXT[:2], sort=False, observed=True):
        weight = weighted_windows(group)
        model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=150,
                                               learning_rate=.06, l2_regularization=5, early_stopping=False,
                                               monotonic_cst={"signal_strength": 1}, random_state=0)
        model.fit(group[MONOTONE_FEATURES], group.net_pct.gt(0), sample_weight=weight / weight.mean())
        selected = offers.loc[offers.setup.eq(key[0]) & offers.verdict.eq(key[1]), MONOTONE_FEATURES]
        high = selected.assign(signal_strength=selected.signal_strength + 1.)
        base = model.predict_proba(selected)[:, 1]
        if (model.predict_proba(high)[:, 1] < base - 1e-12).any():
            raise ValueError(f"The score decreased with stronger signals in {key}")
        scored.loc[selected.index, "probability"] = base
    if scored.probability.isna().any():
        raise ValueError("A setup and direction is missing its trained score")
    return scored


def rules_from(history):
    return {key: rule for key, sample in history.groupby(study.CONTEXT, observed=True) if (rule := stability.pick_tail(sample))}


def apply_rules(rows, rules):
    keys = rows[study.CONTEXT].itertuples(index=False, name=None)
    return study.use(rows, {key: rules.get(key) for key in set(keys)})


def monthly_test(scored):
    holdout = scored.loc[scored.signal_at.ge(study.HOLDOUT_START)]
    periods = holdout.signal_at.dt.to_period("M").dt.start_time
    pieces, logs = [], []
    for started, offered in holdout.groupby(periods, sort=True):
        older = scored.loc[scored.complete_at.lt(started) & scored.signal_at.ge(started - pd.DateOffset(months=LOOKBACK_MONTHS))]
        if not older.signal_at.lt(started).all():
            raise ValueError("The cut was trained on signals from its own evaluation period")
        cuts = rules_from(older)
        admitted = apply_rules(offered, cuts)
        pieces.append(admitted)
        logs.append({"month_kst": started.isoformat(), "qualified_cuts": {"/".join(cell): cut for cell, cut in cuts.items()},
                     "past_closed_rows": len(older), "last_known_outcome_kst": older.complete_at.max().isoformat() if len(older) else None,
                     "accepted": len(admitted)})
    return (pd.concat(pieces) if pieces else holdout.iloc[:0]), logs


def sample_report(rows):
    overall = stability.paired_performance(rows)
    omissions = {month.date().isoformat(): stability.paired_performance(rows.loc[rows.block_start.ne(month)])
                 for month in sorted(rows.block_start.unique())}
    qualifies = (overall["one_position"]["n"] >= MIN_CALIBRATION and len(omissions) >= 2
                 and all(part["meets_55_and_positive_net_in_this_sample"] for part in overall.values())
                 and all(part["meets_55_and_positive_net_in_this_sample"] for pair in omissions.values() for part in pair.values()))
    slots = study.holdout.disjoint(rows)
    return {**overall, "qualified_in_window": bool(qualifies), "omitting_each_signal_month": omissions,
            "without_largest_trade": stability.paired_performance(rows.drop(index=rows.net_pct.idxmax())) if len(rows) else None,
            "by_regime": {state: {"all": observed_target(rows.loc[rows.market_regime.eq(state), "net_pct"]),
                                  "allocated_slot": observed_target(slots.loc[slots.market_regime.eq(state), "net_pct"])}
                          for state in REGIMES},
            "by_setup_direction_regime": {"/".join(key): stability.paired_performance(sample)
                                          for key, sample in rows.groupby(study.CONTEXT, observed=True)}}


def rank_report(rows):
    context = (*study.CONTEXT, "block_start")
    by_group = []
    for _, sample in rows.groupby(list(context), observed=True):
        if sample.signal_strength.nunique() >= 2 and sample.probability.nunique() >= 2:
            by_group.append((len(sample), sample.probability.corr(sample.signal_strength, method="spearman")))
    weight, correlation = zip(*by_group) if by_group else ((), ())
    strength_alignment = float(np.average(correlation, weights=weight)) if by_group else None
    return {"observed_all_signals": observed_target(rows.net_pct), "score_against_raw_strength_spearman": strength_alignment,
            "strength_comparison_rows": int(sum(weight)), "brier": float(np.mean((rows.probability - rows.net_pct.gt(0)) ** 2)),
            "winner_ranking": {field: score_win_order(rows, field, context) for field in ("probability", "signal_strength")},
            "winner_ranking_by_regime": {state: {field: score_win_order(group, field, context) for field in ("probability", "signal_strength")}
                                         for state, group in rows.groupby("market_regime", observed=True)}}


def audit_score(scored):
    past = scored.loc[scored.complete_at.lt(study.HOLDOUT_START)]
    current = scored.loc[scored.signal_at.ge(study.HOLDOUT_START)]
    frozen = rules_from(past)
    adaptive, logs = monthly_test(scored)
    annual = {str(year): {"ranking": rank_report(rows), "fixed_55": sample_report(rows.loc[rows.probability.ge(TARGET)]),
                         "fixed_context_cuts": sample_report(apply_rules(rows, frozen)),
                         "fixed_55_used_signal_epochs": int(rows.loc[rows.probability.ge(TARGET), "signal_at"].nunique())}
              for year, rows in ((2025, past), (2026, current))}
    return {"annual": annual, "frozen_context_cuts_from_2025": {"/".join(cell): rule for cell, rule in frozen.items()},
            "monthly_context_cuts": {"lookback_months": LOOKBACK_MONTHS, "result_2026": sample_report(adaptive), "decisions": logs}}


def select_on_past(experiments):
    candidates = []
    for name, data in experiments.items():
        for policy in ("fixed_55", "fixed_context_cuts"):
            past = data["annual"]["2025"][policy]
            if past["qualified_in_window"]:
                risk = min(month["one_position"]["sum_net_pct"] for month in past["omitting_each_signal_month"].values())
                candidates.append((risk, past["one_position"]["n"], name, policy))
    if not candidates:
        return {"model": None, "policy": None, "qualified_2025_count": 0, "independently_confirmed_2026": False}
    _, _, model, policy = max(candidates)
    return {"model": model, "policy": policy, "qualified_2025_count": len(candidates),
            "independently_confirmed_2026": experiments[model]["annual"]["2026"][policy]["qualified_in_window"]}


def verify_previous_delayed_control(parts):
    from score_entry_binance_candle_exits import OUTPUT as EXIT_REPORT

    earlier = json.loads(EXIT_REPORT.read_text(encoding="utf-8-sig"))
    control = earlier["later_open_control"]["years_by_score"]
    for reference, scored in zip(("original", "extended"), (rows for _, rows in parts[:2])):
        selected = scored.loc[scored.probability.ge(TARGET)]
        for year, expected in control[reference].items():
            actual = observed_target(selected.loc[selected.signal_at.dt.year.eq(int(year)), "net_pct"])
            if (actual["n"], actual["wins"]) != (expected["later_open"]["n"], expected["later_open"]["wins"]) or not np.isclose(
                    actual["sum_net_pct"], expected["later_open"]["sum_net_pct"], rtol=0, atol=1e-10):
                raise ValueError(f"The previous delayed-opening {reference} result did not reproduce for {year}")


def main():
    candles, coverage, fingerprint = load_labeled_archive()
    training = candles.loc[candles.complete_at.lt(study.TRAIN_END)]
    offers = candles.loc[candles.signal_at.ge(study.TRAIN_END)]
    baseline = joblib.load(forward.BUNDLE)
    extended = joblib.load(forward.EXTENDED_BUNDLE)
    if any(bundle["report"]["signal_recipe"] != forward.signal_recipe() for bundle in (baseline, extended)):
        raise ValueError("The score comparisons must share the frozen candle signal inputs")
    with threadpool_limits(limits=4):
        original_models, _ = study.fit_models(training.assign(net_pct=training.original_net_pct))
        delayed_models, training_info = study.fit_models(training)
        parts = (
            ("frozen_original", study.score(offers, baseline["models"])),
            ("frozen_extended", study.score(offers, extended["models"])),
            ("original_target_matched_logistic", study.score(offers, original_models)),
            ("delayed_target_logistic", study.score(offers, delayed_models)),
            ("delayed_strength_monotone_tree", monotone_scores(training, offers)),
        )
    verify_previous_delayed_control(parts)
    experiments = {}
    for name, scored in parts:
        audited = audit_score(scored)
        experiments[name] = audited
        for year, data in audited["annual"].items():
            print(name, year, {policy: (info["all"]["n"], info["all"]["wins"], round(info["all"]["sum_net_pct"], 2))
                              for policy, info in data.items() if policy in ("fixed_55", "fixed_context_cuts")},
                  "ranking", round(data["ranking"]["winner_ranking"]["probability"]["winning_score_higher_pct"], 2), flush=True)
    write_json(OUTPUT, {"stage": "retrospective_execution_aligned_validation", "coverage": coverage,
                        "candidate_snapshot_fingerprint": fingerprint,
                        "training": training_info, "training_ended_before_kst": study.TRAIN_END.isoformat(),
                        "holdout_started_kst": study.HOLDOUT_START.isoformat(), "fee_per_side": study.archive.FEE,
                        "slippage_per_side": study.archive.SLIP, "target_win_rate": TARGET,
                        "baseline_revisions": [item["report"]["revision"] for item in (baseline, extended)],
                        "selected_on_2025_only": select_on_past(experiments), "experiments": experiments,
                        "protocol": "Match all models on the same original candle signals and reconstruct both complete four-hour outcomes from hourly opening and closing quotes. For the delayed label, fill one hour after the signal and hold four hours from that fill. This historical proxy assumes the score was sealed during the signal hour. Train through 2024 only. Compare the original-label logistic and delayed-label logistic on identical training rows with the same horizon boundaries and weights. The tree guarantees a nondecreasing effect of raw signal strength when the other model inputs are fixed. Check fixed 55% and local cuts learned in 2025 on untouched 2026, and independently replay monthly context updates using only settled observations from the preceding twelve months. A cut must retain at least 55% wins, positive net and a minimum of twelve nonoverlapping positions in calibration, plus positive net and 55% after each signal-month omission in both capital allocations. Omission tests use the signal month. This computation uses fixed modeled costs, no funding and no live fills."})


if __name__ == "__main__":
    main()
