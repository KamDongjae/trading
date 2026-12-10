"""Extend price-only score validation with the Binance 2021–2022 candle archive."""
import argparse
import json
import os

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_score_stability as stability
import score_entry_binance_candle_forward as forward
import score_entry_binance_candle_setups as study
from score_entry_net_policy_audit import TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_vintages.json"
EARLIER_CACHE = study.archive.CACHE / "binance_candle_setups_2021_2022.joblib"
EARLIER_YEARS = (2021, 2022)
FEATURE_BANDS = (0., .15, .25, .35, .45, .55, .65, 1.00001)


def load_earlier():
    fingerprint = study.cache_key()
    if EARLIER_CACHE.is_file():
        stored = joblib.load(EARLIER_CACHE)
        if stored["fingerprint"] == fingerprint:
            print("Using the unchanged 2021-2022 candle cohort", flush=True)
            return stored["rows"]
    blocks = []
    for year in EARLIER_YEARS:
        rows = study.year_rows(year)
        assert rows.timestamp.dt.year.eq(year).all() and rows.complete_at.lt(pd.Timestamp(f"{year + 1}-01-01")).all()
        blocks.append(rows)
        print(year, "eligible price-only signals", len(rows), flush=True)
    cohort = pd.concat(blocks, ignore_index=True)
    if study.cache_key() == fingerprint:
        EARLIER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        temp = EARLIER_CACHE.with_name(f"{EARLIER_CACHE.name}.{os.getpid()}.tmp")
        joblib.dump({"rows": cohort, "fingerprint": fingerprint}, temp, compress=3)
        temp.replace(EARLIER_CACHE)
    return cohort


def fit_until(rows, boundary):
    known = rows.loc[rows.complete_at.lt(boundary)]
    assert known.timestamp.lt(boundary).all()
    return study.fit_models(known)


def calibration_bands(scored):
    bands = pd.cut(scored.probability, FEATURE_BANDS, right=False)
    return {str(label): {"mean_score_pct": float(100 * rows.probability.mean()), "observed": observed_target(rows.net_pct)}
            for label, rows in scored.groupby(bands, observed=True)}


def annual(scored):
    report = {}
    for year, rows in scored.groupby(scored.timestamp.dt.year):
        accepted = rows.loc[rows.probability.ge(TARGET)]
        up_long = forward.rising_long_breakouts(rows)
        report[str(year)] = {"eligible": observed_target(rows.net_pct), "score_bands": calibration_bands(rows),
                             "up_long_breakout_bands": calibration_bands(up_long),
                             "fixed_55": stability.concentration(accepted),
                             "up_long_breakout_55": stability.concentration(forward.rising_long_breakouts(accepted)),
                             "ordering": {key: score_win_order(rows, key, (*study.CONTEXT, "block_start"))
                                          for key in ("signal_strength", "probability")}}
    return report


def assess(scores, mode, training):
    records = annual(scores)
    policies = {}
    for months in (6, 18):
        accepted, weeks = stability.weekly_tails(scores, lookback_months=months)
        policies[str(months)] = {name: stability.concentration(table) for name, table in accepted.items()}
        policies[str(months)]["decisions"] = weeks
    print(mode, [(year, y["fixed_55"]["all"]["n"], y["fixed_55"]["all"]["wins"],
                  round(y["fixed_55"]["all"]["sum_net_pct"], 2)) for year, y in records.items()],
          [(months, v["weekly_pooled_tail_2026"]["all"]["n"], v["weekly_pooled_tail_2026"]["all"]["wins"],
            round(v["weekly_pooled_tail_2026"]["all"]["sum_net_pct"], 2)) for months, v in policies.items()], flush=True)
    return {"training": training, "annual": records, "adaptive_2026_by_lookback_months": policies}


def equal_counts(reference, candidate):
    """Compare ranking at the reference month's realized setup/side/state ticket count."""
    context = [*study.CONTEXT, "block_start"]
    result = {}
    for year, scores in reference.groupby(reference.timestamp.dt.year):
        original = scores.loc[scores.probability.ge(TARGET)]
        sizes = original.groupby(context, observed=True).size().rename("take")
        options = candidate.loc[candidate.timestamp.dt.year.eq(year)].join(sizes, on=context).dropna(subset=["take"])
        ranked = options.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True])
        chosen = ranked.loc[ranked.groupby(context, sort=False, observed=True).cumcount().lt(ranked["take"])]
        if len(original) != len(chosen):
            raise ValueError("The same-month, same-state comparator could not match the ticket count")
        result[str(year)] = {"reference": observed_target(original.net_pct), "extended": observed_target(chosen.net_pct)}
    return result


def register_extended():
    frozen = joblib.load(forward.BUNDLE)
    if frozen["report"]["signal_recipe"] != forward.signal_recipe():
        raise ValueError("The challenger must use the original signal construction")
    historical = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
    with threadpool_limits(limits=4):
        modern = study.load_panel()
        all_rows = pd.concat([load_earlier(), modern], ignore_index=True)
        models, sources = fit_until(all_rows, study.TRAIN_END)
        held_out = modern.loc[modern.timestamp.ge(study.TRAIN_END)]
        extended = study.score(held_out, models)
        reference = study.score(held_out, frozen["models"])
    summary = {str(year): {"all": observed_target(rows.loc[rows.probability.ge(TARGET), "net_pct"]),
                           "up_long_breakout": observed_target(forward.rising_long_breakouts(rows.loc[rows.probability.ge(TARGET)]).net_pct)}
               for year, rows in extended.groupby(extended.timestamp.dt.year)}
    expected = historical["models"]["trained_2021_to_2024"]
    if sources != expected["training"] or any(summary[y]["all"] != expected["annual"][y]["fixed_55"]["all"] for y in summary):
        raise ValueError("The challenger did not reproduce the independent year-by-year candle results")
    report = {"revision": joblib.hash((models, study.FEATURES, sources, TARGET)),
              "registered_at_kst": kst_now().isoformat(), "threshold": TARGET,
              "reference_revision": frozen["report"]["revision"], "signal_recipe": forward.signal_recipe(),
              "training_data_end_exclusive_kst": study.TRAIN_END.isoformat(), "training": sources,
              "fee_per_side": study.archive.FEE, "slippage_per_side": study.archive.SLIP,
              "validation": summary, "status": "comparison_only"}
    saved = forward.save_once(forward.EXTENDED_BUNDLE, {"report": report, "models": models, "features": tuple(study.FEATURES)})
    if saved["report"]["revision"] != report["revision"]:
        raise ValueError("A different historical challenger is already registered")
    historical["equal_count_diagnostic"] = {"comparison": equal_counts(reference, extended),
                                            "protocol": "Match the number of entries within each month, setup, direction and market regime. The expanded model ranks that same set of offered signals. This month-end ranking is retrospective."}
    historical["registered_challenger"] = saved["report"]
    write_json(OUTPUT, historical)
    print("Registered research challenger", saved["report"]["registered_at_kst"], saved["report"]["revision"],
          historical["equal_count_diagnostic"]["comparison"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-extended", action="store_true", help="Freeze the separately validated longer-sample comparison")
    if parser.parse_args().register_extended:
        return register_extended()
    frozen = joblib.load(forward.BUNDLE)
    if frozen["report"]["signal_recipe"] != forward.signal_recipe():
        raise ValueError("The extending archive must use the original signal construction")
    with threadpool_limits(limits=4):
        earlier = load_earlier()
        modern = study.load_panel()
        complete = pd.concat([earlier, modern], ignore_index=True)
        start_2023 = pd.Timestamp("2023-01-01")
        older_models, older_sources = fit_until(complete, start_2023)
        expanded_models, expanded_sources = fit_until(complete, study.TRAIN_END)
        post_2024 = complete.loc[complete.timestamp.ge(study.TRAIN_END)]
        experiments = (
            ("trained_through_2022", study.score(complete.loc[complete.timestamp.ge(start_2023)], older_models), older_sources),
            ("trained_2021_to_2024", study.score(post_2024, expanded_models), expanded_sources),
            ("existing_trained_2023_to_2024", study.score(post_2024, frozen["models"]), frozen["report"]["training"]),
        )
        results = {name: assess(scored, name, info) for name, scored, info in experiments}
    write_json(OUTPUT, {"stage": "retrospective_chronological_research", "fee_per_side": study.archive.FEE,
                        "slippage_per_side": study.archive.SLIP, "target_win_rate": TARGET,
                        "archive_candidate_counts": {str(year): int(n) for year, n in complete.timestamp.dt.year.value_counts().sort_index().items()},
                        "frozen_revision": frozen["report"]["revision"], "models": results,
                        "protocol": "Add 2021–2022 candidate outcomes using the same Binance price-only shapes, next open, four-hour hold and costs. Score 2023 onward with a model trained through 2022, and compare two models trained through 2024 on the same later observations. Weekly cut research uses at most six or eighteen calendar months of strictly earlier settled scores and the same state/direction/setup checks. The 2025–2026 forward registration and its predictions remain separate from these archived replays."})


if __name__ == "__main__":
    main()
