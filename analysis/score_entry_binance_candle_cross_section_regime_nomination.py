"""Test regime specialists as Binance contract selectors across the full closed-candle universe."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_extreme_2026 as extremes
import score_entry_binance_candle_cross_section_lower_score as receipts
import score_entry_binance_candle_cross_section_regime_models as regime
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, kst_now
from simulation_review import write_json


BASE, cross, REF, STUDY = regime.BASE, regime.cross, regime.REF, regime.STUDY
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_regime_nomination")
CACHE = OUT.parent / ".cache/binance_cross_section_regime_nomination_receipts.json"
FIELDS = [*cross.FIELDS, *BASE.TECHNICAL]
PER_CONTEXT = 3
METHODS = ("pooled", "specialist_on_original_contracts", "specialist_selects_contract")


def forecasts(rows, parent, specialist):
    models = regime.blend_predictions(rows, parent["raw_models"], specialist["specialists"])
    choices = {}
    for name, scores in (("pooled", models["pooled"]), ("specialist", models[regime.PAPER_ARM])):
        long = scores.price_up_probability.ge(scores.price_down_probability)
        direction = scores.price_up_probability.where(long, scores.price_down_probability)
        hurdle = scores.long_hurdle.where(long, scores.short_hurdle)
        choices[name] = rows.assign(verdict=np.where(long, "LONG", "SHORT"), probability=direction * hurdle,
                                    price_up_probability=scores.price_up_probability, price_down_probability=scores.price_down_probability,
                                    original_direction=direction, original_hurdle=hurdle)
    return choices


def leaders(rows, ranking="probability"):
    return rows.sort_values(["signal_at", ranking, "contract"], ascending=[True, False, True]).drop_duplicates(["signal_at", "verdict"])


def picks(rows, parent, specialist):
    scored = forecasts(rows, parent, specialist)
    pooled = leaders(scored["pooled"])
    original = scored["specialist"].loc[pooled.loc[pooled.probability.ge(BASE.FLOOR)].index]
    if not original.empty:
        adjusted = BASE.apply_adjustments(specialist["adjustment"], original, regime.registration.METHOD)
        original = leaders(original.assign(frozen_score=adjusted.probability), "frozen_score")
    wide = leaders(scored["specialist"].loc[scored["specialist"].probability.ge(BASE.FLOOR)])
    return dict(zip(METHODS, (pooled, original, wide), strict=True)), scored


def sample(clocks, nominees):
    screen = (nominees.assign(supported=nominees.probability.ge(BASE.FLOOR))
              .pivot(index="signal_at", columns="verdict", values="supported").reindex(columns=cross.SIDES))
    coverage = (screen["LONG"].eq(True).astype(int) + 2 * screen["SHORT"].eq(True).astype(int)).rename("pooled_support")
    choices = clocks.join(coverage, on="signal_at").dropna(subset=["pooled_support"]).copy()
    ties = [sha256(moment.isoformat().encode()).hexdigest() for moment in choices.signal_at]
    return (choices.assign(selection_rank=ties).sort_values("selection_rank")
            .groupby(["block_start", "market_regime", "pooled_support"], sort=True).head(PER_CONTEXT)[[*REF.CLOCK, "cohort"]])


def calendar(earlier, later, tail):
    old_nominees = pd.concat(BASE.history.check_plan(earlier).values(), ignore_index=True)
    later_nominees = pd.concat([REF.PARSE(pd.DataFrame(arm["wide"])) for arm in later["plan"].values()], ignore_index=True)
    later_nominees = later_nominees.loc[later_nominees.cohort.eq(REF.SEPARATE)]
    extreme_nominees = REF.PARSE(pd.DataFrame(tail["plan"][extremes.METHODS[0]]))
    # The fixed early/late and additional extreme clocks already exclude overlapping positions.
    combined = pd.concat([old_nominees, later_nominees, extreme_nominees], ignore_index=True)
    samples = [sample(group[[*REF.CLOCK, "cohort"]].drop_duplicates(), group) for _, group in combined.groupby("cohort", sort=True)]
    clocks = pd.concat(samples, ignore_index=True).sort_values("timestamp")
    if clocks.empty or clocks.signal_at.duplicated().any() or clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("Market-selector clocks must be unique, causal and non-overlapping across cohorts")
    return clocks, combined.loc[combined.signal_at.isin(clocks.signal_at)]


def prepare(earlier, later, tail, parent, specialist):
    clocks, reference = calendar(earlier, later, tail)
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=cross.START)
    universe = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=cross.VALIDATION,
                                         supplemental=cross.measurements)
    ranked = cross.design(universe, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    selected, _ = picks(ranked, parent, specialist)
    actual = selected["pooled"].sort_values(REF.KEYS).reset_index(drop=True)
    expected = reference.sort_values(REF.KEYS).reset_index(drop=True)
    numeric = ["probability", "price_up_probability", "price_down_probability"]
    if (not actual[[*REF.KEYS, "verdict", "market_regime"]].equals(expected[[*REF.KEYS, "verdict", "market_regime"]])
            or not np.allclose(actual[numeric], expected[numeric], atol=1.e-10, rtol=0.)):
        raise ValueError("The incumbent nominees must reproduce their earlier sealed direction and probability")
    tape = {name: cross.RECORD(rows.sort_values(REF.KEYS), FIELDS) for name, rows in selected.items()}
    return {"plan": tape, "seal_sha256": STUDY.proof_hash(tape), "ranked_contract_windows": len(ranked), "reserved_signal_clocks": len(clocks)}


def paper_inputs():
    parent = regime.registration.load()
    if parent is None:
        raise ValueError("Register the incumbent first")
    specialist = regime.load_paper(parent["metadata"]["revision"])
    if specialist is None:
        raise ValueError("Register the blended regime specialists first")
    return parent, specialist


def inspect_hour():
    import joblib
    import requests
    from score_entry_binance_candle_hourly_cache import CACHE
    from score_entry_binance_candle_cross_section_paper import FIELDS as PAPER_FIELDS, REPORT, feed, rank_universe

    parent, specialist = paper_inputs()
    warm = joblib.load(CACHE)
    if warm["adapter_recipe"] != feed.build_recipe():
        raise ValueError("Revalidate the warm candles against the current adapter before inspecting the live universe")
    catalog, _, _ = feed.metadata()
    with requests.Session() as session:
        clock = feed.public(session, "/fapi/v1/time")["serverTime"]
        symbols = feed.public(session, "/fapi/v1/exchangeInfo")["symbols"]
    exchange_time = pd.to_datetime(int(clock), unit="ms") + pd.Timedelta(hours=9)
    signal = min(kst_now(), exchange_time).floor("h")
    ranked, _, status = rank_universe(parent, signal, catalog, warm["frames"], symbols)
    if ranked is None:
        raise ValueError(str(status))
    choices, scored = picks(ranked, parent, specialist)
    maxima = {}
    for side in cross.SIDES:
        rows = scored["specialist"].loc[scored["specialist"].verdict.eq(side)]
        maxima[side] = {"contracts": len(rows), "highest_raw_score": float(rows.probability.max()) if len(rows) else None}
    proposals = {name: cross.RECORD(rows, PAPER_FIELDS) for name, rows in choices.items()}
    previous = json.loads(REPORT.read_bytes()) if REPORT.is_file() else {}
    reproduced = None
    if (previous.get("scan", {}).get("sealed_at_kst", "").startswith(signal.isoformat()[:13])
            and previous.get("latest_forecasts")):
        fingerprint = lambda rows: {r["verdict"]: (r["contract"], round(r["probability"], 10)) for r in rows}
        reproduced = fingerprint(proposals["pooled"]) == fingerprint(previous["latest_forecasts"])
    print(json.dumps({"signal_at_kst": signal.isoformat(), "market_regime": ranked.market_regime.iat[0], "ranked_contracts": len(ranked),
                      "reproduced_published_pooled_nominees": reproduced, "specialist_by_direction": maxima, "proposals": proposals},
                     ensure_ascii=False, allow_nan=False), flush=True)


def linked_inputs():
    earlier, later, quotes, old_leaders, paid, tail, sources, settings = receipts.archived_inputs()
    parent, specialist = paper_inputs()
    lower = json.loads(receipts.OUT.read_bytes())
    sources = {**sources, "incumbent_paper_revision": parent["metadata"]["revision"], "regime_paper_revision": specialist["metadata"]["revision"]}
    return earlier, later, quotes, tail, [earlier, later, quotes, old_leaders, paid, tail, lower], parent, specialist, sources, settings


def read_plan(saved, sources):
    if saved["sources"] != sources or STUDY.proof_hash(saved["plan"]) != saved["seal_sha256"]:
        raise ValueError("Preserve the frozen contract choices and model revisions before using outcomes")
    return {name: REF.PARSE(pd.DataFrame(rows, columns=FIELDS)) for name, rows in saved["plan"].items()}


def collect():
    earlier, later, _, tail, archives, parent, specialist, sources, settings = linked_inputs()
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if saved is None:
        saved = {**settings, **prepare(earlier, later, tail, parent, specialist), "sources": sources,
                 "observed_at_kst": kst_now().isoformat(), "status": "sealed_before_pricing",
                 "scope": "Compare frozen regime classifiers on the original top contracts and on independent whole-universe nominations. "
                          "Choose clocks before inspecting same-window receipts and preserve the original four-hour fill and fee assumptions."}
        write_json(OUT, saved)
    plans = read_plan(saved, sources)
    if saved["status"] == "settled":
        return
    previous = receipts.distinct_receipts(*archives, saved)
    _, coverage, added = cross.depth.price_plans(saved, plans, previous, all_choices=True, cache=CACHE)
    saved = {**saved, "status": "settled" if coverage["missing_exact"] == 0 else "incomplete_pricing", "funding_coverage": coverage,
             "new_exact_receipts": [*saved.get("new_exact_receipts", []), *added]}
    write_json(OUT, saved)
    print(saved["status"], {name: len(rows) for name, rows in plans.items()}, coverage["missing_exact"], flush=True)


def settle_choices(rows, evidence):
    rows = rows.merge(evidence, on=REF.KEYS, how="left", validate="one_to_one")
    long = rows.verdict.eq("LONG")
    native = rows.price_up_probability.where(long, rows.price_down_probability)
    if not rows.probability.le(native + 1.e-10).all() or not rows.verdict.eq(np.where(rows.price_up_probability.ge(rows.price_down_probability), "LONG", "SHORT")).all():
        raise ValueError("The offered score must agree with the more likely price direction before evaluating its exact outcomes")
    return rows.assign(initial_score=rows.probability, original_direction=native, original_hurdle=rows.probability.div(native),
                       net_pct=rows.long_net_pct.where(long, rows.short_net_pct), direction_hit=rows.price_sign.eq(np.where(long, 1, -1)))


def threshold(rows, adjustment):
    return BASE.apply_adjustments(adjustment, rows, regime.registration.METHOD)


def compare_same_clock(entered, baseline):
    anchor = baseline.set_index("signal_at").reindex(entered.signal_at)
    checked = entered.set_index("signal_at")
    complete = anchor.net_pct.notna() & checked.net_pct.notna()
    old, new = anchor.loc[complete], checked.loc[complete]
    return {"admitted": len(entered), "same_clock_pairs": int(complete.sum()),
            "new_nominees": int(new.contract.ne(old.contract).sum()), "baseline_below_raw_floor": int(old.initial_score.lt(BASE.FLOOR).sum()),
            "fixed": BASE.performance(old), "trial": BASE.performance(new),
            "net_delta_pct_points": float(new.net_pct.sum() - old.net_pct.sum()) if len(new) else None,
            "losses_avoided": int(old.net_pct.le(0.).sum() - new.net_pct.le(0.).sum()) if len(new) else None,
            "omit_each_month": extremes.monthly.paired_month_omissions(new, old)}


def compare_admitted_counts(trial, fixed):
    keys = ["block_start", "market_regime", "verdict"]
    admitted = [rows.loc[rows.probability.ge(TARGET)] for rows in (trial, fixed)]
    budgets = pd.concat([rows.groupby(keys).size() for rows in admitted], axis=1).fillna(0).min(axis=1).rename("shared_count")

    def top(rows):
        ranked = (rows.sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True])
                  .join(budgets, on=keys))
        return ranked.loc[ranked.groupby(keys).cumcount().lt(ranked.shared_count)]

    new, old = (top(rows) for rows in admitted)
    result = {"positions_per_arm": len(new), "unmatched_trial": len(admitted[0]) - len(new), "unmatched_fixed": len(admitted[1]) - len(old)}
    if new.net_pct.isna().any() or old.net_pct.isna().any():
        return {**result, "status": "incomplete_pricing"}
    return {**result, "status": "compared", "trial": BASE.performance(new), "fixed": BASE.performance(old),
            "net_delta_pct_points": float(new.net_pct.sum() - old.net_pct.sum()),
            "losses_avoided": int(old.net_pct.le(0.).sum() - new.net_pct.le(0.).sum()),
            "omit_each_month": extremes.monthly.paired_month_omissions(new, old)}


def compare(scores, fixed_all, limited):
    result = {}
    for side in cross.SIDES:
        result[side] = {}
        for state in ("all", *STATES):
            def context(rows):
                side_rows = rows.loc[rows.verdict.eq(side)]
                return side_rows if state == "all" else side_rows.loc[side_rows.market_regime.eq(state)]

            trial, fixed, restricted = map(context, (scores, fixed_all, limited))
            at_55 = trial.loc[trial.probability.ge(TARGET)]
            result[side][state] = {"offered": len(trial), "trial_at_55": BASE.history.evaluate(trial, side, TARGET),
                                   "restricted_at_55": BASE.history.evaluate(restricted, side, TARGET),
                                   "same_clock_vs_pooled": compare_same_clock(at_55, fixed),
                                   "same_clock_vs_restricted": compare_same_clock(at_55, restricted),
                                   "same_count_at_55": compare_admitted_counts(trial, restricted)}
    return result


def switch_features(pairs):
    return np.column_stack([2. * (pairs.initial_score_trial - pairs.initial_score_fixed),
                            2. * (pairs.original_direction_trial - pairs.original_direction_fixed),
                            np.tanh((pairs.sd24_trial - pairs.sd24_fixed) / 2.),
                            np.tanh((pairs.log_turnover_trial - pairs.log_turnover_fixed) / 2.),
                            pairs.verdict.eq("LONG"), *(pairs.market_regime_trial.eq(state) for state in STATES)])


def selective_switch(books, parent, specialist):
    pooled = books[METHODS[0]]
    pooled = threshold(pooled, parent["funded_adjustment"])
    pooled.loc[pooled.initial_score.lt(BASE.FLOOR), "probability"] = 0.
    original = threshold(books[METHODS[1]], specialist["adjustment"])
    wide = threshold(books[METHODS[2]], specialist["adjustment"])
    keys = ["signal_at", "verdict"]
    fixed = pd.concat([original, pooled], ignore_index=True).drop_duplicates(keys)
    pairs = (wide.reset_index(names="trial_index").merge(fixed.reset_index(names="fixed_index"), on=keys, validate="one_to_one",
                                                         suffixes=("_trial", "_fixed")))
    pairs = pairs.loc[pairs.contract_trial.ne(pairs.contract_fixed)]
    has_receipts = pairs.net_pct_trial.notna() & pairs.net_pct_fixed.notna()
    before_holdout = pairs.complete_at_trial.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)
    train = pairs.loc[has_receipts & before_holdout]
    target = train.net_pct_trial - train.net_pct_fixed
    if len(train) < MIN_CALIBRATION or target.gt(0.).nunique() != 2:
        raise ValueError("Require earlier exact returns for both sides of the contract choice")
    weights = weighted_windows(train.rename(columns={"timestamp_trial": "timestamp"}))
    inputs = switch_features(train)
    better = LogisticRegression(C=.15, max_iter=350).fit(inputs, target.gt(0.), sample_weight=weights)
    net = Ridge(alpha=10.).fit(inputs, target.clip(-10., 10.), sample_weight=weights)
    later = pairs.loc[pairs.signal_at.ge(REF.START)].copy()
    matrix = switch_features(later)
    later["probability_better"] = better.predict_proba(matrix)[:, 1]
    later["predicted_net_gain"] = net.predict(matrix)
    switch = later.loc[later.probability_trial.ge(TARGET) & later.probability_better.gt(.5) & later.predicted_net_gain.gt(0.)]
    retained = fixed.loc[fixed.signal_at.ge(REF.START) & ~fixed.index.isin(switch.fixed_index)]
    chosen = pd.concat([retained, wide.loc[switch.trial_index]], ignore_index=True)
    checked = fixed.loc[fixed.signal_at.ge(REF.START)]
    if chosen.duplicated(keys).any() or len(chosen) != len(checked):
        raise ValueError("The switch may replace an existing nominee only once per clock and direction")
    evidence = {cohort: compare(chosen.loc[chosen.cohort.eq(cohort)], group, group)
                for cohort, group in checked.groupby("cohort", sort=True)}
    trace = cross.RECORD(switch, ["signal_at", "verdict", "market_regime_trial", "contract_fixed", "contract_trial",
                                 "probability_fixed", "probability_trial", "probability_better", "predicted_net_gain"])
    return {"earlier_distinct_contract_pairs": len(train), "later_distinct_contract_pairs": len(later), "switches": trace,
            "switches_sha256": STUDY.proof_hash(trace),
            "independent_by_cohort": evidence, "scope": "Fit the comparison only on closed 2025 pairs. Replace the existing same-direction "
            "nominee if the specialist score reaches 55, the estimated probability of outperforming exceeds one half, "
            "and the expected improvement fitted to capped return differences is positive."}


def evaluate():
    saved = json.loads(OUT.read_bytes())
    _, _, _, _, archives, parent, specialist, sources, _ = linked_inputs()
    selections = read_plan(saved, sources)
    evidence = cross.depth.leaders.receipt_rows(receipts.distinct_receipts(*archives, saved))
    required = pd.concat(selections.values(), ignore_index=True)[REF.KEYS].drop_duplicates()
    priced = required.merge(evidence, on=REF.KEYS, how="left", validate="one_to_one").sort_values(REF.KEYS)
    missing = int(priced[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=1).sum())
    if len(priced) != saved["funding_coverage"]["required_contract_clocks"] or missing != saved["funding_coverage"]["missing_exact"]:
        raise ValueError("Reconcile the expected number of independent funded receipt windows")
    funded_records = cross.RECORD(priced, cross.depth.PAID)
    books = {name: settle_choices(rows, evidence) for name, rows in selections.items()}
    known = books[METHODS[2]].loc[extremes.monthly.position_boundary(books[METHODS[2]], REF.START) & books[METHODS[2]].net_pct.notna()]
    if len(known) < MIN_CALIBRATION or not known.direction_hit.any():
        raise ValueError("More earlier funded wide nominations are required for recalibration")
    adjustment = BASE.fit_adjustments(known, regime.registration.METHOD)
    fixed = books[METHODS[0]].loc[books[METHODS[0]].signal_at.ge(REF.START)]
    restricted = threshold(books[METHODS[1]].loc[books[METHODS[1]].signal_at.ge(REF.START)], specialist["adjustment"])
    trial = books[METHODS[2]].loc[books[METHODS[2]].signal_at.ge(REF.START)]
    scores = {"frozen_calibration": threshold(trial, specialist["adjustment"]), "wide_2025_calibration": threshold(trial, adjustment)}
    calendar_results = {}
    for cohort, baseline in fixed.groupby("cohort", sort=True):
        calendar_results[cohort] = {name: compare(rows.loc[rows.cohort.eq(cohort)], baseline, restricted.loc[restricted.cohort.eq(cohort)])
                                    for name, rows in scores.items()}
    evidence_rows = {name: cross.RECORD(rows.sort_values(REF.KEYS), BASE.FIELDS) for name, rows in scores.items()}
    switch = selective_switch(books, parent, specialist)
    result = {"evaluated_at_kst": kst_now().isoformat(), "calibration_2025": len(known), "selective_switch": switch,
              "all_funding_receipts_complete": missing == 0, "reconciled_receipts_sha256": STUDY.proof_hash(funded_records),
              "independent_by_cohort": calendar_results, "independent_scores": evidence_rows, "scores_sha256": STUDY.proof_hash(evidence_rows)}
    write_json(OUT, {**saved, "funded_comparison": result})
    for cohort, methods in calendar_results.items():
        for name, sides in methods.items():
            print(cohort, name, {side: {arm: states["all"][arm]["funded"] for arm in ("trial_at_55", "restricted_at_55")}
                                 for side, states in sides.items()}, flush=True)
    print("Selective switch", switch["earlier_distinct_contract_pairs"], switch["later_distinct_contract_pairs"], len(switch["switches"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-hour", action="store_true", help="Check the current closed hour without publishing a paper signal")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate the reserved nominations against the archived funded outcomes")
    args = parser.parse_args()
    if args.inspect_hour:
        inspect_hour()
    elif args.evaluate:
        evaluate()
    else:
        collect()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
