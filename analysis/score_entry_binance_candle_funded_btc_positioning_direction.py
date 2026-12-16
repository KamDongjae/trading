"""Replay four-hour direction with pre-entry BTC futures positioning."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_direction_regime_interactions as evidence
import score_entry_binance_candle_funding_positioning as metrics
import score_entry_binance_candle_monthly_price_refresh_replay as calendar
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


RAW, REF, STUDY, INDEPENDENT = calendar.RAW, calendar.REF, calendar.STUDY, calendar.independent
OUT = RAW.OUT.with_stem("score_entry_binance_candle_funded_btc_positioning_direction")
REPLAY = RAW.OUT.with_stem("score_entry_binance_candle_btc_positioning_direction_replay")
CACHE = OUT.parent / ".cache/binance_market_positioning"
RECEIPTS = OUT.parent / ".cache/binance_btc_positioning_direction_receipts.json"
MODEL = evidence.POOLED
DELAYS = {f"btc_positioning_{int(delay.total_seconds() / 60)}m": delay for delay in metrics.LAGS}
INPUTS = ("oi_change", "signed_top_position", "signed_position_change", "signed_flow")


def market_archive(signals):
    dates = set()
    for signal in signals.unique():
        for delay in DELAYS.values():
            for stamp in metrics.labels(signal, delay):
                day = stamp.normalize()
                dates.add(day)
                if stamp == day:
                    dates.add(day - pd.Timedelta(days=1))
    dates = sorted(dates)
    CACHE.mkdir(parents=True, exist_ok=True)
    frames, digests, failures = [], {}, {}
    print("Loading", len(dates), "BTC positioning archive days", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        days = pool.map(lambda day: metrics.read_day(CACHE, metrics.BTC, day), dates)
        for index, (day, (rows, digest, error)) in enumerate(zip(dates, days, strict=True), 1):
            label = day.date().isoformat()
            if error is None:
                frames.append(rows)
                digests[label] = digest
            else:
                failures[label] = error
            if index % 150 == 0:
                print("BTC positioning days checked", index, "of", len(dates), flush=True)
    if not frames:
        raise ValueError("There are no readable pre-entry BTC metrics in the requested calendar")
    return {metrics.BTC: metrics.combine_days(frames)}, {"archive_dates": len(dates), "available_dates": len(digests),
             "archive_sha256": STUDY.proof_hash(digests), "unavailable_dates": failures}


def features(signals, archive):
    proxy = pd.DataFrame({"signal_at": signals.unique(), "contract": metrics.BTC, "verdict": "LONG"})
    output = proxy[["signal_at"]].set_index("signal_at")
    for name, delay in DELAYS.items():
        measured = metrics.features(proxy, archive, delay).set_index("signal_at")
        output = output.join(measured[list(INPUTS)].add_prefix(f"{name}_"), validate="one_to_one")
    return output


def coverage(rows, name):
    return np.isfinite(rows[[f"{name}_{key}" for key in INPUTS]]).all(axis=1)


def design(rows, name):
    base = RAW.price_features(rows, False)
    raw = rows[[f"{name}_{key}" for key in INPUTS]].to_numpy(dtype=float)
    change, position, position_change, flow = np.tanh(raw / [3., .3, .12, .20]).T
    price = np.tanh(rows.btc_r4.to_numpy(dtype=float) / 3.)
    return np.column_stack([base, change, position, position_change, flow, change * flow, change * price])


def fit(known):
    pooled, *costs = RAW.fit(known, methods=(MODEL,))
    models = dict(pooled)
    for name in DELAYS:
        exact = known.loc[coverage(known, name) & known.price_sign.ne(0.)]
        sides = exact.price_sign.value_counts()
        if min(sides.get(1., 0), sides.get(-1., 0)) >= MIN_CALIBRATION:
            models[name] = LogisticRegression(C=.10, max_iter=500).fit(design(exact, name), exact.price_sign.gt(0.),
                                                                       sample_weight=weighted_windows(exact))
    return (models, *costs)


def forecasts(fitted, offered):
    base = RAW.forecast(fitted, offered, MODEL)
    result = {"fixed": RAW.FOUR.top(RAW.CAL.actions(offered), ["probability"]), MODEL: base}
    for name in DELAYS:
        covered = coverage(offered, name)
        uses_metrics = name in fitted[0] and covered.any()
        if not uses_metrics:
            result[name] = base
            continue
        new = RAW.forecast(fitted, offered.loc[covered], name, price_design=lambda rows, _: design(rows, name))
        result[name] = pd.concat([base.loc[~covered], new]).reindex(base.index)
    return {name: rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct)) for name, rows in result.items()}


def audit(panel):
    return {state: {f"{name}/{cut:.3f}": evidence.evaluate(RAW.lag.scope(panel, state), name, cut)
                    for name in (MODEL, *DELAYS) for cut in RAW.lag.CUTS} for state in ("all", *RAW.SCORE.STATES)}


def historical(source, hashes, archive_meta, earlier, later, prior):
    history, walked, folds = RAW.train_walk(earlier, predictor=lambda known, offered: forecasts(fit(known), offered))
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    known = history.loc[(history.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    fit_note = RAW.SCORE.fit_receipt(known, cutoff)
    if fit_note != prior["prior_fit"]:
        raise ValueError("The BTC positioning comparison must use the original earlier funded price cases")
    before = audit(walked)
    rules = {}
    for state, options in before.items():
        accepted = [key for key, item in options.items() if not key.startswith(f"{MODEL}/") and item["passes"]]
        if accepted:
            rules[state] = max(accepted, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                          options[key]["funded"]["n"]))
    fitted, validation, compact = fit(known), {}, {}
    for name, group in later.groupby("calendar"):
        candidates = RAW.price_targets(RAW.lag.nominate(RAW.lag.admission.snapshot(origin, group)))
        validation[name] = audit(forecasts(fitted, candidates))
        view = compact[name] = {}
        for state, options in validation[name].items():
            measured = options[f"{MODEL}/{TARGET:.3f}"]["funded"]
            expected = prior["by_calendar"][name][state][MODEL]["paid"]
            if any(not np.isclose(measured[key], expected[key], atol=1.e-9, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("Recreate the original no-positioning model on both priced historical groups")
            view[state] = {key: {**{field: item["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                 **{field: item[field] for field in ("gross_price_direction", "same_count_pooled_net_delta_pct_points",
                                                                    "same_count_pooled_losses_avoided", "passes")}}
                           for key, item in options.items() if key.endswith("/0.550") or key == rules.get(state)}
        print(name, {arm: (item["wins"], item["n"], item["sum_net_pct"]) for arm, item in view["all"].items()}, flush=True)
    confirmed = [state for state, key in rules.items() if all(results[state][key]["passes"] for results in validation.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "historical_validation",
                     "observed_at_kst": kst_now().isoformat(), "sources": hashes, "fit": fit_note, "folds": folds,
                     "positioning_archive": archive_meta, "metrics_fit_coverage": {name: int(coverage(known, name).sum()) for name in DELAYS},
                     "rules_from_2025": rules, "prior_tests": before, "by_calendar": validation,
                     "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": confirmed,
                     "scope": "Fit four-hour price direction with market-wide BTC open interest, top-trader positioning and taker ratios. "
                              "Allow the public archive's extra five minutes plus 15 or 30 minutes before an entry signal. "
                              "Keep the original forecast whenever the corresponding positioning inputs are unavailable."})
    return fitted, rules


def regime_robustness(report, book, scored):
    exact = pd.DataFrame([*book["new_exact_receipts"], *report["new_exact_receipts"]])
    exact["signal_at"] = pd.to_datetime(exact.signal_at, format="ISO8601")
    funded = scored.merge(exact, on=REF.KEYS, how="left", validate="one_to_one")
    groups = {}
    for name in DELAYS:
        selected = funded.loc[funded[f"{name}_probability"].ge(TARGET)]
        paid = selected.long_net_pct.where(selected[f"{name}_verdict"].eq("LONG"), selected.short_net_pct)
        if paid.isna().any():
            raise ValueError("Regime stability requires every selected position to have an exact funded outcome")
        for (cohort, state), rows in selected.assign(net=paid).groupby(["cohort", "market_regime"]):
            months = rows.signal_at.dt.to_period("M")
            variants = groups.setdefault(cohort, {}).setdefault(state, {})
            variants[name] = {"funded_without_best_trade": observed_target(rows.net.drop(rows.net.idxmax())),
                              "funded_without_each_entry_month": {str(month): observed_target(rows.loc[months.ne(month), "net"])
                                                                   for month in sorted(months.unique())}}
    return groups


def main():
    expanded, baseline, registered = REF.registered_models()
    book, leaders, prior, sources = calendar.sources()
    _, original = REF.verified_plan(book, registered, baseline)
    if not REPLAY.is_file():
        source, hashes, _, earlier, held = RAW.lag.admission.archive.priced_books()
        if (any(prior["sources"].get(key) != value for key, value in hashes.items())
                or prior["prior_fit"] != registered["metadata"]["training"]):
            raise ValueError("Use the same raw-price fit and verified exact-cost dataset")
        signals = pd.concat([part.signal_at for part in (earlier, held, original)], ignore_index=True)
        archive, archive_meta = market_archive(signals)
        context = features(signals, archive)
        earlier, held = (part.join(context, on="signal_at", validate="many_to_one") for part in (earlier, held))
        fitted, rules = historical(source, {**hashes, **sources}, archive_meta, earlier, held, prior)
        unchanged = calendar.closed_holdout(leaders, original, expanded, baseline, registered)
        offered = unchanged.reset_index().join(context, on="signal_at", validate="many_to_one")
        trial = forecasts(fitted, offered)
        paired = original.set_index(REF.KEYS).sort_index()
        anchor = trial[MODEL].set_index(REF.KEYS)
        fields = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
        if (not anchor.index.equals(paired.index) or not anchor.verdict.eq(paired.verdict).all()
                or not np.allclose(anchor[fields], paired[fields], atol=1.e-9, rtol=0.)):
            raise ValueError("The new BTC positioning score must reproduce the original contract and forecast on every held clock")
        for name in DELAYS:
            rows = trial[name].set_index(REF.KEYS)
            paired[f"{name}_verdict"] = rows.verdict
            paired[f"{name}_probability"] = rows.probability
        fields = [*REF.FIELDS, *(f"{name}_{key}" for name in DELAYS for key in ("verdict", "probability"))]
        plan = STUDY.settlement.records(paired.reset_index().sort_values("signal_at"), fields)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "sealed_before_pricing",
                  "observed_at_kst": kst_now().isoformat(), "sources": {**sources, "earlier_btc_positioning_sha256": sha256(OUT.read_bytes()).hexdigest()},
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "earlier_rules": rules, "variants": tuple(DELAYS),
                  "positioning_coverage": {name: int(coverage(offered, name).sum()) for name in DELAYS}}
        write_json(REPLAY, report)
    else:
        report = json.loads(REPLAY.read_bytes())
    scored = INDEPENDENT.verified_plan(report, original, {**sources, "earlier_btc_positioning_sha256": sha256(OUT.read_bytes()).hexdigest()})
    if report["status"] != "settled":
        INDEPENDENT.settle(report, scored, book, output=REPLAY, receipts=RECEIPTS)
        report = json.loads(REPLAY.read_bytes())
    if report["status"] == "settled":
        write_json(REPLAY, {**report, "full_admission_stability_by_regime": regime_robustness(report, book, scored)})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
