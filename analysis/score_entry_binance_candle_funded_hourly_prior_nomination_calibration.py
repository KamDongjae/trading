"""Check whether direction calibration on only the final nominee suppresses long entries."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_hourly_price_prior as hourly
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


RAW = hourly.raw
OUT = hourly.OUT.with_stem("score_entry_binance_candle_funded_hourly_prior_nomination_calibration")
METHOD = "exact_calibration_on_both_leaders"
METHODS = (hourly.CONTROL, hourly.ADAPTED, METHOD)


def predict(known, offered, proxy):
    booked, chosen = (RAW.lag.nominate(rows) for rows in (known, offered))
    normalized = known.loc[known.price_sign.ne(0.)]
    weights = weighted_windows(normalized)
    adapted = LogisticRegression(C=.10, max_iter=500).fit(hourly.exact_features(normalized, proxy),
                                                         normalized.price_sign.gt(0.), sample_weight=weights)
    fitted = hourly.fit(booked, proxy)
    result = hourly.predict(booked, chosen, proxy, fitted=fitted)
    alternative = RAW.forecast(({METHOD: adapted}, *fitted[1:]), chosen, METHOD,
                               price_design=lambda rows, _: hourly.exact_features(rows, proxy))
    return {**result, METHOD: alternative.assign(net_pct=alternative.long_net_pct.where(alternative.verdict.eq("LONG"), alternative.short_net_pct))}


def direction_prevalence(known):
    def group(rows):
        nonflat = rows.loc[rows.price_sign.ne(0.)]
        return {"positions": len(rows), "nonflat": len(nonflat), "actual_up": int(nonflat.price_sign.gt(0.).sum()),
                "actual_up_pct": float(nonflat.price_sign.gt(0.).mean() * 100.) if len(nonflat) else None,
                "long_funded_wins": int(rows.long_net_pct.gt(0.).sum()), "short_funded_wins": int(rows.short_net_pct.gt(0.).sum())}

    return {"fixed_nominee": group(RAW.lag.nominate(known)), "both_leaders": group(known),
            "native_long_leader": group(known.loc[known.long_leader]), "native_short_leader": group(known.loc[known.short_leader])}


def run():
    prior_bytes = hourly.OUT.read_bytes()
    original = json.loads(prior_bytes)
    proxy, _, proxy_hash = hourly.proxy_model()
    source, hashes, _, earlier, held = RAW.lag.admission.archive.priced_books()
    if original["proxy_model_sha256"] != proxy_hash or any(original["sources"][key] != value for key, value in hashes.items()):
        raise ValueError("Compare calibration populations with the same broad prior and exact settled archives")
    history, folds, monthly = [], [], []
    for month, offers, _ in RAW.lag.admission.fixed_snapshots(earlier):
        offered = RAW.price_targets(offers)
        if history:
            known = RAW.AUDIT.recent(pd.concat(history, ignore_index=True), month)
            if RAW.lag.nominate(known).price_sign.value_counts().reindex([-1, 1], fill_value=0).min() >= MIN_CALIBRATION:
                monthly.append(predict(known, offered, proxy))
                folds.append({"booked_fit": RAW.SCORE.fit_receipt(RAW.lag.nominate(known), month),
                              "both_leaders_fit": RAW.SCORE.fit_receipt(known, month)})
        history.append(offered)
    if not monthly:
        raise ValueError("Earlier out-of-time forecasts are required for calibration selection")
    panel = {name: pd.concat([month[name] for month in monthly], ignore_index=True) for name in ("fixed", *METHODS)}
    prior = hourly.evaluate(panel, methods=METHODS)
    rules = {}
    for state, options in prior.items():
        passing = [key for key, item in options.items() if key.startswith(f"{METHOD}/") and item["passes"]]
        if passing:
            rules[state] = max(passing, key=lambda key: (min(options[key]["same_count_net_delta_vs_price_only_omit_each_month"].values()),
                                                        options[key]["funded"]["n"]))
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    candidates = pd.concat(history, ignore_index=True)
    known = candidates.loc[(candidates.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    if RAW.SCORE.fit_receipt(RAW.lag.nominate(known), cutoff) != original["exact_fit"]:
        raise ValueError("The selected-leader comparator must preserve exactly the historical calibration clocks")
    print("Earlier direction labels by nomination", direction_prevalence(known), flush=True)
    results = {}
    for calendar, offers in held.groupby("calendar"):
        current = RAW.price_targets(RAW.lag.admission.snapshot(origin, offers))
        group = results[calendar] = hourly.evaluate(predict(known, current, proxy), methods=METHODS)
        for state, entries in group.items():
            key = f"{hourly.ADAPTED}/{TARGET:.3f}"
            reproduced, expected = entries[key]["funded"], original["by_calendar"][calendar][state][key]["funded"]
            if any(not np.isclose(reproduced[field], expected[field], atol=1.e-9, rtol=0.) for field in ("n", "wins", "sum_net_pct")):
                raise ValueError("Selected-leader calibration does not reproduce its published result")
        print(calendar, {key: (row["funded"]["wins"], row["funded"]["n"], row["funded"]["sum_net_pct"],
                               row["by_side"]["LONG"]["funded"]["n"])
                         for key, row in group["all"].items() if key.endswith("/0.550")}, flush=True)
    passed = [state for state, key in rules.items() if all(group[state][key]["passes"] for group in results.values())]
    compact = {calendar: {state: {key: {**{field: row["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                        "long_positions": row["by_side"]["LONG"]["funded"]["n"], "passes": row["passes"]}
                                  for key, row in options.items() if key.endswith("/0.550") or key == rules.get(state)}
                           for state, options in states.items()} for calendar, states in results.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *RAW.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "hourly_prior_report_sha256": sha256(prior_bytes).hexdigest()},
        "scope": "Only the exact price-direction calibration population changes. The hourly prior, final nomination, funding, costs and "
                 "conditional funded-win model are identical. Both accurate leader quotes are used only for earlier calibration.",
        "direction_prevalence_before_2026": direction_prevalence(known), "folds": folds, "rules_from_2025": rules,
        "prior_tests": prior, "by_calendar": results, "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": passed})
    print("Earlier rules", rules, "pass in both calendars", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
