"""Learn price direction on broad earlier hourly data, then test exact funded entries."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_dense_direction as dense
import score_entry_binance_candle_funded_raw_price_direction as raw
from score_entry_binance_candle_forward import save_once
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = raw.OUT.with_stem("score_entry_binance_candle_funded_hourly_price_prior")
PROXY_PATH = OUT.parent / ".cache/binance_hourly_price_prior_2024.joblib"
MODEL_PATH = OUT.parent / ".cache/binance_hourly_price_prior_exact_2025.joblib"
START, PROXY_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
CONTROL = "price_only"
PRIOR, ADAPTED = "hourly_price_prior", "hourly_prior_calibrated_exact"
METHODS = (CONTROL, PRIOR, ADAPTED)
FEATURES = list(dense.FEATURES)


def frozen_model(path, fitted, evidence):
    model_bytes = BytesIO()
    joblib.dump(fitted, model_bytes, compress=3)
    data = model_bytes.getvalue()
    digest = sha256(data).hexdigest()
    save_once(path, {"model_bytes": data, "model_sha256": digest, "evidence": evidence})
    saved = joblib.load(path)
    if saved["model_sha256"] != digest or saved["evidence"] != evidence or sha256(saved["model_bytes"]).hexdigest() != digest:
        raise ValueError("Existing frozen model does not match this earlier-only fit")
    return digest


def proxy_model():
    if PROXY_PATH.is_file():
        saved = joblib.load(PROXY_PATH)
        evidence = saved["evidence"]
        if (evidence["label_start_kst"] != START.isoformat() or evidence["exclusive_cutoff_kst"] != PROXY_END.isoformat()
                or pd.Timestamp(evidence["latest_label_exit_kst"]) >= PROXY_END or evidence["features"] != FEATURES
                or sha256(saved["model_bytes"]).hexdigest() != saved["model_sha256"]):
            raise ValueError("The frozen hourly prior must preserve its earlier candle cut and features")
        return joblib.load(BytesIO(saved["model_bytes"])), evidence, saved["model_sha256"]

    # The helper preserves its normal funded-row output shape using a later reference clock.
    source = json.loads(raw.lag.RETURNS.PRIOR.OUT.read_bytes())
    original = source["sealed_choices"]["prior_2025/LONG"]
    later = raw.lag.RETURNS.PRIOR.PARSE(pd.DataFrame(original))
    book, _ = dense.closed_features(later, label_from=START, label_before=PROXY_END, include_price_ratio=True)
    train = book.loc[book.proxy_price_ratio.sub(1.).abs().gt(raw.FLAT_TOLERANCE)]
    if not train.complete_at.lt(PROXY_END).all() or not np.isfinite(train.proxy_price_ratio).all():
        raise ValueError("Price training labels must close before the first exact calibration clock")
    label = train.proxy_price_ratio.gt(1.)
    weight = weighted_windows(train)
    model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=12, min_samples_leaf=96,
                                          l2_regularization=8., early_stopping=False, random_state=41)
    model.fit(train[FEATURES], label, sample_weight=weight / weight.mean())
    evidence = {"label_start_kst": START.isoformat(), "exclusive_cutoff_kst": PROXY_END.isoformat(),
                "latest_label_exit_kst": train.complete_at.max().isoformat(), "hourly_price_paths": len(train),
                "clock_count": int(train.signal_at.nunique()), "contract_count": int(train.contract.nunique()),
                "up": int(label.sum()), "down": int((~label).sum()), "features": FEATURES,
                "sampling": "One non-overlapping four-hour window per contract. The entry is an hour open; the exit is the fourth hour close."}
    return model, evidence, frozen_model(PROXY_PATH, model, evidence)


def exact_features(rows, proxy):
    odds = logit(proxy.predict_proba(rows[FEATURES])[:, 1].clip(1.e-4, 1. - 1.e-4))
    return np.column_stack([raw.price_features(rows, False), odds])


def fit(known, proxy):
    estimate = raw.fit(known, methods=(CONTROL,))
    nonflat = known.loc[known.price_sign.ne(0.)]
    design = exact_features(nonflat, proxy)
    calibrated = LogisticRegression(C=.10, max_iter=500).fit(design, nonflat.price_sign.gt(0.), sample_weight=weighted_windows(nonflat))
    existing, *cost = estimate
    return ({**existing, PRIOR: proxy, ADAPTED: calibrated}, *cost)


def score(fitted, offered, method):
    if method == PRIOR:
        return raw.forecast(fitted, offered, method, price_design=lambda rows, _: rows[FEATURES])
    if method == ADAPTED:
        return raw.forecast(fitted, offered, method, price_design=lambda rows, _: exact_features(rows, fitted[0][PRIOR]))
    return raw.forecast(fitted, offered, method)


def predict(known, offered, proxy, *, fitted=None):
    frozen = fit(known, proxy) if fitted is None else fitted
    result = {"fixed": raw.FOUR.top(raw.CAL.actions(offered), ["probability"])}
    for method in METHODS:
        rows = score(frozen, offered, method)
        result[method] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
    return result


def statistics(panel, method, cut):
    proposed = panel[method]
    entered = proposed.loc[proposed.probability.ge(cut)]
    original = raw.compare(panel, method, cut)
    equal_count = raw.FOUR.compare(panel[CONTROL], entered, proposed)
    stats = {side: {"proposed": int(proposed.verdict.eq(side).sum()),
                    "funded": raw.FOUR.metric(entered.loc[entered.verdict.eq(side)])} for side in ("LONG", "SHORT")}
    candidate = original["raw_direction_on_all_nominated"]
    baseline = raw.measure_direction(panel[CONTROL])
    return {"funded": original["paid"], "by_side": stats, "actual_price_direction": candidate,
            "price_directions_added_on_same_nominations": candidate["correct"] - baseline["correct"],
            "same_count_net_delta_vs_price_only_pct_points": equal_count["net_delta_at_same_count_pct"],
            "same_count_losses_avoided_vs_price_only": equal_count["losses_avoided_at_same_count"],
            "same_count_net_delta_vs_price_only_omit_each_month": equal_count["net_delta_by_month_omission"],
            "passes": bool(original["passes_direction_and_funded_target"] and equal_count["passes_with_same_count_improvement"]
                           and equal_count["losses_avoided_at_same_count"] > 0 and candidate["correct"] > baseline["correct"])}


def evaluate(panel, *, methods=METHODS):
    return {state: {f"{method}/{cut:.3f}": statistics(raw.lag.scope(panel, state), method, cut)
                    for method in methods for cut in raw.lag.CUTS} for state in ("all", *raw.SCORE.STATES)}


def run():
    proxy, proxy_note, proxy_hash = proxy_model()
    print("Earlier hourly price labels", proxy_note["hourly_price_paths"], "across", proxy_note["contract_count"], "contracts", flush=True)
    source, hashes, _, earlier, held = raw.lag.admission.archive.priced_books()
    previous = raw.OUT.read_bytes()
    original = json.loads(previous)
    cutoff = raw.SCORE.REPLAY.BEFORE_2026
    nominated, walked, folds = raw.train_walk(earlier, predictor=lambda known, offered: predict(known, offered, proxy))
    known = nominated.loc[(nominated.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = earlier.loc[(earlier.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    fit_note = raw.SCORE.fit_receipt(known, cutoff)
    if fit_note != original["prior_fit"]:
        raise ValueError("Use the same exact earlier nominations and settlement times as the price-only control")
    final = fit(known, proxy)
    digest = frozen_model(MODEL_PATH, final, {"exact_fit": fit_note, "proxy_model_sha256": proxy_hash})
    prior, rules = evaluate(walked), {}
    for state, choices in prior.items():
        accepted = [name for name, row in choices.items() if row["passes"]]
        if accepted:
            rules[state] = max(accepted, key=lambda key: (min(choices[key]["same_count_net_delta_vs_price_only_omit_each_month"].values()),
                                                        choices[key]["funded"]["n"]))
    print("Rules selected on 2025 exact outcomes", rules, flush=True)
    history = held.drop_duplicates("signal_at").sort_values("timestamp")
    if history.timestamp.shift(-1).lt(history.complete_at).any():
        raise ValueError("Retain two disjoint historical scoring calendars")
    results = {}
    for name, offers in held.groupby("calendar"):
        scored = raw.price_targets(raw.lag.nominate(raw.lag.admission.snapshot(origin, offers)))
        group = results[name] = evaluate(predict(known, scored, proxy, fitted=final))
        for state, entries in group.items():
            result = entries[f"{CONTROL}/{TARGET:.3f}"]["funded"]
            expected = original["by_calendar"][name][state][CONTROL]["paid"]
            if any(not np.isclose(result[k], expected[k], atol=1.e-9, rtol=0.) for k in ("n", "wins", "sum_net_pct")):
                raise ValueError("The published price-only control must be reproduced exactly")
        print(name, {key: (row["actual_price_direction"]["correct"], row["funded"]["n"], row["funded"]["wins"],
                            row["funded"]["sum_net_pct"]) for key, row in group["all"].items() if key.endswith("/0.550")}, flush=True)
    passing = [state for state, key in rules.items() if all(group[state][key]["passes"] for group in results.values())]
    compact = {calendar: {state: {name: {**{key: row["funded"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                                         "by_side": {side: item["funded"]["n"] for side, item in row["by_side"].items()},
                                         "price_directions_added_on_same_nominations": row["price_directions_added_on_same_nominations"],
                                         "passes": row["passes"]} for name, row in entries.items() if name.endswith("/0.550") or name == rules.get(state)}
                          for state, entries in group.items()} for calendar, group in results.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *raw.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "raw_price_direction_sha256": sha256(previous).hexdigest()},
        "scope": "2024 hourly candle direction is a price proxy for training. The funded tests use the original five-minute delay, "
                 "four-hour hold, exact quotes and cashflows. The 2025 exact cost model is shared by all score variants.",
        "hourly_prior": proxy_note, "proxy_model_sha256": proxy_hash, "frozen_model_sha256": digest, "exact_fit": fit_note,
        "folds": folds, "rules_from_2025": rules, "prior_tests": prior, "by_calendar": results,
        "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": passing})
    print("Rules passing both current calendars", passing, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
