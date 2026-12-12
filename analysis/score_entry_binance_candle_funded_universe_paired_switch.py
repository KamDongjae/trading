"""Learn when to switch from the incumbent contract to the full-book leader."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_universe_expected_net as edge
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


CALIBRATION, SCORE, STUDY = edge.calibration, edge.SCORE, edge.STUDY
UNIVERSE, EARLIER, EXTREME = CALIBRATION.universe, CALIBRATION.previous_year, CALIBRATION.extremes
PAIR = UNIVERSE.pair
OUT = CALIBRATION.OUT.with_stem("score_entry_binance_candle_funded_universe_paired_switch")
RETURN_CAP = 20.
IDENTITY = ["contract", "ticker", "verdict", "probability", "net_pct"]
MODELS = ("fixed_calibrated", "full_calibrated", "higher_calibrated_score", "paired_switch")


def load_fixed(source):
    paths = {"earlier": EARLIER.OUT, "extreme": EXTREME.OUT, "later": UNIVERSE.OUT, "extreme_prices": EXTREME.PRIOR.OUT}
    data = {name: path.read_bytes() for name, path in paths.items()}
    previous, extremes, held, rare_prices = map(json.loads, data.values())
    keys = {"earlier": "prior_market_sha256", "extreme": "prior_extremes_sha256", "later": "heldout_market_sha256"}
    hashes = {key: sha256(blob).hexdigest() for key, blob in data.items()}
    if (any(hashes[key] != source["sources"][field] for key, field in keys.items())
            or hashes["extreme_prices"] != extremes["inputs"]["extreme_liquid_quotes_sha256"]
            or previous["fit"]["exact_labels"] != source["prior_score_fit"] or extremes["fit"]["expanded"] != source["prior_score_fit"]
            or any(book["status"] != "settled" for book in (previous, extremes, held, rare_prices))):
        raise ValueError("Compare the earlier exact-label choices and matched funded quote archives")
    EARLIER.verify_plan(previous)
    parse = STUDY.CALIBRATION.history.intervals
    scored = parse(pd.DataFrame(previous["settled_orders"]))
    direction = scored.exact_long.ge(scored.exact_short)
    scored = scored.assign(verdict=np.where(direction, "LONG", "SHORT"), probability=scored[["exact_long", "exact_short"]].max(axis=1),
                           net_pct=scored.long_net_pct.where(direction, scored.short_net_pct))
    rare = parse(pd.DataFrame(extremes["settled_positions"]))
    rare = rare.loc[rare.holdout.eq(EXTREME.LIQUID)]
    cash = parse(pd.DataFrame(rare_prices["settled_orders"]))
    matching = rare.merge(cash[[*PAIR.KEYS, "long_net_pct", "short_net_pct"]], on=PAIR.KEYS, validate="one_to_one")
    if len(matching) != len(rare) or not np.allclose(matching.net_pct, matching.long_net_pct.where(matching.verdict.eq("LONG"), matching.short_net_pct), rtol=0., atol=1e-10):
        raise ValueError("The earlier liquid surge and crash choices must reproduce both paid directions")
    earlier_fixed = pd.concat([scored, matching.assign(selection_basis="all_extreme_clocks")], ignore_index=True)
    held_fixed = parse(pd.DataFrame(held["settled_choices"]["fixed_contract"]))
    if STUDY.proof_hash(held["sealed_choices"]) != held["seal_sha256"]:
        raise ValueError("The validation incumbent must preserve the sealed scores and positions")
    return earlier_fixed, held_fixed, hashes


def pairs(fixed, full):
    frame = full.join(fixed.set_index("signal_at")[IDENTITY].add_prefix("fixed_"), on="signal_at", validate="one_to_one")
    if len(frame) != len(fixed) or frame[["fixed_probability", "fixed_net_pct", "net_pct"]].isna().any(axis=None):
        raise ValueError("Every comparison needs both exact payouts at the same signal clock")
    clock = ["timestamp", "complete_at", "market_regime"]
    if not frame.set_index("signal_at")[clock].sort_index().equals(fixed.set_index("signal_at")[clock].sort_index()):
        raise ValueError("Neither action can change the modeled fill, close or regime in a pair")
    return frame


def design(rows):
    return np.column_stack([rows.fixed_probability, rows.probability, rows.probability - rows.fixed_probability,
                            rows[list(CALIBRATION.STATS)].to_numpy(), rows.verdict.eq("LONG"), rows.verdict.ne(rows.fixed_verdict),
                            *[rows.market_regime.eq(state) for state in SCORE.STATES]])


def learn(past, held, weights):
    changed = past.contract.ne(past.fixed_contract) | past.verdict.ne(past.fixed_verdict)
    earlier = past.loc[changed]
    x = design(earlier)
    weight = weights.loc[earlier.index]
    scaler = StandardScaler().fit(x, sample_weight=weight)
    change = earlier.net_pct.gt(0.).astype(int) - earlier.fixed_net_pct.gt(0.).astype(int)
    capped = earlier.net_pct.clip(-RETURN_CAP, RETURN_CAP) - earlier.fixed_net_pct.clip(-RETURN_CAP, RETURN_CAP)
    y = scaler.transform(x)
    future = scaler.transform(design(held))
    with threadpool_limits(limits=1):
        wins = LogisticRegression(C=.12, max_iter=400).fit(y, change, sample_weight=weight)
        pnl = Ridge(alpha=float(MIN_CALIBRATION)).fit(y, capped, sample_weight=weight)
        outcome = wins.predict_proba(future)
    if not np.array_equal(wins.classes_, [-1, 0, 1]):
        raise ValueError("The matched earlier sample must include improved, worsened and unchanged win outcomes")
    evidence = {state: {"changed_positions": len(rows), "months": rows.block_start.nunique()}
                for state, rows in earlier.groupby("market_regime")}
    return (outcome[:, 2] - outcome[:, 0], pnl.predict(future), evidence)


def choose(earlier_full, held_full, source, *, supplemental=None, fixed_sources=None):
    earlier_fixed, test_fixed, hashes = load_fixed(source) if fixed_sources is None else fixed_sources
    if supplemental is not None:
        extra_fixed, extra_full = supplemental
        earlier_fixed = pd.concat([earlier_fixed, extra_fixed], ignore_index=True)
        earlier_full = pd.concat([earlier_full, extra_full], ignore_index=True)
        if not earlier_fixed.signal_at.is_unique or not earlier_full.signal_at.is_unique:
            raise ValueError("Supplemental pairs must add distinct earlier clocks")
    back = pairs(earlier_fixed, earlier_full.loc[earlier_full.signal_at.isin(earlier_fixed.signal_at)])
    back = back.sort_values("timestamp")
    if back.timestamp.shift(-1).lt(back.complete_at).any():
        raise ValueError("Earlier paired comparisons cannot overlap another four-hour training clock")
    held = pairs(test_fixed, held_full)
    cutoff = SCORE.REPLAY.BEFORE_2026
    receipt = SCORE.fit_receipt(back, cutoff)
    if held.signal_at.lt(cutoff).any():
        raise ValueError("The selector must freeze before any validation clock")
    basis = earlier_fixed.set_index("signal_at").selection_basis
    weight = weighted_windows(back) * np.where(back.signal_at.map(basis).eq("low_score_check"), 4., 1.)
    fixed_train = back.assign(probability=back.fixed_probability, verdict=back.fixed_verdict, net_pct=back.fixed_net_pct)
    fixed_fit = CALIBRATION.fit_calibration(fixed_train, contextual=False, sample_weight=weight)
    incumbent = CALIBRATION.score_book(held.assign(probability=held.fixed_probability, verdict=held.fixed_verdict,
                                                    net_pct=held.fixed_net_pct, contract=held.fixed_contract, ticker=held.fixed_ticker), fixed_fit)
    broad = CALIBRATION.score_book(held, source["calibration_models"]["monotone"])
    archived = pd.DataFrame(source["settled_2026_predictions"]["monotone"]).set_index("signal_at").probability
    if not np.allclose(broad.probability, broad.signal_at.map(pd.Timestamp.isoformat).map(archived), rtol=0., atol=1e-10):
        raise ValueError("The full-book probability must preserve the previously tested calibration")
    uplift, gain, context = learn(back, held, weight)
    qualified = {state for state, item in context.items() if item["changed_positions"] >= MIN_CALIBRATION and item["months"] >= 3}
    different = held.contract.ne(held.fixed_contract) | held.verdict.ne(held.fixed_verdict)
    model_candidate = different & broad.probability.ge(TARGET) & (uplift > 0.) & (gain > 0.)
    support = held.market_regime.isin(qualified)
    switch = model_candidate & support
    best = broad.probability.gt(incumbent.probability)
    scores = {"fixed_calibrated": incumbent, "full_calibrated": broad,
              "higher_calibrated_score": held.assign(**broad[IDENTITY].where(best, incumbent[IDENTITY])),
              "paired_switch": held.assign(**broad[IDENTITY].where(switch, incumbent[IDENTITY]))}
    projections = {name: rows.set_index("signal_at", drop=False) for name, rows in scores.items()}
    diagnostics = held.assign(predicted_win_gain=uplift, predicted_capped_net_gain=gain, model_candidate=model_candidate,
                              earlier_regime_supported=support, switch_to_full=switch)
    return projections, diagnostics, {"time": receipt, "fixed_calibration": fixed_fit, "context": context}, hashes


def assess(projections):
    baseline = projections["fixed_calibrated"]
    results = {}
    for scope, rows in baseline.groupby("scope"):
        tested = {name: PAIR.compare(rows, frame.loc[rows.index]) for name, frame in projections.items()}
        by_regime = {state: {name: PAIR.compare(local, frame.loc[local.index]) for name, frame in projections.items()}
                     for state, local in rows.groupby("market_regime")}
        results[scope] = {"clock_count": len(rows), "all": tested, "by_regime": by_regime}
    passed = {}
    for state in SCORE.STATES:
        tests = [result["by_regime"][state] for result in results.values() if state in result["by_regime"]]
        passed[state] = [name for name in MODELS[1:] if len(tests) >= 2 and all(item[name]["passed"] for item in tests)]
    return results, passed


def records(projections, diagnostics, results, passed):
    fields = [*CALIBRATION.TOP.CLOCK, "scope", "cohort", *IDENTITY]
    diagnostics_fields = ["signal_at", "scope", "market_regime", "predicted_win_gain", "predicted_capped_net_gain", "model_candidate",
                          "earlier_regime_supported", "switch_to_full"]
    blocked = diagnostics.loc[diagnostics.model_candidate & ~diagnostics.earlier_regime_supported]
    blocked_fields = ["signal_at", "market_regime", "contract", "verdict", "net_pct", "fixed_net_pct"]
    return {"heldout_results": results, "passes_all_eligible_samples_by_regime": passed,
            "switch_forecasts": STUDY.settlement.records(diagnostics, diagnostics_fields),
            "blocked_by_earlier_support": STUDY.settlement.records(blocked, blocked_fields),
            "settled_choices": {name: STUDY.settlement.records(frame, fields) for name, frame in projections.items()}}


def run():
    source, source_hash, earlier, held = edge.inputs()
    projections, diagnostics, fitted, archives = choose(earlier, held, source)
    results, passed = assess(projections)
    write_json(OUT, {**{k: source[k] for k in ("revision", "expanded_revision", *SCORE.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "calibration_sha256": source_hash, "paid_sources": archives,
                     "training": fitted, "test_clocks": len(held), "return_cap_for_training_pct": RETURN_CAP,
                     **records(projections, diagnostics, results, passed),
                     "protocol": "Match the earlier liquid incumbent and full-book leader by signal clock. Keep the same exact funded costs. "
                                 "Calibrate the incumbent score on pre-2026 pairs, accounting for the quarter sample of earlier low-score agreements. "
                                 "Estimate the difference between correcting and spoiling a win and the conditional net change clipped only during training. "
                                 "Use the earlier calibration for the full-book score. Test a simple maximum of both calibrated scores and switching "
                                 "only when the broad candidate reaches 55, has positive projected win and payoff changes, and its earlier market regime "
                                 "has at least twelve changed pairs across three months. Compare actual, unclipped funded outcomes on identical later clocks."})
    print("Paired switch training and heldout evidence", fitted["time"]["positions"], len(held), int(diagnostics.switch_to_full.sum()), passed, flush=True)


if __name__ == "__main__":
    run()
