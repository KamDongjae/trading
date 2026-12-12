"""Fit side-specific scores on paid 2025 leaders and compare them on 2026 clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_universe_disjoint_validation as disjoint
import score_entry_binance_candle_funded_universe_expected_net as edge
from score_entry_binance_candle_probability_readback import temperature
import score_entry_binance_candle_universe_calibration_paper as paper
from score_entry_context_calibration import fit_intercept, offsets
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


CAL, TOP, STUDY, SCORE = edge.calibration, edge.calibration.TOP, edge.STUDY, edge.SCORE
OUT = CAL.OUT.with_stem("score_entry_binance_candle_funded_directional_calibration")
RECEIPTS = OUT.parent / ".cache/binance_directional_calibration_receipts.json"
CALENDARS = ("prior_2025", "earlier_2026", "disjoint_2026")
METHODS = ("raw", "side", "regime", "regime_and_payoff")
SIDES = tuple(paper.SIDE_HEADS)
FIELDS = CAL.universe.pair.FIELDS
KEYS, PAYMENTS, PARSE = disjoint.KEYS, disjoint.PAYMENTS, disjoint.PARSE
CLOCK = [*TOP.CLOCK, "scope", "cohort"]


def prepare(sources, earlier, later, models):
    records = {"prior_2025": earlier["sealed_books"]["prior_2025"], "earlier_2026": earlier["sealed_books"]["held_2026"],
               "disjoint_2026": later["settled_choices"]["full"]}
    plans = {}
    for vintage, keys in (("prior_2025", CALENDARS[:1]), ("later", CALENDARS[1:])):
        books = {key: PARSE(pd.DataFrame(records[key])) for key in keys}
        reference = pd.concat(books.values(), ignore_index=True).sort_values("signal_at")
        if (not reference.signal_at.is_unique or reference.timestamp.shift(-1).lt(reference.complete_at).any()):
            raise ValueError("Each directional model vintage needs distinct four-hour evaluation clocks")
        start = SCORE.REPLAY.BEFORE_2025 if vintage == "prior_2025" else SCORE.REPLAY.BEFORE_2026
        clock = reference[TOP.CLOCK]
        book = STUDY.FRESH.score_features(clock.iloc[:0].assign(contract=""), clock, since=start)
        with threadpool_limits(limits=1):
            heads = models[vintage].predict_proba(book[SCORE.expansion.FEATURES])
        if not np.isfinite(heads).all() or not np.allclose(heads.sum(axis=1), 1., rtol=0., atol=1e-10):
            raise ValueError("The frozen models must predict all three exact outcomes")
        rated = book[[*TOP.CLOCK, "contract", "ticker"]].assign(p_calibrated_long=heads[:, 1], p_calibrated_short=heads[:, 2])
        leaders = paper.top_directions(rated)
        best = CAL.universe.pair.highest(pd.concat(leaders.values(), ignore_index=True)).set_index("signal_at").sort_index()
        expected = reference.set_index("signal_at")
        expected_raw = expected[list(paper.SIDE_HEADS.values())].max(axis=1)
        if (not best[["contract", "verdict"]].equals(expected[["contract", "verdict"]])
                or not np.allclose(best.probability, expected_raw, rtol=0., atol=1e-10)):
            raise ValueError("The two directional leaders must reproduce the published joint winner")
        for key, rows in books.items():
            for side, offers in leaders.items():
                matches = offers.merge(rows[["signal_at", "scope", "cohort"]], on="signal_at", validate="one_to_one")
                plans[f"{key}/{side}"] = STUDY.settlement.records(matches, FIELDS)
        print("Sealed directional candidates", vintage, len(reference), len(rated), flush=True)
    result = {**{key: earlier[key] for key in ("revision", "expanded_revision", *paper.COSTS)}, "status": "sealed_before_pricing",
              "observed_at_kst": kst_now().isoformat(), "sources": sources, "prior_score_fit": earlier["prior_score_fit"],
              "sealed_choices": plans, "seal_sha256": STUDY.proof_hash(plans), "protocol": (
                  "Force each direction separately to select its highest exact win score and verify the previous joint leader. "
                  "Run the pre-2025 model on 2025 books and the pre-2026 model on both established 2026 calendars. "
                  "Seal all candidate contracts and raw probabilities before requesting any additional prices. Both 2026 calendars "
                  "have earlier joint-score experiments. Fit only on 2025 net wins, learn a partially pooled regime intercept "
                  "within each side, then compare the raw, side, regime and positive expected net policies at 55 points.")}
    write_json(OUT, result)
    return result


def settle(report, reusable):
    plans = report["sealed_choices"]
    if STUDY.proof_hash(plans) != report["seal_sha256"] or set(plans) != {f"{name}/{side}" for name in CALENDARS for side in SIDES}:
        raise ValueError("Settle only the same three locked calendars and two side choices")
    rows = {name: PARSE(pd.DataFrame(values)).sort_values("signal_at") for name, values in plans.items()}
    for name in CALENDARS:
        long, short = (rows[f"{name}/{side}"] for side in SIDES)
        if (not long[CLOCK].reset_index(drop=True).equals(short[CLOCK].reset_index(drop=True))
                or not long.signal_at.is_unique or long.timestamp.shift(-1).lt(long.complete_at).any()):
            raise ValueError("Directional alternatives must stay on identical non-overlapping cost clocks")
    existing = CAL.universe.pair.receipts_for_plans(reusable, plans)
    orders = {name: [{**row, "original_side": row["verdict"]} for row in values] for name, values in plans.items()}
    cash, coverage = TOP.pairs.prices(orders, existing, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    paid = {}
    for name, actions in rows.items():
        frame = actions.join(cash, on=KEYS, validate="one_to_one")
        paid[name] = frame.assign(net_pct=frame.long_net_pct.where(frame.verdict.eq("LONG"), frame.short_net_pct))
    return paid, {"reused_receipts": len(existing), "funding_coverage": coverage,
                  "verified_clocks": {name: int(actions.net_pct.notna().sum()) for name, actions in paid.items()}}


def fit_side(past, floor):
    receipt = SCORE.fit_receipt(past, SCORE.REPLAY.BEFORE_2026)
    slope, intercept = temperature(past.assign(logged_net=past.net_pct))
    scored = past.assign(probability=expit(intercept + slope * offsets(past.probability)), logged_net=past.net_pct)
    shifts = {state: fit_intercept(scored.loc[scored.market_regime.eq(state)], 0.) for state in SCORE.STATES}
    contexts = pd.DataFrame({"market_regime": SCORE.STATES, "verdict": past.verdict.iat[0]})
    magnitudes = edge.regime_magnitudes(past, contexts)
    payoff = {}
    for state, (gain, loss) in zip(SCORE.STATES, magnitudes, strict=True):
        breakeven = float(loss / (gain + loss))
        offset = intercept + shifts[state]
        payoff[state] = {"mean_win_pct": float(gain), "mean_loss_pct": float(loss), "breakeven_probability": breakeven,
                         "raw_score_floor": float(expit((logit(floor) - offset) / slope)),
                         "raw_floor_with_payoff": float(expit((logit(max(floor, breakeven)) - offset) / slope))}
    return {"time": receipt, "intercept": intercept, "slope": slope, "regime_log_odds": shifts, "payoffs": payoff}


def project(rows, trained):
    pooled = trained["intercept"] + trained["slope"] * offsets(rows.probability)
    side = rows.assign(probability=expit(pooled))
    shift = rows.market_regime.map(trained["regime_log_odds"])
    regime = rows.assign(probability=expit(pooled + shift))
    threshold = regime.market_regime.map({state: values["breakeven_probability"] for state, values in trained["payoffs"].items()})
    return {"raw": rows, "side": side, "regime": regime, "regime_and_payoff": regime.assign(payoff_floor=threshold)}


def measure(row, floor):
    chosen = row.loc[row.probability.ge(floor)]
    if "payoff_floor" in row:
        chosen = chosen.loc[chosen.probability.gt(chosen.payoff_floor)]
    ranking = SCORE.REPLAY.concordance(row, ("market_regime",))
    label = row.net_pct.gt(0.)
    return {"clocks": len(row), "paid": STUDY.AUDIT.quality(chosen)["verified"], "score_order": ranking,
            "brier": float((row.probability - label).pow(2).mean()) if len(row) else None,
            "passes_score_win_and_profit": bool(STUDY.frontier.robust_at_cost(chosen) and ranking["ordering_supported"])}


def assess(paid, floor):
    trained = {side: fit_side(paid[f"prior_2025/{side}"], floor) for side in SIDES}
    results = {}
    for name in CALENDARS[1:]:
        results[name] = {}
        for side, fitted in trained.items():
            forecasts = project(paid[f"{name}/{side}"], fitted)
            results[name][side] = {"all": {method: measure(rows, floor) for method, rows in forecasts.items()},
                                   "by_regime": {state: {method: measure(rows.loc[rows.market_regime.eq(state)], floor)
                                                         for method, rows in forecasts.items()} for state in SCORE.STATES}}
    qualified = {side: {state: [method for method in METHODS if all(results[name][side]["by_regime"][state][method]["passes_score_win_and_profit"]
                                                                  for name in CALENDARS[1:])] for state in SCORE.STATES} for side in SIDES}
    return trained, results, qualified


def run():
    previous_raw, disjoint_raw = CAL.OUT.read_bytes(), disjoint.OUT.read_bytes()
    previous, later = json.loads(previous_raw), json.loads(disjoint_raw)
    sources = {"earlier_shasum": sha256(previous_raw).hexdigest(), "disjoint_shasum": sha256(disjoint_raw).hexdigest()}
    if (any(item["status"] != "settled" for item in (previous, later)) or
            any(previous[key] != later[key] for key in ("revision", "expanded_revision", *paper.COSTS)) or
            STUDY.proof_hash(previous["sealed_books"]) != previous["seal_sha256"] or STUDY.proof_hash(later["plan"]) != later["seal_sha256"]):
        raise ValueError("Both existing books must be verified at the same score revision and costs")
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != sources:
            raise ValueError("Keep the original two score and funding sources when settling a sealed plan")
    else:
        _, hashes, _, original, pool = SCORE.study_data()
        early, _, _, timing = SCORE.chronological_sets(original, pool)
        _, parent, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
        current = CAL.universe.paper.load(parent["metadata"])
        if (current is None or current["metadata"]["revision"] != previous["expanded_revision"] or
                timing["fit_before_2025"] != previous["prior_score_fit"] or any(previous["sources"][key] != value for key, value in hashes.items())):
            raise ValueError("Reproduce the same pre-2025 and pre-2026 exact-label models")
        models = {"prior_2025": SCORE.expansion.fit_label_model(early, "funded_label"), "later": current["model"]}
        report = prepare(sources, previous, later, models)
    _, digest, past, held = edge.inputs()
    if digest != sources["earlier_shasum"]:
        raise ValueError("The exact-price source changed during the directional study")
    reusable = {"2025": past, "2026": held,
                **{f"disjoint_{name}": PARSE(pd.DataFrame(rows)) for name, rows in later["settled_choices"].items()}}
    paid, evidence = settle(report, reusable)
    complete = all(np.isfinite(rows[[*PAYMENTS, "net_pct"]]).all(axis=None) for rows in paid.values())
    result = {**report, **evidence, "status": "settled" if complete else "incomplete_pricing"}
    if complete:
        trained, tests, passed = assess(paid, report["score_floor"])
        result.update({"fit": trained, "results": tests, "passes_both_calendars_by_regime": passed,
                       "settled_choices": {name: STUDY.settlement.records(rows, [*FIELDS, *PAYMENTS, "net_pct"]) for name, rows in paid.items()}})
    write_json(OUT, result)
    print("Directional calibration", result["status"], evidence["verified_clocks"], result.get("passes_both_calendars_by_regime"), flush=True)


if __name__ == "__main__":
    run()
