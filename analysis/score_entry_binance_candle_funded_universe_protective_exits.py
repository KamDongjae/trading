"""Verify protective exits on frozen full-universe Binance signals."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_expanded_entry_exits as expanded
import score_entry_binance_candle_funded_universe_expected_net as edge
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CALIBRATION, SCORE, STUDY, EXITS = edge.calibration, edge.SCORE, edge.STUDY, expanded.exits
OUT = CALIBRATION.OUT.with_stem("score_entry_binance_candle_funded_universe_protective_exits")
CACHE = OUT.parent / ".cache/binance_universe_protective_exit_funding.json"
FIXED = EXITS.FIXED
POLICIES = {FIXED: {}, "stop_3": {"stop": 3.}, "stop_5": {"stop": 5.}, "stop_8": {"stop": 8.}, "stop_12": {"stop": 12.},
            "confirmed_stop_5": {"confirmed_stop": 5.}, "confirmed_stop_8": {"confirmed_stop": 8.},
            "stop_5_take_8": {"stop": 5., "take": 8.}, "take_3": {"take": 3.}, "take_6": {"take": 6.}}
FIELDS = [*CALIBRATION.FIELDS, "net_pct"]
CONTEXTS = [(state, side) for state in SCORE.STATES for side in ("LONG", "SHORT")]


def freeze(sources, research):
    probability, digest, earlier, held = edge.inputs()
    if research["calibration_sha256"] != digest or research["fit"] != probability["fit"]:
        raise ValueError("The conditional entry filter must come from the same paid score archives")
    entries = pd.concat([earlier, held], ignore_index=True)
    timings = {key: probability[key] for key in ("revision", "expanded_revision", *SCORE.COSTS)}
    if entries.duplicated(["signal_at", "contract"]).any():
        raise ValueError("Each earlier and later clock must have one sealed full-universe action")
    prior_clocks = earlier.loc[earlier.probability.ge(TARGET), "signal_at"].map(pd.Timestamp.isoformat).tolist()
    methods = {name: {row["signal_at"]: row["probability"] for row in rows if row["probability"] >= TARGET}
               for name, rows in probability["settled_2026_predictions"].items()}
    methods["monotone_regime_expected_net"] = {row["signal_at"]: row["probability"] for row in research["forecasts"]["monotone"]
                                              if row["probability"] >= TARGET and row["regime_expected_net_pct"] > 0.}
    selected = set(prior_clocks).union(*methods.values())
    entries = entries.loc[entries.signal_at.map(pd.Timestamp.isoformat).isin(selected)].sort_values("timestamp")
    if len(entries) != len(selected) or entries.timestamp.shift(-1).lt(entries.complete_at).any():
        raise ValueError("Every fixed or protected entry must preserve the same nonoverlapping four-hour reservation")
    plan = {"prior_clocks_kst": prior_clocks, "validation_clocks_kst": methods, "positions": STUDY.settlement.records(entries, FIELDS)}
    write_json(OUT, {**timings, "status": "sealed_before_exit_replay", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "policies": POLICIES, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                     "protocol": "Preserve the full-universe leader and the verified four-hour cashflow. Compare fixed protection rules on raw, "
                                 "calibrated and expected-net admissions. Choose a regime-and-direction exit on the 2025 raw-floor winners and losses, "
                                 "with a pooled earlier fallback and a fixed four-hour fallback. Verify all original funded prices, then apply the existing "
                                 "gap-aware traded-minute stop and take simulator and adverse funding at an ambiguous exit. Score support at four hours "
                                 "remains independently visible even when a protective exit improves realized positions."})
    return json.loads(OUT.read_bytes())


def score_evidence(rows, alternatives):
    result = expanded.measure(rows, alternatives[FIXED], alternatives[FIXED])
    net = alternatives[FIXED].loc[rows.index]
    valid = net.net_pct.notna().all()
    result["passes_fixed_4h_target"] = bool(valid and STUDY.frontier.robust_at_cost(net) and result["costed_score_order"]["ordering_supported"])
    return result


def results_for(rows, alternatives, learned):
    chosen = []
    for context, local in rows.groupby(["market_regime", "verdict"]):
        chosen.append(alternatives[learned[context]].loc[local.index])
    adaptive_exit = pd.concat(chosen) if chosen else alternatives[FIXED].iloc[:0]
    fixed = score_evidence(rows, alternatives)
    return {"fixed_4h_score_evidence": fixed,
            "fixed_exit_recipes": {name: expanded.measure(rows, trades, alternatives[FIXED]) for name, trades in alternatives.items() if name != FIXED},
            "prior_selected_exit": expanded.measure(rows, adaptive_exit, alternatives[FIXED])}


def assess(report, prior, held, alternatives):
    pooled = expanded.choose_policy(prior, alternatives)
    evidence = {(state, side): expanded.choose_policy(prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)], alternatives)
                for state, side in CONTEXTS}
    learned = {key: decision["rule"] or pooled["rule"] or FIXED for key, decision in evidence.items()}
    tests = {}
    for name, clocks in report["plan"]["validation_clocks_kst"].items():
        probabilities = held.signal_at.map(pd.Timestamp.isoformat).map(clocks).dropna()
        book = held.loc[probabilities.index].assign(probability=probabilities)
        if len(book) != len(clocks) or not probabilities.ge(TARGET).all():
            raise ValueError("Every held policy must evaluate exactly its registered score-admission clocks")
        scored = {policy: frame.loc[book.index].assign(probability=probabilities) for policy, frame in alternatives.items()}
        tests[name] = {scope: {"all": results_for(rows, scored, learned),
                              "by_regime": {state: results_for(sample, scored, learned) for state, sample in rows.groupby("market_regime")}}
                       for scope, rows in book.groupby("scope")}
    passing_exits, passing_score_and_exit = {}, {}
    for state in SCORE.STATES:
        passing_exits[state], passing_score_and_exit[state] = [], []
        for method, scopes in tests.items():
            held_state = [item["by_regime"][state] for item in scopes.values() if state in item["by_regime"]]
            for policy in ("prior_selected_exit", *[name for name in POLICIES if name != FIXED]):
                trials = [row[policy] if policy == "prior_selected_exit" else row["fixed_exit_recipes"][policy] for row in held_state]
                if len(trials) >= 2 and all(row["passes_all_criteria"] for row in trials):
                    passing_exits[state].append(f"{method}/{policy}")
                    if all(row["fixed_4h_score_evidence"]["passes_fixed_4h_target"] for row in held_state):
                        passing_score_and_exit[state].append(f"{method}/{policy}")
    return {"pooled_earlier_policy": pooled, "earlier_policy_by_regime_side": {"/".join(key): value for key, value in evidence.items()},
            "earlier_exit_choices": {"/".join(key): value for key, value in learned.items()}, "heldout_results": tests,
            "protective_exits_passing_by_regime": passing_exits, "four_hour_score_and_protective_exit_passing_by_regime": passing_score_and_exit}


def run():
    inputs = (edge.OUT.read_bytes(), CALIBRATION.OUT.read_bytes())
    sources = dict(zip(("expected_net_sha256", "calibration_sha256"), (sha256(blob).hexdigest() for blob in inputs), strict=True))
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(sources, json.loads(inputs[0]))
    plan = report["plan"]
    if report["sources"] != sources or report["policies"] != POLICIES or STUDY.proof_hash(plan) != report["seal_sha256"]:
        raise ValueError("Retry only the same sealed score admissions and protection rules")
    observed = pd.Timestamp(report["observed_at_kst"])
    rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(plan["positions"]))
    book = EXITS.EARLY.position_index(rows.assign(log_atr=np.nan))
    paths, quotes = EXITS.AUDIT.CASH.archive.BRACKETS.minute_paths(book, observed=observed)
    verified, cash, errors = EXITS.verify_funding(book, paths, observed, CACHE)
    if errors or not verified.price_net_pct.notna().all():
        write_json(OUT, {**report, "status": "incomplete_pricing", "minute_quote_coverage": quotes, "funding_errors": errors})
        raise ValueError(f"Verified fixed-hold funding on only {verified.price_net_pct.notna().sum()} of {len(book)} sealed positions")
    alternatives, _ = EXITS.EARLY.funded_exits(verified, paths, cash, policies=POLICIES, simulator=EXITS.simulate)
    prior = verified.loc[verified.scope.eq("prior_2025")]
    held = verified.loc[~verified.scope.eq("prior_2025")]
    fit = SCORE.fit_receipt(prior, SCORE.REPLAY.BEFORE_2026)
    review = assess(report, prior, held, alternatives)
    fields = ["signal_at", "contract", "verdict", "scope", "probability", "exit_minute", "exit_reason", "net_pct", "optimistic_net_pct"]
    receipts = {name: STUDY.settlement.records(frame.loc[held.index], fields) for name, frame in alternatives.items()}
    write_json(OUT, {**report, "status": "settled", "minute_quote_coverage": quotes, "verified_positions": len(verified),
                     "fit": fit, "heldout_exit_receipts": receipts, **review})
    print("Four-hour controls and protective exit evidence", len(prior), len(held), review["protective_exits_passing_by_regime"], flush=True)


if __name__ == "__main__":
    run()
