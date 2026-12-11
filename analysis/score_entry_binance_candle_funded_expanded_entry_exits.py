"""Compare prior-selected funded exits on the immutable expanded-model admissions."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_calibrated_exits as exits
import score_entry_binance_candle_funded_label_training_expansion as expansion
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


STUDY, REPLAY = expansion.STUDY, expansion.REPLAY
OUT = expansion.OUT.with_stem("score_entry_binance_candle_funded_expanded_entry_exits")
MONTHLY_OUT = OUT.with_stem(OUT.stem + "_monthly_prior")
CACHE = OUT.parent / ".cache/binance_funded_expanded_entry_exit_events.json"
FIXED = exits.FIXED
POLICIES = {FIXED: {}, "stop_3": {"stop": 3.}, "stop_5": {"stop": 5.}, "stop_7": {"stop": 7.},
            "take_5": {"take": 5.}, "stop_3_take_5": {"stop": 3., "take": 5.}, "stop_5_take_5": {"stop": 5., "take": 5.},
            "stop_5_take_8": {"stop": 5., "take": 8.}, "stop_7_take_8": {"stop": 7., "take": 8.},
            "paper_trailing": exits.POLICIES["paper_trailing"]}
TAKE_PROFIT_SENSITIVITY = {f"take_{level}": {"take": float(level)} for level in range(3, 9)}
FIELDS = [*expansion.TOP.CLOCK, "contract", "ticker", "scope", "verdict", "probability", "net_pct"]
CUTOFF = REPLAY.BEFORE_2026


def prior_forecasts(prior, added, prior_test, monthly):
    lag = REPLAY.joint.AUDIT.SETTLEMENT_LAG
    periods = prior_test.groupby("block_start") if monthly else [(REPLAY.BEFORE_2025, prior_test)]
    estimates, audit = [], []
    for boundary, batch in periods:
        earlier = prior.loc[(prior.complete_at + lag).lt(boundary)]
        extra = added.loc[(added.complete_at + lag).lt(boundary)]
        forecasts, receipt = expansion.forecast(earlier, batch, extra)
        estimates.append(forecasts["funded_training"])
        audit.append({"fit_cutoff_kst": boundary.isoformat(), **receipt["funded_training"]})
    return pd.concat(estimates), audit


def predict_entries(sources, audited, monthly):
    existing, _, _ = expansion.audit.concentration.candidates()
    paired = expansion.paired_history(existing, audited)
    added = STUDY.CALIBRATION.history.intervals(pd.DataFrame(sources["label_receipts"]))
    seal = [{key: row[key] for key in expansion.PLAN_FIELDS} for row in sources["settled_orders"]]
    if STUDY.proof_hash(seal) != sources["sealed_plan_sha256"]:
        raise ValueError("The expanded training price receipts must keep the previously sealed contracts and features")
    prior = paired.loc[paired.scope.eq("prior")]
    cut = REPLAY.BEFORE_2025
    lag = REPLAY.joint.AUDIT.SETTLEMENT_LAG
    later_added = added.loc[added.signal_at.ge(cut)].assign(scope="new_2025_candidate")
    prior_test = pd.concat([prior.loc[prior.signal_at.ge(cut)], later_added], ignore_index=True)
    earlier, fit_receipt = prior_forecasts(prior, added, prior_test, monthly)
    eligible_earlier = earlier.loc[earlier.probability.ge(TARGET)]
    calibration = STUDY.AUDIT.BOOK(eligible_earlier).assign(scope="early_2025")
    later = paired.loc[~paired.scope.eq("prior")]
    if not (pd.concat([prior, added]).complete_at + lag).lt(CUTOFF).all():
        raise ValueError("The 2026 entry model must use earlier settled labels only")
    future, _ = expansion.forecast(prior, later, added)
    selected = future["funded_training"].loc[lambda rows: rows.probability.ge(TARGET)]
    for scope, outcome in sources["heldout_results"].items():
        expected = outcome["fixed"]["funded_training"]["selected"]["verified"]
        actual = STUDY.AUDIT.quality(selected.loc[selected.scope.eq(scope)])["verified"]
        if not all(np.isclose(actual[key], expected[key], atol=1e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("Every 2026 entry must reproduce the published expanded-model selection")
    combined = pd.concat([calibration, selected], ignore_index=True).sort_values("timestamp")
    if combined.timestamp.shift(-1).lt(combined.complete_at).any() or combined.net_pct.isna().any():
        raise ValueError("Exit replays must reserve the original disjoint four-hour position times")
    catalog = json.loads((STUDY.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    tickers = {contract: record["coin"] for contract, record in catalog.items()}
    return combined.assign(ticker=combined.contract.map(tickers)), fit_receipt


def prepare(expanded, audited, references, output, monthly):
    candidates, fit_receipt = predict_entries(expanded, audited, monthly)
    if candidates.ticker.isna().any() or set(candidates.scope) != {"early_2025", "top_sides", "disjoint_archive"}:
        raise ValueError("Earlier calibration and both immutable holdout calendars are required")
    plan = STUDY.settlement.records(candidates, FIELDS)
    report = {**{key: expanded[key] for key in ("revision", "score_floor", *expansion.TOP.pairs.TIMINGS)},
              "status": "sealed_before_exit_replay", "observed_at_kst": kst_now().isoformat(),
              "sources": references, "policies": POLICIES, "entries": plan, "entries_sha256": STUDY.proof_hash(plan),
              "prior_score_method": "monthly" if monthly else "frozen_before_2025", "earlier_score_fits": fit_receipt}
    write_json(output, report)
    return report


def measure(rows, candidate, fixed):
    proof = exits.paired_result(rows, candidate, fixed)
    selected = candidate.reindex(rows.index).dropna(subset=["net_pct"])
    order = concordance(selected, ("market_regime", "verdict"))
    saved = proof["fixed_4h"]["verified"]["losses_at_least_8_pct"] - proof["pessimistic_funding"]["verified"]["losses_at_least_8_pct"]
    return {**proof, "costed_score_order": order, "severe_losses_avoided": saved,
            "passes_all_criteria": bool(proof["qualified"] and order["ordering_supported"] and saved > 0)}


def choose_policy(prior, variants):
    evidence = {}
    if len(prior) >= MIN_CALIBRATION and prior.block_start.nunique() >= 3:
        evidence = {name: measure(prior, frame, variants[FIXED]) for name, frame in variants.items() if name != FIXED}
    eligible = [(min(day["net_delta_pct"] for day in item["omit_each_month"].values()), name)
                for name, item in evidence.items() if item["passes_all_criteria"]]
    best = max(eligible, default=None)
    return {"rule": best[1] if best else None, "prior_positions": len(prior), "tested": evidence}


def evaluate(prior, held, variants):
    pooled = choose_policy(prior, variants)
    by_context = {}
    for state in REPLAY.STATES:
        for side in ("LONG", "SHORT"):
            earlier = prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)]
            by_context[f"{state}/{side}"] = choose_policy(earlier, variants)
    holdouts = {}
    for scope, book in held.groupby("scope"):
        fixed = {name: measure(book, frame, variants[FIXED]) for name, frame in variants.items()}
        decisions, parts = {}, []
        for (state, side), rows in book.groupby(["market_regime", "verdict"]):
            context = f"{state}/{side}"
            local = by_context[context]["rule"]
            name = local or pooled["rule"] or FIXED
            decisions[context] = name
            parts.append(variants[name].loc[rows.index])
        holdouts[scope] = {"fixed_exit_recipes": fixed, "earlier_policy": measure(book, pd.concat(parts), variants[FIXED]),
                           "decisions": decisions}
    return {"pooled_earlier_policy": pooled, "earlier_policy_by_regime_side": by_context, "holdouts": holdouts}


def run(monthly=False):
    expanded, audited = (path.read_bytes() for path in (expansion.OUT, expansion.audit.OUT))
    source, labels = json.loads(expanded), json.loads(audited)
    refs = {"expanded_training_sha256": sha256(expanded).hexdigest(), "audited_labels_sha256": sha256(audited).hexdigest()}
    output = MONTHLY_OUT if monthly else OUT
    report = json.loads(output.read_bytes()) if output.is_file() else prepare(source, labels, refs, output, monthly)
    if (report["sources"] != refs or report["policies"] != POLICIES
            or STUDY.proof_hash(report["entries"]) != report["entries_sha256"]):
        raise ValueError("Rerunning the exit test must preserve the entries, training and policy definitions")
    observed = pd.Timestamp(report["observed_at_kst"])
    original = STUDY.CALIBRATION.history.intervals(pd.DataFrame(report["entries"]))
    book = exits.EARLY.position_index(original.assign(log_atr=np.nan))
    paths, quotes = exits.AUDIT.CASH.archive.BRACKETS.minute_paths(book, observed=observed)
    verified, cash, errors = exits.verify_funding(book, paths, observed, CACHE)
    verified = verified.loc[verified.price_net_pct.notna()]
    if len(verified) != len(book):
        write_json(output, {**report, "status": "incomplete_pricing", "minute_quote_coverage": quotes, "funding_errors": errors})
        raise ValueError(f"Only {len(verified)} of {len(book)} closed positions reproduce the original cashflows")
    variants, _ = exits.EARLY.funded_exits(
        verified, paths, cash, policies={**POLICIES, **TAKE_PROFIT_SENSITIVITY}, simulator=exits.simulate)
    prior = verified.loc[verified.scope.eq("early_2025")]
    if not (prior.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(CUTOFF).all():
        raise ValueError("Only earlier fully settled exits can choose the 2026 rule")
    held = verified.loc[~verified.scope.eq("early_2025")]
    review = evaluate(prior, held, {name: variants[name] for name in POLICIES})
    take_only = {name: variants[name] for name in (FIXED, *TAKE_PROFIT_SENSITIVITY)}
    take_only_trial = evaluate(prior, held, take_only)
    sensitivity = {scope: {name: measure(rows, variants[name], variants[FIXED]) for name in TAKE_PROFIT_SENSITIVITY}
                   for scope, rows in held.groupby("scope")}
    qualified = [name for name in POLICIES if all(item["fixed_exit_recipes"][name]["passes_all_criteria"]
                                                 for item in review["holdouts"].values())]
    passes = all(item["earlier_policy"]["passes_all_criteria"] for item in review["holdouts"].values())
    write_json(output, {**report, "status": "settled", "minute_quote_coverage": quotes, "verified_positions": len(verified),
                     "prior_choice_cutoff_kst": CUTOFF.isoformat(), "prior_last_exit_kst": prior.complete_at.max().isoformat(),
                     **review, "fixed_rules_repeating_both_holdouts": qualified, "earlier_recipe_passes_both_holdouts": passes,
                     "retrospective_take_profit_sensitivity": sensitivity,
                     "take_only_chronological_check": take_only_trial,
                     "protocol": "Keep the expanded funded-label model's original 55-point candidates and four-hour reservation. "
                                 "Choose exits on disjoint 2025 positions whose scores were fitted before each stated forecast cutoff, including earlier-only "
                                 "expanded positions at one position per clock. Test the earlier exit policy on both 2026 calendars. "
                                 "Use existing modeled fees and slippage, gap-aware barriers, stop before take when both trigger, and "
                                 "adverse funding for same-bar uncertainty. Publish the fixed four-hour outcome separately from all early closes. "
                                 "The separately labeled take-only check applies the same earlier-only selection within the fixed 3–8% grid."})
    print("Verified entries", len(verified), "prior", len(prior), "rule", review["pooled_earlier_policy"]["rule"],
          "fixed repeated", qualified, "earlier recipe passed", passes, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--monthly-prior", action="store_true", help="Use monthly prior-only 2025 forecasts for exit selection")
    run(cli.parse_args().monthly_prior)
