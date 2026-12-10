"""Check score ordering, sizing of losses, and causal cutoffs on realized funding returns."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_cashflow as cash
import score_entry_binance_candle_funding_direction_forward as forward
import score_entry_binance_candle_funding_overlap as overlap
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = cash.OUTPUT.with_stem("score_entry_binance_candle_funding_realized_scores")
BOOK = overlap.rank.BOOK
ORIGINAL = overlap.ORIGINAL
FLOORS = (TARGET, .575, .60, .625, .65, .70)
DIRECTION_FLOORS = (TARGET, .60, .65, .70, .75, .80, .85, .90)
LONG_DIAGNOSTIC_FLOOR = .45
CONTEXT = ("block_start", "market_regime", "verdict", ORIGINAL)
SCORES = ("probability", "direction_probability", "expected_price_net_pct")
LOOKBACK = pd.DateOffset(months=12)


def candidates(proposal_cache, expanded_cache, *, long_floor=LONG_DIAGNOSTIC_FLOOR, short_floor=TARGET):
    if not (0. <= long_floor <= TARGET and 0. <= short_floor <= TARGET):
        raise ValueError("The research floors must retain every original 55% candidate")
    hashes, original, _, counts = overlap.references(proposal_cache)
    offers = []
    for year, reference in sorted(original.items()):
        cached = overlap.cached_proposals(expanded_cache, year, hashes)
        if cached is None:
            raise ValueError(f"Missing verified expanded proposals for {year}")
        proposals = cached["proposals"]
        overlap.verify_proposals(proposals, reference, counts[str(year)], year)
        if not np.allclose(proposals.p_native + proposals.p_reverse, proposals.p_cost_move, rtol=0., atol=1e-12):
            raise ValueError("Opposite-direction probabilities must conserve the probability of a move above costs")
        fields = ["signal_at", "block_start", "timestamp", "complete_at", "contract", "ticker", "market_regime", ORIGINAL]
        annual = []
        for side, floor in (("LONG", long_floor), ("SHORT", short_floor)):
            native = proposals.verdict.eq(side)
            prob = proposals.p_native.where(native, proposals.p_reverse)
            if not prob.between(0., 1.).all() or not proposals.p_cost_move.gt(0.).all():
                raise ValueError("The proposed action requires a valid directional and cost-movement probability")
            selected = proposals[fields].assign(verdict=side, probability=prob,
                                                direction_probability=prob / proposals.p_cost_move,
                                                expected_price_net_pct=proposals.expected_native.where(native, proposals.expected_reverse),
                                                net_pct=proposals.long_return if side == "LONG" else proposals.short_return)
            selected = selected.loc[selected.probability.ge(floor)]
            annual.append(overlap.rank.best(selected, "probability"))
        raw = overlap.plan.blend.direction.action(proposals)
        verified = raw.loc[raw.probability.ge(TARGET)]
        chosen = overlap.rank.best(pd.concat(annual).loc[lambda rows: rows.probability.ge(TARGET)], "probability")
        pd.testing.assert_frame_equal(chosen[["ticker", "verdict", "probability", "net_pct"]],
                                      verified[["ticker", "verdict", "probability", "net_pct"]],
                                      rtol=0., atol=1e-12)
        offers.extend(annual)
    combined = pd.concat(offers).reset_index(drop=True)
    return hashes, combined.set_index(["signal_at", "market_regime", "verdict"], drop=False).rename_axis(
        ["clock_key", "regime_key", "side_key"]).sort_index()


def profit_stat(rows):
    view = observed_target(rows.net_pct)
    return {**view, "losses": int(rows.net_pct.le(0.).sum()), "losses_at_least_8_pct": int(rows.net_pct.le(-8.).sum()),
            "mean_loss_pct": float(rows.loc[rows.net_pct.le(0.), "net_pct"].mean()) if rows.net_pct.le(0.).any() else None}


def rank_diagnostics(rows):
    measured = rows.loc[rows.net_pct.notna()]
    ranks = {key: score_win_order(measured, key, CONTEXT) for key in SCORES}
    bands = {}
    edges = [LONG_DIAGNOSTIC_FLOOR, TARGET, .60, .625, .65, .70, 1.01]
    for band, sample in measured.groupby(pd.cut(measured.probability, edges, right=False), observed=True):
        bands[str(band)] = profit_stat(sample)
    return {"verified_candidates": len(measured), "score_order": ranks, "bands": bands, "all": profit_stat(measured)}


def fit_cut(prior, field, floors):
    prior = prior.loc[prior.probability.ge(TARGET)]
    reference = BOOK(prior)
    size = len(reference)
    months = sorted(prior.block_start.unique())
    qualified = []
    if size >= MIN_CALIBRATION and len(months) >= 3:
        for cut in floors:
            offers = prior.loc[prior[field].ge(cut)]
            chosen = BOOK(offers)
            if len(chosen) < MIN_CALIBRATION or not observed_target(chosen.net_pct)["meets_55_and_positive_net_in_this_sample"]:
                continue
            gain = float(chosen.net_pct.sum() - reference.net_pct.sum())
            if cut > TARGET and gain <= 0.:
                continue
            omissions = []
            for month in months:
                control = BOOK(prior.loc[prior.block_start.ne(month)])
                trial = BOOK(offers.loc[offers.block_start.ne(month)])
                checks = observed_target(trial.net_pct)
                omissions.append((bool(checks["meets_55_and_positive_net_in_this_sample"]),
                                  float(trial.net_pct.sum() - control.net_pct.sum()), float(trial.net_pct.sum())))
            if all(passes and delta >= 0. for passes, delta, _ in omissions):
                qualified.append({"cut": cut, "n": len(chosen), "prior_improvement_pct": gain,
                                  "worst_month_out_net_pct": min(net for _, _, net in omissions)})
    return {"n": size, "settled_months": len(months),
            "rule": max(qualified, key=lambda rule: (rule["worst_month_out_net_pct"], rule["n"], -rule["cut"]), default=None)}


def monthly(rows, field="probability", floors=FLOORS):
    choices, audit = [], []
    for month, candidates in rows.groupby("block_start", sort=True):
        prior = rows.loc[(rows.complete_at + 2 * cash.BOUNDARY).lt(month) & rows.signal_at.ge(month - LOOKBACK)]
        for (state, side, original), offered in candidates.groupby(["market_regime", "verdict", ORIGINAL]):
            same_side = prior.loc[prior.verdict.eq(side) & prior[ORIGINAL].eq(original)]
            local = same_side.loc[same_side.market_regime.eq(state)]
            evidence = fit_cut(local, field, floors)
            scope, known = "regime_direction", local
            if evidence["n"] < MIN_CALIBRATION:
                evidence = fit_cut(same_side, field, floors)
                scope, known = "direction", same_side
            if evidence["rule"] is not None:
                selected = offered.loc[offered[field].ge(evidence["rule"]["cut"])]
                choices.append(selected)
            else:
                selected = offered.iloc[:0]
            audit.append({"month_kst": month.isoformat(), "latest_fit_settlement_kst": known.complete_at.max().isoformat() if len(known) else None,
                          "market_regime": state, "direction": side, "original_calendar": bool(original), "scope": scope,
                          "offered": len(offered), "selected": len(selected), **evidence})
    return (pd.concat(choices) if choices else rows.iloc[:0]), audit


def sample_report(rows):
    results = {}
    for (side, state), view in rows.groupby(["verdict", "market_regime"]):
        results[f"{state}/{side}"] = rank_diagnostics(view)
    return {"all_candidates": rank_diagnostics(rows), "by_regime_and_side": results,
            "one_position_by_floor": {
                f"{floor:g}": profit_stat(BOOK(rows.loc[rows.probability.ge(floor)])) for floor in FLOORS}}


def equal_count(book):
    def top(field):
        ranked = book.sort_values([field, "timestamp", "ticker"], ascending=[False, True, True], kind="stable")
        groups = ranked.groupby(list(CONTEXT), sort=False)
        return ranked.loc[groups.cumcount().lt((groups.ticker.transform("size") + 1) // 2)]

    reference = top("probability")
    results = {}
    for field in SCORES[1:]:
        challenger = top(field)
        pd.testing.assert_series_equal(challenger.groupby(list(CONTEXT)).size(), reference.groupby(list(CONTEXT)).size())
        months = sorted(reference.block_start.unique())
        delta = float(challenger.net_pct.sum() - reference.net_pct.sum())
        omit = {}
        for month in months:
            before = reference.loc[reference.block_start.ne(month), "net_pct"]
            after = challenger.loc[challenger.block_start.ne(month), "net_pct"]
            omit[month.isoformat()] = {"net_delta_pct": float(after.sum() - before.sum()),
                                      "fewer_losses": bool(after.le(0.).sum() < before.le(0.).sum())}
        results[field] = {"same_count_top_scores": profit_stat(challenger), "net_delta_vs_probability_pct": delta,
                          "fewer_losses": bool(challenger.net_pct.le(0.).sum() < reference.net_pct.le(0.).sum()),
                          "omitting_each_month": omit}
    return {"from_same_nonoverlapping_55_slots": len(book), "top_probability": profit_stat(reference), "alternatives": results}


def register_paper(path=forward.PLAN):
    data = OUTPUT.read_bytes()
    report = json.loads(data)
    evidence_hash = sha256(data).hexdigest()
    if path.is_file():
        existing = json.loads(path.read_bytes())
        if existing["research_sha256"] != evidence_hash or existing["trial_revision"] != forward.signature(existing):
            raise ValueError("The previously registered trial must retain its frozen research and registration time")
        return existing
    rows = pd.DataFrame(report["verified_rank_ledger"])
    if len(rows) != report["exact_verified"]:
        raise ValueError("The direction replay requires every verified outcome")
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        rows[key] = pd.to_datetime(rows[key])
    eligible = rows.loc[rows.probability.ge(TARGET)]
    chosen, _ = monthly(eligible, "direction_probability", DIRECTION_FLOORS)
    registered = cash.recent.kst_now()
    month = registered.to_period("M").start_time
    tested = chosen.loc[chosen.signal_at.dt.year.eq(month.year)]
    control = eligible.loc[eligible.signal_at.dt.year.eq(month.year)]
    result = observed_target(BOOK(tested).net_pct)
    omissions = {}
    for omitted in sorted(tested.block_start.unique()):
        net = BOOK(tested.loc[tested.block_start.ne(omitted)]).net_pct
        benchmark = BOOK(control.loc[control.block_start.ne(omitted)]).net_pct
        omissions[omitted.isoformat()] = {**observed_target(net), "delta_vs_fixed_55_pct": float(net.sum() - benchmark.sum())}
    if (result["n"] < MIN_CALIBRATION or not result["meets_55_and_positive_net_in_this_sample"] or len(omissions) < 3
            or not all(proof["meets_55_and_positive_net_in_this_sample"] and proof["delta_vs_fixed_55_pct"] > 0.
                       for proof in omissions.values())):
        raise ValueError("The time-ordered directional replay does not support prospective observation")
    earlier = eligible.loc[eligible[ORIGINAL] & (eligible.complete_at + 2 * cash.BOUNDARY).lt(month)
                            & eligible.signal_at.ge(month - LOOKBACK)]
    model = forward.funding.combined.load()
    if model is None:
        raise ValueError("The conditional trial needs the registered combined paper model")
    plans = forward.funding.load_plans(model)
    active = next((candidate["metadata"] for candidate in plans.values() if candidate["metadata"]["month_kst"] == month.isoformat()), None)
    if active is None:
        raise ValueError("The conditional trial needs a funding model for the current month")
    decisions = {}
    for side in forward.funding.audit.SIDES:
        side_rows = earlier.loc[earlier.verdict.eq(side)]
        pooled = fit_cut(side_rows, "direction_probability", DIRECTION_FLOORS)
        for state in forward.funding.audit.REGIMES:
            local = fit_cut(side_rows.loc[side_rows.market_regime.eq(state)], "direction_probability", DIRECTION_FLOORS)
            scope, proof = ("regime_direction", local) if local["n"] >= MIN_CALIBRATION else ("direction", pooled)
            decisions[f"{state}/{side}"] = {"scope": scope, **proof}
    config = {"status": "paper_observation", "registered_at_kst": registered.isoformat(), "month_kst": month.isoformat(),
              "combined_revision": model["metadata"]["revision"], "funding_revision": active["revision"],
              "research_sha256": evidence_hash, "raw_win_floor": TARGET, "fee_per_side": report["fee_per_side"],
              "slippage_per_side": report["slippage_per_side"], "entry_delay_minutes": report["modeled_entry_delay_minutes"],
              "hold_minutes": report["hold_minutes"], "decisions": decisions, "past_only_year": month.year,
              "past_only_portfolio": result, "past_only_omitting_each_sampled_month": omissions,
              "latest_fitting_settlement_kst": earlier.complete_at.max().isoformat()}
    config["trial_revision"] = forward.signature(config)
    write_json(path, config)
    return config


def main(proposal_cache, expanded_cache):
    hashes, archive = candidates(proposal_cache, expanded_cache)
    if not archive.index.is_unique:
        raise ValueError("There must be at most one offered candidate for each clock, regime and direction")
    paths, coverage = cash.archive.BRACKETS.minute_paths(archive)
    prices = {key: (tape[0, 0], tape[-1, 3]) for key, (tape, _) in paths.items()}
    observed = min(cash.recent.kst_now(), cash.recent.movement.exchange_clock())
    checked = cash.audit(archive, prices, observed, archived=True)
    exact = checked.all_in_net_pct.notna() & checked.mark_open_estimates.eq(0)
    known = checked.loc[exact].assign(price_net_pct=checked.loc[exact, "net_pct"], net_pct=checked.loc[exact, "all_in_net_pct"])
    eligible = known.loc[known.probability.ge(TARGET)]
    chosen, receipts = monthly(eligible)
    direction_chosen, direction_receipts = monthly(eligible, "direction_probability", DIRECTION_FLOORS)
    recent_file = cash.OUTPUT.read_bytes()
    cash_report = json.loads(recent_file)
    current = pd.DataFrame(cash_report["recent_receipts"]).dropna(subset=["all_in_net_pct"]).assign(
        net_pct=lambda rows: rows.all_in_net_pct)
    if known.complete_at.max() >= pd.to_datetime(current.signal_at).min():
        raise ValueError("Recent settlements must begin after the last archived position")
    report = {}
    for year, rows in known.groupby(known.signal_at.dt.year):
        arms = {"fixed_55": rows.loc[rows.probability.ge(TARGET)], "past_only_context": chosen.loc[chosen.signal_at.dt.year.eq(year)],
                "past_only_direction_probability": direction_chosen.loc[direction_chosen.signal_at.dt.year.eq(year)]}
        baseline = BOOK(arms["fixed_55"])
        report[str(year)] = {
            "all_calendars": sample_report(rows),
            "original_calendar": sample_report(rows.loc[rows[ORIGINAL]]),
            "restored_calendar": sample_report(rows.loc[~rows[ORIGINAL]]),
            "equal_count": equal_count(baseline),
            "equal_count_by_regime_and_side": {f"{state}/{side}": equal_count(view)
                                              for (state, side), view in baseline.groupby(["market_regime", "verdict"])},
            "portfolio_with_one_position": {name: {**profit_stat(BOOK(book)),
                        "by_regime_and_side": {f"{k[0]}/{k[1]}": profit_stat(view)
                                               for k, view in BOOK(book).groupby(["market_regime", "verdict"])}}
                                            for name, book in arms.items()},
        }
        print(year, {name: (value["n"], value["wins"], round(value["sum_net_pct"], 2))
                     for name, value in report[str(year)]["portfolio_with_one_position"].items()}, flush=True)
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime", "verdict", "ticker", "contract", ORIGINAL,
              *SCORES, "price_net_pct", "net_pct", "funding_pct", "payments_while_open"]
    ledger = known[fields].copy()
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        ledger[key] = ledger[key].map(pd.Timestamp.isoformat)
    write_json(OUTPUT, {"references": hashes, "recent_cashflow_sha256": sha256(recent_file).hexdigest(),
                        "modeled_entry_delay_minutes": cash_report["entry_delay_minutes"], "hold_minutes": cash_report["hold_minutes"],
                        "fee_per_side": cash_report["fee_per_side"], "slippage_per_side": cash_report["slippage_per_side"],
                        "offered": len(archive), "exact_verified": len(known), "quote_coverage": coverage,
                        "missing_or_estimated": cash.receipts(checked.loc[~exact]), "annual": report,
                        "monthly_decisions": {"probability": receipts, "direction_probability": direction_receipts},
                        "verified_rank_ledger": ledger.to_dict("records"),
                        "recent_independent": {f"{floor:g}": profit_stat(current.loc[current.probability.ge(floor)]) for floor in FLOORS},
                        "long_diagnostic_floor": LONG_DIAGNOSTIC_FLOOR, "admission_floor": TARGET,
                        "protocol": ("Select the best previously frozen candidate separately on each side of each historical clock. "
                                     "Audit exact traded-minute paths and actual cash payments. Compare candidate score order within "
                                     "the same month, regime, side and calendar. The equal-count diagnosis retains the top half "
                                     "of the same already booked slots in each group without refilling vacated slots. It is an "
                                     "offline rank comparison. Lower-scored longs supply diagnosis only. "
                                     "Fit each entry threshold only to fully settled earlier observations from the same calendar "
                                     "and side, using regime evidence when it meets the minimum sample. Require the chosen "
                                     "threshold to preserve a 55% net win rate and positive net after removal of each prior "
                                     "month. The conditional-direction arm still needs the original 55% trade-win probability. "
                                     "Compare against the 55% strategy in one four-hour slot. Keep the distinct recent "
                                     "holdout in fixed-threshold diagnostics without using it in training.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path)
    parser.add_argument("--expanded-cache", type=Path)
    parser.add_argument("--register-paper", action="store_true")
    args = parser.parse_args()
    if args.register_paper:
        plan = register_paper()
        print("Conditional-direction trial registered", plan["registered_at_kst"], plan["trial_revision"], flush=True)
    elif args.proposal_cache is None or args.expanded_cache is None:
        parser.error("--proposal-cache and --expanded-cache are required for research")
    else:
        main(args.proposal_cache, args.expanded_cache)
