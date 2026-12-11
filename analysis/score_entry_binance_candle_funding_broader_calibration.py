"""Recalibrate Binance entry probabilities against exact four-hour net outcomes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import score_entry_binance_candle_funding_realized_scores as realized
from score_entry_context import FEE, SLIP
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


OUTPUT = realized.OUTPUT.with_stem("score_entry_binance_candle_funding_broader_calibration")
CASH = realized.cash
BOOK = realized.BOOK
ACTION = ["signal_at", "contract", "verdict"]
RECEIPT_FIELDS = ["price_net_pct", "all_in_net_pct", "mark_open_estimates", "funding_pct", "payments_while_open"]
LONG_FLOOR, SHORT_FLOOR = .40, .45
LOOKBACK = pd.DateOffset(months=18)
HOLDOUT = pd.Timestamp("2026-01-01")
PRIOR_WEIGHT = 24
MIN_LOCAL = 12
SCORES = ("probability", "direction_probability")
CUTS = (.55, .575, .60, .625, .65)
SETTLEMENT_LAG = CASH.OUTSIDE


def action_index(receipts):
    keyed = receipts.set_index(ACTION)
    if not keyed.index.is_unique:
        raise ValueError("A funded action cannot have duplicate receipts")
    return keyed


def ledger_records(source, candidates):
    if source["exact_verified"] != len(source["verified_rank_ledger"]):
        raise ValueError("The existing cashflow proof has an incomplete ledger")
    prices = pd.DataFrame(source["verified_rank_ledger"]).rename(columns={"net_pct": "all_in_net_pct"})
    prices = prices.assign(signal_at=pd.to_datetime(prices.signal_at), mark_open_estimates=0)
    return action_index(prices)[RECEIPT_FIELDS].reindex(candidates)


def load_outcomes(proposals, expanded, cache_path):
    references, ledger = realized.candidates(proposals, expanded, long_floor=LONG_FLOOR, short_floor=SHORT_FLOOR)
    source_bytes = realized.OUTPUT.read_bytes()
    source = json.loads(source_bytes)
    if (references != source["references"] or (source["fee_per_side"], source["slippage_per_side"]) != (FEE, SLIP)
            or (source["modeled_entry_delay_minutes"], source["hold_minutes"]) != (5, 240)):
        raise ValueError("The broader panel must retain the original cost and score archive")
    fingerprint = {**references, "verified_scores_sha256": sha256(source_bytes).hexdigest(),
                   "candidate_panel_sha256": sha256(ledger.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()}
    actions = pd.MultiIndex.from_frame(ledger[ACTION])
    if not actions.is_unique or not ledger.index.is_unique:
        raise ValueError("Each frozen side needs a single instrument per clock")
    earlier = ledger_records(source, actions).set_axis(ledger.index)
    if cache_path.is_file():
        saved = json.loads(cache_path.read_bytes())
        if saved["references"] != fingerprint:
            raise ValueError("Use a new outcome cache for a changed candidate panel")
    else:
        missing = ledger.loc[earlier.all_in_net_pct.isna()]
        paths, coverage = CASH.archive.BRACKETS.minute_paths(missing)
        prices = {key: (tape[0, 0], tape[-1, 3]) for key, (tape, _) in paths.items()}
        clock = min(CASH.recent.kst_now(), CASH.recent.movement.exchange_clock())
        checked = CASH.audit(missing, prices, clock, archived=True)
        saved = {"references": fingerprint, "observed_at_kst": clock.isoformat(), "minute_coverage": coverage,
                 "new_receipts": CASH.receipts(checked)}
        write_json(cache_path, saved)
    added = pd.DataFrame(saved["new_receipts"])
    if not added.empty:
        added = added.assign(signal_at=pd.to_datetime(added.signal_at), price_net_pct=added.net_pct)
        added = action_index(added).reindex(actions).set_axis(ledger.index)
        full = earlier.combine_first(added[earlier.columns])
    else:
        full = earlier
    checked = full.mark_open_estimates.eq(0) & full.all_in_net_pct.notna()
    if not np.allclose(full.loc[checked, "price_net_pct"], ledger.loc[checked, "net_pct"], rtol=0., atol=1e-10):
        raise ValueError("The funding receipts and frozen four-hour entry/exit prices disagree")
    evidence = {"offered": len(ledger), "existing_exact": int(earlier.all_in_net_pct.notna().sum()),
                "exact": int(checked.sum()), "unknown": len(ledger) - int(checked.sum()),
                "by_year": {str(year): {"offered": len(available), "exact": int(available.sum())}
                            for year, available in checked.groupby(ledger.signal_at.dt.year)},
                "observed_at_kst": saved["observed_at_kst"], "minute_coverage": saved["minute_coverage"],
                "receipt_errors": pd.DataFrame(saved["new_receipts"]).get("error", pd.Series(dtype=object)).dropna().value_counts().to_dict()}
    return ledger.assign(price_net_pct=ledger.net_pct, net_pct=full.all_in_net_pct.where(checked),
                         funding_pct=full.funding_pct.where(checked), payments_while_open=full.payments_while_open.where(checked)), fingerprint, evidence


def recent(rows, boundary):
    return rows.loc[rows.signal_at.ge(boundary - LOOKBACK) & (rows.complete_at + SETTLEMENT_LAG).lt(boundary)]


def fit_curve(settled, score):
    return IsotonicRegression(out_of_bounds="clip").fit(settled[score], settled.net_pct.gt(0.))


def forecast(ledger, score):
    parts, receipts = [], []
    for month, upcoming in ledger.groupby("block_start", sort=True):
        prior = recent(ledger, month).dropna(subset=["net_pct"])
        forecasts = upcoming.assign(calibrated=np.nan)
        fits = {}
        for side, candidates in upcoming.groupby("verdict"):
            history = prior.loc[prior.verdict.eq(side)]
            pooled = BOOK(history)
            if len(pooled) < PRIOR_WEIGHT or pooled[score].nunique() < 2:
                continue
            model = fit_curve(pooled, score)
            for state, offered in candidates.groupby("market_regime"):
                local = BOOK(history.loc[history.market_regime.eq(state)])
                p = model.predict(offered[score])
                context_supported = len(local) >= MIN_LOCAL and local[score].nunique() >= 2
                if context_supported:
                    weight = len(local) / (len(local) + PRIOR_WEIGHT)
                    p = (1 - weight) * p + weight * fit_curve(local, score).predict(offered[score])
                order = np.argsort(offered[score].to_numpy(), kind="stable")
                if (np.diff(p[order]) < -1e-12).any():
                    raise ValueError("A stronger score reduced the estimated win probability in the same context")
                forecasts.loc[offered.index, "calibrated"] = p
                used = max(pooled.complete_at.max(), local.complete_at.max()) if context_supported else pooled.complete_at.max()
                fits[f"{state}/{side}"] = {"side_slots": len(pooled), "local_slots": len(local),
                                            "local_used": bool(context_supported), "last_exit_kst": used.isoformat()}
        parts.append(forecasts)
        receipts.append({"month_kst": month.isoformat(), "fits": fits})
    return pd.concat(parts).sort_index(), receipts


def execute(rows, score):
    best = realized.overlap.rank.best(rows, score)
    return BOOK(best, score=score)


def quality(booked):
    known = booked.loc[booked.net_pct.notna()]
    verified = realized.profit_stat(known)
    wins = known.loc[known.net_pct.gt(0.), "net_pct"]
    average_win = float(wins.mean()) if len(wins) else None
    average_loss = verified["mean_loss_pct"]
    breakeven = (100 * -average_loss / (average_win - average_loss)
                 if average_win is not None and average_loss is not None else None)
    return {"booked": len(booked), "unverified": int(booked.net_pct.isna().sum()),
            "verified": {**verified, "mean_win_pct": average_win, "breakeven_win_pct_at_observed_payoffs": breakeven}}


def qualifies(result):
    return result["unverified"] == 0 and bool(result["verified"]["meets_55_and_positive_net_in_this_sample"])


def rule_history(prior):
    base = prior.loc[prior.probability.ge(TARGET)]
    control = execute(base, "probability")
    months = sorted(prior.block_start.unique())
    qualified = []
    for cut in CUTS:
        arm = prior.loc[prior.calibrated.ge(cut)]
        fill = execute(arm, "calibrated")
        if len(fill) < MIN_CALIBRATION or fill.block_start.nunique() < 3 or not qualifies(quality(fill)):
            continue
        overall = float(fill.net_pct.sum() - control.net_pct.sum())
        if overall <= 0. or control.net_pct.isna().any():
            continue
        omissions = []
        for month in months:
            omitted = execute(arm.loc[arm.block_start.ne(month)], "calibrated")
            baseline = execute(base.loc[base.block_start.ne(month)], "probability")
            delta = float(omitted.net_pct.sum() - baseline.net_pct.sum())
            omissions.append(delta if qualifies(quality(omitted)) and not baseline.net_pct.isna().any() else 0.)
        if min(omissions) > 0.:
            qualified.append({"cut": cut, "trades": len(fill), "net_delta_pct": overall,
                              "worst_omission_delta_pct": min(omissions)})
    return max(qualified, key=lambda item: (item["worst_omission_delta_pct"], item["trades"], -item["cut"]), default=None)


def walk(scored, *, holdout=HOLDOUT):
    additions, receipts = [], []
    for month, future in scored.loc[scored.signal_at.ge(holdout)].groupby("block_start", sort=True):
        prior = recent(scored, month).dropna(subset=["calibrated"])
        forecasts = {}
        for side, batch in future.groupby("verdict"):
            history = prior.loc[prior.verdict.eq(side)]
            fallback = rule_history(history)
            for state, offered in batch.groupby("market_regime"):
                local = history.loc[history.market_regime.eq(state)]
                eligible = execute(local.loc[local.calibrated.ge(TARGET)], "calibrated")
                use_local = len(eligible) >= MIN_CALIBRATION and eligible.block_start.nunique() >= 3
                rule = rule_history(local) if use_local else fallback
                admitted = offered.iloc[:0] if rule is None else offered.loc[offered.calibrated.ge(rule["cut"])]
                additions.append(admitted)
                forecasts[f"{state}/{side}"] = {"scope": "regime_and_side" if use_local else "side",
                                                "local_history_above_55": len(eligible), "rule": rule, "admitted": len(admitted)}
        receipts.append({"month_kst": month.isoformat(), "last_prior_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "contexts": forecasts})
    return (pd.concat(additions) if additions else scored.iloc[:0]), receipts


def compare(eligible, score, control):
    booked = execute(eligible, score)
    before = execute(control, "probability")
    sample = quality(booked)
    delta = float(booked.net_pct.sum() - before.net_pct.sum())
    months = sorted(set(booked.block_start) | set(before.block_start))
    omissions = {}
    for month in months:
        kept = execute(eligible.loc[eligible.block_start.ne(month)], score)
        benchmark = execute(control.loc[control.block_start.ne(month)], "probability")
        stats = quality(kept)
        omissions[month.isoformat()] = {"outcome": stats, "net_delta_pct": float(kept.net_pct.sum() - benchmark.net_pct.sum()),
                                        "full_comparison": int(benchmark.net_pct.isna().sum()) == 0}
    passed = (booked.block_start.nunique() >= 3 and len(booked) >= MIN_CALIBRATION and qualifies(sample)
              and not before.net_pct.isna().any() and delta > 0.
              and all(qualifies(item["outcome"]) and item["full_comparison"] and item["net_delta_pct"] > 0.
                      for item in omissions.values()))
    return {**sample, "net_delta_vs_fixed_55_pct": delta, "omitting_each_month": omissions,
            "passed_vs_fixed_55": bool(passed), "booked_below_original_55": quality(booked.loc[booked.probability.lt(TARGET)]),
            "by_regime_and_side": {f"{state}/{side}": quality(rows) for (state, side), rows in booked.groupby(["market_regime", "verdict"])}}


def direction_order(held):
    edges = [LONG_FLOOR, .45, .50, TARGET, .60, .65, .70, 1.01]
    comparable = held.dropna(subset=["net_pct", "calibrated"])
    known = execute(comparable, "probability")
    brier = {field: float(((known[field] - known.net_pct.gt(0.)) ** 2).mean()) if len(known) else None
             for field in ("probability", "calibrated")}
    return {"matched_outcomes": len(comparable), "nonoverlapping_matched_outcomes": len(known),
            "same_slot_brier": brier,
            "score_order": {field: score_win_order(comparable, field, ("market_regime", "verdict", realized.ORIGINAL, "block_start"))
                            for field in (*SCORES, "calibrated")},
            "raw_bands": {str(band): quality(execute(group, "probability")) for band, group in
                          held.groupby(pd.cut(held.probability, edges, right=False), observed=True)}}


def main(ledger, refs, proof):
    held = ledger.loc[ledger.signal_at.ge(HOLDOUT)]
    fixed = held.loc[held.probability.ge(TARGET)]
    results = {"fixed_55": quality(execute(fixed, "probability"))}
    for score in SCORES:
        ratings, fits = forecast(ledger, score)
        prospective, decisions = walk(ratings)
        held_ratings = ratings.loc[ratings.signal_at.ge(HOLDOUT)]
        all_above = held_ratings.loc[held_ratings.calibrated.ge(TARGET)]
        results[score] = {"calibrated_55_diagnostic": compare(all_above, "calibrated", fixed),
                          "validated_cut": compare(prospective, "calibrated", fixed),
                          "score_order": direction_order(held_ratings),
                          "score_order_by_regime_and_side": {f"{state}/{side}": direction_order(group)
                                                            for (state, side), group in held_ratings.groupby(["market_regime", "verdict"])},
                          "monthly_fits": fits, "monthly_entry_decisions": decisions}
        print(score, {name: (results[score][name]["booked"], results[score][name]["verified"]["wins"],
                            round(results[score][name]["verified"]["sum_net_pct"], 2))
                      for name in ("calibrated_55_diagnostic", "validated_cut")}, flush=True)
    write_json(OUTPUT, {"references": refs, "funding_coverage": proof, "holdout_start_kst": HOLDOUT.isoformat(),
                        "minimum_research_scores": {"LONG": LONG_FLOOR, "SHORT": SHORT_FLOOR},
                        "win_floor": TARGET, "fee_per_side": FEE, "slippage_per_side": SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                        "lookback_months": LOOKBACK.kwds["months"], "outcome_lag_hours": int(SETTLEMENT_LAG / pd.Timedelta(hours=1)),
                        "results": results,
                        "protocol": ("Fit a nondecreasing probability by side and blend with the local regime fit when supported. "
                                     "Use only funded outcomes known by each KST month boundary. Qualify the entry floor using "
                                     "previous out-of-time predictions, at least three months of fills, and profitable fixed-55 "
                                     "improvement after leaving out each month. Keep unknown future cashflows unverified without "
                                     "refilling historical slots. One position per portfolio. Each trade uses the original "
                                     "instrument on its side and the same modeled costs, price path and four-hour hold.")})


def argument_parser(description=__doc__, *, include_audit_only=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--funding-cache", type=Path, required=True)
    if include_audit_only:
        parser.add_argument("--audit-only", action="store_true")
    return parser


def arguments(description=__doc__, *, include_audit_only=True):
    return argument_parser(description, include_audit_only=include_audit_only).parse_args()


if __name__ == "__main__":
    args = arguments()
    ledger, refs, proof = load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    print(json.dumps(proof, ensure_ascii=False), flush=True)
    if not args.audit_only:
        main(ledger, refs, proof)
