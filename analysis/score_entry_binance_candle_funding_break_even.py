"""Estimate a funded break-even win probability from earlier out-of-time scores."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_market_transition as transition
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_break_even")
FIRST_TEST = pd.Timestamp("2025-01-01")
SCORE_BANDWIDTH = .10
MIN_PER_OUTCOME = 4
MODES = {"side_payoffs": "side_edge", "regime_side_payoffs": "local_edge"}
PAYOFFS = ("gain", "loss")


def expected_payoffs(history, offered):
    columns = [f"{scope}_{payoff}" for scope in ("side", "local") for payoff in PAYOFFS]
    if len(history) < MIN_CALIBRATION:
        return pd.DataFrame(np.nan, index=offered.index, columns=columns)
    previous_score = history.calibrated.to_numpy()
    distance = (offered.calibrated.to_numpy()[:, None] - previous_score) / SCORE_BANDWIDTH
    weight = np.exp(-.5 * distance ** 2)
    same_state = offered.market_regime.to_numpy()[:, None] == history.market_regime.to_numpy()
    estimates = pd.DataFrame(index=offered.index)
    for name, is_win in zip(PAYOFFS, (True, False), strict=True):
        outcome = history.net_pct.gt(0.).to_numpy() == is_win
        actual = history.net_pct.abs().to_numpy()[outcome]
        if len(actual) < MIN_PER_OUTCOME:
            estimates[f"side_{name}"] = np.nan
            estimates[f"local_{name}"] = np.nan
            continue
        side_weight = weight[:, outcome]
        local_weight = side_weight * same_state[:, outcome]
        side = (side_weight @ actual + MIN_CALIBRATION * actual.mean()) / (side_weight.sum(axis=1) + MIN_CALIBRATION)
        local = (local_weight @ actual + MIN_CALIBRATION * side) / (local_weight.sum(axis=1) + MIN_CALIBRATION)
        estimates[f"side_{name}"] = side
        estimates[f"local_{name}"] = local
    return estimates[columns]


def forecast(ratings):
    estimates, receipts = [], []
    for month, offered in ratings.groupby("block_start", sort=True):
        known = audit.recent(ratings, month).dropna(subset=["calibrated", "net_pct"])
        counts = {}
        for side, rows in offered.groupby("verdict"):
            prior = audit.execute(known.loc[known.verdict.eq(side)], "calibrated")
            priced = rows.join(expected_payoffs(prior, rows), validate="one_to_one")
            counts[side] = {"earlier_nonoverlapping_trades": len(prior), "earlier_wins": int(prior.net_pct.gt(0.).sum()),
                            "latest_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None}
            for kind in ("side", "local"):
                gain, loss = priced[f"{kind}_gain"], priced[f"{kind}_loss"]
                priced[f"{kind}_break_even"] = loss / (gain + loss)
                priced[f"{kind}_edge"] = priced.calibrated * gain - (1 - priced.calibrated) * loss
            estimates.append(priced)
        receipts.append({"month_kst": month.isoformat(), "payoff_examples": counts})
    return pd.concat(estimates).sort_index(), receipts


def choose(prior, edge):
    comparison = prior.loc[prior.probability.ge(TARGET)]
    eligible = prior.loc[prior[edge].gt(0.) & prior.calibrated.ge(TARGET)]
    choices = []
    for cut in audit.CUTS:
        passing = eligible.loc[eligible.calibrated.ge(cut)]
        booked = audit.execute(passing, "calibrated")
        if len(booked) < MIN_CALIBRATION or booked.block_start.nunique() < 3 or not audit.qualifies(audit.quality(booked)):
            continue
        result = audit.compare(passing, "calibrated", comparison)
        if result["passed_vs_fixed_55"]:
            worst = min(item["net_delta_pct"] for item in result["omitting_each_month"].values())
            choices.append((worst, len(booked), -cut))
    if not choices:
        return None
    worst, n, negative_cut = max(choices)
    return {"cut": -negative_cut, "prior_trades": n, "worst_omission_net_delta_pct": worst}


def walk(scored, edge):
    admitted, snapshots = [], []
    for month, offered in scored.loc[scored.signal_at.ge(FIRST_TEST)].groupby("block_start", sort=True):
        history = audit.recent(scored, month).dropna(subset=["calibrated", "net_pct"])
        decisions = {}
        for side, rows in offered.groupby("verdict"):
            earlier = history.loc[history.verdict.eq(side)]
            fallback = choose(earlier, edge)
            for state, candidates in rows.groupby("market_regime"):
                local = earlier.loc[earlier.market_regime.eq(state)]
                local_slots = audit.execute(local.loc[local.calibrated.ge(TARGET) & local[edge].gt(0.)], "calibrated")
                use_local = len(local_slots) >= MIN_CALIBRATION and local_slots.block_start.nunique() >= 3
                rule = choose(local, edge) if use_local else fallback
                picked = candidates.loc[candidates.calibrated.ge(rule["cut"]) & candidates[edge].gt(0.)] if rule else candidates.iloc[:0]
                admitted.append(picked)
                decisions[f"{state}/{side}"] = {"evidence_scope": "regime_side" if use_local else "side", "rule": rule,
                                                 "local_earlier_eligible_trades": len(local_slots), "admitted": len(picked)}
        snapshots.append({"month_kst": month.isoformat(), "latest_known_exit_kst": history.complete_at.max().isoformat() if len(history) else None,
                          "decisions": decisions})
    return (pd.concat(admitted) if admitted else scored.iloc[:0]), snapshots


def evaluate(scored, earlier_report):
    picks, receipts = {}, {}
    for mode, edge in MODES.items():
        picks[mode], receipts[mode] = walk(scored, edge)
    annual = {}
    for year, rows in scored.loc[scored.signal_at.ge(FIRST_TEST)].groupby(scored.signal_at.dt.year):
        base = rows.loc[rows.probability.ge(TARGET)]
        calibrated = rows.loc[rows.calibrated.ge(TARGET)]
        control = audit.compare(calibrated, "calibrated", base)
        if year == audit.HOLDOUT.year:
            previous = earlier_report["results"]["probability"]["calibrated_55_diagnostic"]
            if (control["booked"], control["verified"]["wins"]) != (previous["booked"], previous["verified"]["wins"]) or not np.isclose(
                    control["verified"]["sum_net_pct"], previous["verified"]["sum_net_pct"], rtol=0., atol=1e-10):
                raise ValueError("The broader score benchmark must be reproduced before testing payoff gates")
        modes = {}
        for mode, edge in MODES.items():
            eligible = calibrated.loc[calibrated[edge].gt(0.)]
            chosen = picks[mode].loc[picks[mode].signal_at.dt.year.eq(year)]
            kept = audit.execute(eligible, "calibrated")
            exact = rows.dropna(subset=["net_pct", edge])
            # Booking replaces the ledger index with a clock/regime index. Match on the settled action instead.
            actions = pd.MultiIndex.from_frame(kept[audit.ACTION])
            matched = rows.loc[pd.MultiIndex.from_frame(rows[audit.ACTION]).isin(actions)]
            same_count = transition.same_count(rows, mode, filter_rule=lambda *_: matched)
            if same_count["selected"]["booked"] != len(kept):
                raise ValueError("The equal-count comparison must reproduce every booked contract and side")
            modes[mode] = {"gate_at_calibrated_55": audit.compare(eligible, "calibrated", base),
                           "same_count_vs_raw_signal": same_count,
                           "validated_adaptive_cut": audit.compare(chosen, "calibrated", base),
                           "predicted_payoff_score_order": score_win_order(exact, edge, ("block_start", "market_regime", "verdict"))}
        annual[str(year)] = {"fixed_raw_55": audit.quality(audit.execute(base, "probability")),
                             "fixed_calibrated_55": control, "risk_gates": modes,
                             "by_regime_and_side": {f"{state}/{side}": {
                                 "exact_offers": int(cell.net_pct.notna().sum()),
                                 "calibrated_at_least_55": audit.quality(audit.execute(cell.loc[cell.calibrated.ge(TARGET)], "calibrated")),
                                 "also_positive_local_edge": audit.quality(audit.execute(cell.loc[cell.calibrated.ge(TARGET) & cell.local_edge.gt(0.)], "calibrated"))}
                                 for (state, side), cell in rows.groupby(["market_regime", "verdict"])}}
    return annual, receipts


def main(args):
    source = audit.OUTPUT.read_bytes()
    previous = json.loads(source)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != previous["references"] or tuple(previous[field] for field in settings) != (audit.FEE, audit.SLIP, 5, 240):
        raise ValueError("Require the earlier verified calibration cohort and exact 4-hour cost basis")
    scores, _ = audit.forecast(ledger, "probability")
    rated, payoff_history = forecast(scores)
    annual, monthly = evaluate(rated, previous)
    write_json(OUT, {"references": refs, "source_calibration_sha256": sha256(source).hexdigest(), "exact_funding_coverage": coverage,
                     **{field: previous[field] for field in settings}, "win_floor": TARGET, "score_bandwidth": SCORE_BANDWIDTH,
                     "payoff_history": payoff_history, "adaptive_thresholds": monthly, "annual": annual,
                     "protocol": ("Keep the prior out-of-time calibrated score. Estimate conditional gain/loss sizes from earlier exact, "
                         "nonoverlapping outcomes with nearby calibrated scores. Shrink local regime evidence to the same side. "
                         "Require positive modeled net and calibrated win probability of at least 55%; learn tighter cuts only "
                         "where prior results beat raw scoring even after omitting each month.")})
    print("2026 payoff gates", {mode: (entry["gate_at_calibrated_55"]["booked"], entry["gate_at_calibrated_55"]["verified"]["wins"],
                                         entry["gate_at_calibrated_55"]["verified"]["sum_net_pct"], entry["validated_adaptive_cut"]["booked"])
                                for mode, entry in annual["2026"]["risk_gates"].items()}, flush=True)


if __name__ == "__main__":
    main(audit.argument_parser(__doc__, include_audit_only=False).parse_args())
