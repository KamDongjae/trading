"""Replay a frozen BTC side decision and walk forward regime-specific admission cuts."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_btc_direction_paper as direction
import score_entry_binance_candle_btc_payoff_paper as paper
import score_entry_binance_candle_calibrated_paper as baseline
import score_entry_binance_candle_funded_btc_payoff_holdout as holdout
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


MODEL = paper.model
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funded_btc_direction_holdout")
CONTEXT = ["market_regime", "verdict"]
CUTS = (.45, .475, .50, .525, *MODEL.AUDIT.CUTS)


def forecasts(rows, params):
    with threadpool_limits(limits=1):
        btc = MODEL.btc.ordered.score(rows, params, "pooled_beta", design_fn=MODEL.BTC_SCORE)
    long = rows.verdict.eq("LONG")
    if not np.allclose(rows.net_pct, rows.long_net.where(long, rows.short_net), rtol=0., atol=1e-10):
        raise ValueError("The original direction needs its exact four-hour return")
    return rows.assign(p_long=rows.p_calibrated_long, p_short=rows.p_calibrated_short,
                       probability=rows.p_calibrated_long.where(long, rows.p_calibrated_short),
                       btc_probability=btc.p_calibrated_long.where(long, btc.p_calibrated_short),
                       btc_long_probability=btc.p_calibrated_long, btc_short_probability=btc.p_calibrated_short)


def exact_holdout(source):
    rows = pd.DataFrame(source["settled_orders"])
    sealed = source["sealed"]["above_55"] + source["sealed"]["below_55"]
    sealed_fields = sorted(sealed, key=lambda order: order["signal_at"])
    settled_fields = rows.sort_values("signal_at")[holdout.FIELDS].to_dict("records")
    if (source["status"] != "settled" or len(rows) != source["funding_coverage"]["exact_funding"]
            or holdout.TRANSFER.proof_hash(source["sealed"]) != source["seal_sha256"] or settled_fields != sealed_fields):
        raise ValueError("The holdout forecasts and priced contract clocks must match the original seal")
    for field in ("signal_at", "timestamp", "complete_at", "block_start"):
        rows[field] = pd.to_datetime(rows[field], format="ISO8601")
    return rows.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})


def held_out(source, params):
    rows = exact_holdout(source)
    covered, missing = MODEL.btc.attach(rows)
    if not missing.empty:
        raise ValueError("The exact holdout must retain its original closed Bitcoin inputs")
    result = forecasts(covered, params)
    if not np.allclose(result.btc_probability, covered.probability, rtol=0., atol=1e-10):
        raise ValueError("The same-side BTC probabilities must reproduce the published scores")
    return result


def choose(earlier, cuts):
    frontier = MODEL.btc.SELECT.frontier
    if not MODEL.JOINT.concordance(earlier)["ordering_supported"]:
        return None
    valid = []
    for cut in cuts:
        kept = earlier.loc[earlier.probability.ge(cut)]
        if frontier.robust_at_cost(kept):
            total = kept.net_pct.sum()
            worst = float(total - kept.groupby("block_start").net_pct.sum().max())
            valid.append((worst, len(kept), cut, float(kept.net_pct.gt(0.).mean())))
    if not valid:
        return None
    _, count, cut, win = max(valid)
    return {"cut": cut, "prior_positions": count, "prior_win_pct": 100. * win,
            "latest_prior_exit_kst": earlier.complete_at.max().isoformat()}


def walk(archive, test, cuts):
    eligible, rules = [], {}
    for month, group in test.groupby("block_start"):
        earlier = MODEL.AUDIT.recent(archive, month)
        for context, offers in group.groupby(CONTEXT):
            state, side = context
            pool = earlier.loc[earlier.market_regime.eq(state) & earlier.verdict.eq(side)]
            decision = choose(pool, cuts)
            if decision is not None:
                rules.setdefault(month.isoformat(), {})["/".join(context)] = decision
                eligible.append(offers.loc[offers.probability.ge(decision["cut"])])
    return pd.concat(eligible).sort_values("timestamp") if eligible else test.iloc[:0], rules


def test_scope(archive, rows):
    preferred = direction.preferred_side(rows)
    walk_forward = {}
    for name, cuts in (("existing_55_floor", MODEL.AUDIT.CUTS), ("expanded_cuts", CUTS)):
        kept, rules = walk(archive, preferred, cuts)
        walk_forward[name] = {"all": MODEL.AUDIT.quality(kept),
                              "by_regime_side": {"/".join(key): MODEL.AUDIT.quality(group)
                                                 for key, group in kept.groupby(CONTEXT)},
                              "passes_55_profit_and_omissions": MODEL.btc.SELECT.frontier.robust_at_cost(kept),
                              "prior_rules": rules}
    return {"all": direction.compare(rows),
            "by_regime": {state: direction.compare(rows.loc[rows.market_regime.eq(state)]) for state in MODEL.JOINT.CALIBRATION.STATES},
            "walk_forward": walk_forward}


def run():
    registered = paper.load(joblib.load(baseline.PLAN)["metadata"])
    paid_archive, costs, refs, _, btc_source = MODEL.inputs()
    independent_raw = holdout.OUT.read_bytes()
    paid_new = json.loads(independent_raw)
    metadata = registered["metadata"]
    if (metadata["holdout_sha256"] != sha256(independent_raw).hexdigest()
            or metadata["btc_payoff_sha256"] != sha256(MODEL.OUT.read_bytes()).hexdigest()
            or any(costs[key] != metadata[key] or paid_new[key] != costs[key] for key in paper.COSTS)):
        raise ValueError("The registered and independent reports must share the exact original costs")
    cutoff = pd.Timestamp(metadata["trained_before_kst"])
    with threadpool_limits(limits=1):
        params, _, proof = MODEL.fit(paid_archive, cutoff)
    if not np.allclose(params, registered["probability"], rtol=0., atol=1e-10) or any(metadata[key] != value for key, value in proof.items()):
        raise ValueError("The frozen score must reproduce with pre-2026 settled training data only")
    earlier = forecasts(paid_archive.loc[paid_archive.signal_at.ge(cutoff)], params)
    independent = held_out(paid_new, params)
    joined = pd.concat([earlier, independent], ignore_index=True).sort_values("timestamp")
    if (joined.timestamp.shift(-1).lt(joined.complete_at).any() or (joined.long_net.gt(0.) & joined.short_net.gt(0.)).any()
            or not joined.complete_at.sub(joined.timestamp).eq(pd.Timedelta(minutes=costs["hold_minutes"])).all()):
        raise ValueError("All evaluation clocks must be disjoint exact four-hour long/short receipts")
    archive = direction.preferred_side(earlier)
    results = {"previously_used_2026_calendars": test_scope(archive, earlier), "outside_recorded_windows": test_scope(archive, independent)}
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "score_revision": metadata["revision"],
                     "score_trained_before_kst": cutoff.isoformat(), "score_fit": proof, "sources": refs,
                     "btc_features_report_sha256": btc_source, "holdout_report_sha256": metadata["holdout_sha256"],
                     "realized_win_floor": TARGET, "candidate_cuts": CUTS, "results": results,
                     "protocol": ("Use two exact net outcomes at each saved contract and choose the larger frozen BTC probability. "
                                  "For each month, set admission cuts by regime and chosen side from earlier settled 2026 archive trades. "
                                  "Require earlier score ordering, at least twelve qualifying positions spanning three months, and "
                                  "55% realized wins and positive net after removing each month or the best trade. Rank eligible cuts "
                                  "by worst month-omission profit. No new holdout outcomes enter the rule search.")})
    for key, group in results.items():
        print(key, {name: item["all"]["verified"] for name, item in group["walk_forward"].items()}, flush=True)


if __name__ == "__main__":
    run()
