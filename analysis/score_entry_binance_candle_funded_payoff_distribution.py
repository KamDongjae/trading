"""Verify four-hour probability and payoff scores on previously unused funded Binance clocks."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_dense_direction as dense
import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_regime_transition_direction as funded
import score_entry_binance_candle_funded_vwap_direction as direction
import score_entry_binance_candle_funding_paired_direction as paired
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = dense.AUDIT
OUT = dense.OUT.with_stem("score_entry_binance_candle_funded_payoff_distribution")
NEW_BOOK = "unused_original_score_below_55"
OUTCOME_BANDS = (-3, -2, -1, 0, 1, 2, 3)
CLIP = 25.
CUTS = (.45, .50, TARGET)
PRIOR_CUTS = (.30, .35, .40, *CUTS)
RANKS = ("win_probability", "expected_net")


def independent_book(args):
    base, refs, digest = direction.load_book(args)
    original = funded.verify_book(base, refs, digest)
    archive, fingerprint, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != fingerprint:
        raise ValueError("The extra receipts must use the same source archive and costs")
    choices = archive.loc[archive.signal_at.ge(direction.BOUNDARY)]
    separate = dense.windows.separate_from(choices, original)
    newer = AUDIT.execute(separate, "probability")
    if newer.empty or not newer.probability.lt(TARGET).all() or newer.net_pct.isna().any():
        raise ValueError("Unused clocks need exactly settled original scores below the original 55% floor")
    _, price, payment = paired.opposite_returns(newer)
    reverse = price + payment
    long = newer.verdict.eq("LONG")
    test = newer.assign(cohort=NEW_BOOK, long_net=newer.net_pct.where(long, reverse),
                        short_net=reverse.where(long, newer.net_pct)).reset_index(drop=True)
    common = ["signal_at", "timestamp", "complete_at", "block_start", "contract", "ticker", "market_regime", "verdict",
              "probability", "net_pct", "long_net", "short_net", "cohort"]
    combined = pd.concat([original[common], test[common]], ignore_index=True).sort_values("timestamp", ignore_index=True)
    if combined.timestamp.shift(-1).lt(combined.complete_at).any():
        raise ValueError("The unused test windows must stay separate from every prior funded decision")
    return combined, refs, digest, int(separate.signal_at.nunique())


def payoff_bands(long, short):
    strength = lambda sides: np.select([sides.ge(8.), sides.ge(3.), sides.gt(0.)], [3, 2, 1], default=0)
    return strength(long) - strength(short)


def fit_bands(training):
    labels = pd.Series(payoff_bands(training.proxy_long_net, training.proxy_short_net), index=training.index)
    if tuple(sorted(labels.unique())) != OUTCOME_BANDS:
        raise ValueError("The independent hourly payoff fit needs all seven ordered outcome bands")
    model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=15, min_samples_leaf=45,
                                           l2_regularization=3., early_stopping=False, random_state=24)
    model.fit(training[list(dense.FEATURES)].astype(np.float32), labels)
    gain = training[["proxy_long_net", "proxy_short_net"]].clip(-CLIP, CLIP).groupby(labels).mean().reindex(OUTCOME_BANDS)
    tail = training[["proxy_long_net", "proxy_short_net"]].le(-8.).groupby(labels).mean().reindex(OUTCOME_BANDS)
    return (model, gain.to_numpy(), tail.to_numpy()), {
        "label_counts": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
        "training_band_payout_pct": {str(k): val for k, val in gain.to_dict("index").items()}}


def predict_bands(fit, test):
    model, gain, tail = fit
    probability = model.predict_proba(test[list(dense.FEATURES)].astype(np.float32))
    expected = probability @ gain
    risk = probability @ tail
    if not np.allclose(probability.sum(axis=1), 1., atol=1e-10, rtol=0.):
        raise ValueError("The forecast probabilities must sum to one")
    return test.assign(p_long=probability[:, 4:].sum(axis=1), p_short=probability[:, :3].sum(axis=1),
                       p_neither=probability[:, 3], expected_long=expected[:, 0], expected_short=expected[:, 1],
                       p_large_long_loss=risk[:, 0], p_large_short_loss=risk[:, 1])


def forecasts(train, held):
    scores, fits = [], []
    ends = (*dense.FOLDS[1:], pd.Timestamp("2027-01-01"))
    with threadpool_limits(limits=2):
        for before, until in zip(dense.FOLDS, ends, strict=True):
            policy = train.loc[train.signal_at.ge(before - pd.DateOffset(months=12)) & train.complete_at.lt(before)]
            current = held.loc[held.signal_at.ge(before) & held.signal_at.lt(until)]
            fit, evidence = fit_bands(policy)
            result = predict_bands(fit, current)
            fits.append({"through_kst_exclusive": before.isoformat(), "last_training_exit_kst": policy.complete_at.max().isoformat(),
                         "training_rows": len(policy), "training_clocks": policy.signal_at.nunique(),
                         "scored": len(current), **evidence})
            scores.append(result)
            print("Fitted the payoff distribution before", before.date(), "on", len(policy), "hourly labels", flush=True)
    return pd.concat(scores).sort_values("timestamp"), fits


def actions(rated, rank):
    if rank not in RANKS:
        raise ValueError("Unknown direction ranking")
    long = rated.p_long.ge(rated.p_short) if rank == "win_probability" else rated.expected_long.ge(rated.expected_short)
    side = np.where(long, "LONG", "SHORT")
    return rated.assign(chosen_side=side, original_net=rated.net_pct, confidence=rated.p_long.where(long, rated.p_short),
                        expected_payout=rated.expected_long.where(long, rated.expected_short),
                        net_pct=rated.long_net.where(long, rated.short_net))


def gate(actions, floor):
    return actions.loc[actions.confidence.ge(floor) & actions.expected_payout.gt(0.)]


def matched(reference, picked):
    proof = downside.same_count_report(reference, picked)
    without_largest = picked.drop(picked.net_pct.idxmax()) if len(picked) else picked
    return {**proof, "original_on_same_clocks": AUDIT.quality(reference.loc[picked.index]),
            "without_best_trade": AUDIT.quality(without_largest)}


def choose(prior, ranked):
    if len(prior) < MIN_CALIBRATION or prior.block_start.nunique() < 3:
        return None
    for floor in PRIOR_CUTS:
        selected = gate(ranked, floor)
        if len(selected) < MIN_CALIBRATION or selected.net_pct.gt(0.).mean() < TARGET or selected.net_pct.sum() <= 0.:
            continue
        proof = matched(prior, selected)
        if (proof["filtered"]["passed_55_and_profit"] and AUDIT.qualifies(proof["without_best_trade"]) and proof["net_delta_pct"] > 0.
                and all(v["net_delta_pct"] > 0. for v in proof["omit_each_month"].values())):
            return floor
    return None


def validated_cuts(scored, ranked):
    training = scored.loc[scored.cohort.isin(direction.TRAIN_COHORTS)]
    picks, decisions = [], []
    for month, current in ranked.loc[ranked.signal_at.ge(direction.BOUNDARY)].groupby("block_start"):
        previous = AUDIT.recent(training, month)
        for (state, side), eligible in current.groupby(["market_regime", "verdict"]):
            side_history = previous.loc[previous.verdict.eq(side)]
            local = side_history.loc[side_history.market_regime.eq(state)]
            supported = len(local) >= MIN_CALIBRATION and local.block_start.nunique() >= 3
            older = local if supported else side_history
            floor = choose(older, ranked.loc[older.index])
            if floor is not None:
                picks.append(gate(eligible, floor))
            decisions.append({"month_kst": month.isoformat(), "market_regime": state, "original_side": side,
                              "prior_settled": len(older), "scope": "regime_and_side" if supported else "side",
                              "win_probability_floor": floor,
                              "latest_prior_exit_kst": older.complete_at.max().isoformat() if len(older) else None})
    return (pd.concat(picks) if picks else ranked.iloc[:0]), decisions


def evaluate(scored):
    reports = {}
    for rank in RANKS:
        action = actions(scored, rank)
        certified, decisions = validated_cuts(scored, action)
        cohorts = {}
        future = scored.loc[scored.signal_at.ge(direction.BOUNDARY)]
        samples = dict(tuple(future.groupby("cohort")))
        samples["pooled_independent_2026"] = future.loc[~future.cohort.isin(direction.TRAIN_COHORTS)]
        for name, reference in samples.items():
            test = action.loc[reference.index]
            choose_same = test.assign(original_side=test.verdict, verdict=test.chosen_side)
            cohorts[name] = {"all_same_clocks": direction.compare(choose_same),
                             "expected_net_rank_order": score_win_order(test, "expected_payout", ("block_start", "market_regime", "verdict")),
                             "win_probability_rank_order": score_win_order(test, "confidence", ("block_start", "market_regime", "verdict")),
                             "fixed_positive_payoff": {str(cut): matched(reference, gate(test, cut)) for cut in CUTS},
                             "only_prior_certified_cuts": matched(reference, certified.loc[certified.index.isin(reference.index)])}
        earlier = AUDIT.recent(scored.loc[scored.cohort.isin(direction.TRAIN_COHORTS)], direction.BOUNDARY)
        frozen_floor = choose(earlier, action.loc[earlier.index])
        frozen = gate(action.loc[future.index], frozen_floor) if frozen_floor is not None else action.iloc[:0]
        for name, reference in samples.items():
            cohorts[name]["cut_frozen_before_2026"] = matched(reference, frozen.loc[frozen.index.isin(reference.index)])
        reports[rank] = {"cohorts": cohorts, "prior_context_cuts": decisions,
                         "frozen_2026": {"earlier_settled": len(earlier), "win_probability_floor": frozen_floor,
                                         "latest_prior_exit_kst": earlier.complete_at.max().isoformat() if len(earlier) else None}}
    return reports


def run(args):
    book, refs, digest, unused = independent_book(args)
    hourly, future = dense.closed_features(book)
    scored, receipts = forecasts(hourly, future)
    source = dense.OUT.read_bytes()
    original = json.loads(source)
    if refs != original["references"] or digest != original["admission_report_sha256"]:
        raise ValueError("The expanded comparison must preserve the earlier verified forecast archive")
    settings = [f["training_rows"] for f in original["training_folds"]]
    if settings != [r["training_rows"] for r in receipts]:
        raise ValueError("The unused 2026 clock calendar must not change hours used in the earlier training fits")
    fields = ["signal_at", "contract", "ticker", "cohort", "market_regime", "verdict", "probability", "net_pct", "long_net", "short_net",
              "p_long", "p_short", "p_neither", "expected_long", "expected_short", "p_large_long_loss", "p_large_short_loss"]
    evidence = scored[fields].assign(signal_at=scored.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
    write_json(OUT, {"observed_at_kst": kst_now().isoformat(), "references": refs, "admission_report_sha256": digest,
                     "prior_dense_report_sha256": sha256(source).hexdigest(), "fee_per_side": AUDIT.FEE,
                     "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "win_floor": TARGET, "unused_available_clocks": unused, "offered": book.cohort.value_counts().to_dict(),
                     "matched": scored.cohort.value_counts().to_dict(), "training_folds": receipts, "prior_cut_candidates": PRIOR_CUTS,
                     "results": evaluate(scored),
                     "predictions": evidence,
                     "protocol": ("Learn seven cost-adjusted payoff bands on closed hourly data. Choose by probability or expected net "
                                  "and validate with exact traded-minute outcomes and paid funding. The extra 2026 cohort has no hold "
                                  "interval in common with earlier evaluation and never enters a fit or threshold decision. Compare "
                                  "earlier certified regime and side gates against equal-count original scores, omit each month and "
                                  "check whether removing the largest positive trade destroys profitability. Evaluate a threshold "
                                  "frozen before 2026 and pool the disjoint independent test groups without fitting on them.")})
    print("Verified payoff probabilities on", len(scored), "funded entries including", int(scored.cohort.eq(NEW_BOOK).sum()),
          "unused exact entries", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
