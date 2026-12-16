"""Fit an earlier price-direction correction on the contracts a Binance selector would offer."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_pair_rank as rank
import score_entry_binance_candle_prefill_direction_replay as paid
import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, score_win_order
from simulation_review import write_json


BASE, REF, STUDY, cross = rank.BASE, rank.REF, rank.STUDY, rank.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_nominee_direction_replay")
CACHE = OUT.parent / ".cache/binance_nominee_direction_proxy.json"
FIT_BEFORE = pd.Timestamp("2025-07-01")
REGIME_TERMS = ("r4", "relative4", "r24", "rank_trend_efficiency12", "flow4", "range24")
METHODS = ("registered_direction", "all_liquid_contracts", "offered_contracts")


def source_book():
    reports, parent, hashes, costs = rank.source_reports()
    material = rank.OUT.read_bytes()
    ranks = json.loads(material)
    if (ranks["status"] != "settled" or ranks["funding_coverage"]["missing_exact"] or ranks["sources"] != hashes
            or STUDY.proof_hash(ranks["plan"]) != ranks["seal_sha256"]
            or STUDY.proof_hash(ranks["independent"]) != ranks["independent_sha256"]):
        raise ValueError("Use the settled original nomination clocks and the same registered forecasts")
    planned = REF.PARSE(pd.DataFrame(ranks["plan"]["pooled"], columns=rank.FIELDS))
    reserved = REF.PARSE(pd.DataFrame(ranks["plan"]["clocks"]))
    receipts = rank.nomination.receipts.distinct_receipts(*reports, ranks)
    exact = cross.depth.leaders.receipt_rows(receipts)
    book = (rank.nomination.settle_choices(planned, exact).sort_values(REF.KEYS).reset_index(drop=True))
    if book[["net_pct", "price_sign", "long_net_pct", "short_net_pct"]].isna().any(axis=None):
        raise ValueError("Every reserved instrument needs both exact funded payoffs and the actual price sign")
    return book, reserved, parent, costs, {**hashes, "pair_rank_sha256": sha256(material).hexdigest()}


def attach_prior(rows):
    move = rows.price_up_probability + rows.price_down_probability
    if not (move.gt(0.) & move.le(1. + 1.e-10)).all():
        raise ValueError("The registered directional probabilities must be coherent")
    return rows.assign(original_up_nonflat=rows.price_up_probability.div(move), original_flat=(1. - move).clip(0., 1.))


def panels(book, reserved, parent, *, supplemental=cross.measurements, extras=(), market_fields=()):
    blocked = book[[*REF.WINDOW, "signal_at", "contract"]].copy()
    # Exclude complete hold windows even when no contract crossed the earlier nomination floor.
    absent = reserved.loc[~reserved.signal_at.isin(book.signal_at), [*REF.WINDOW, "signal_at"]]
    blocked = pd.concat([blocked, absent.assign(contract="")], ignore_index=True)
    market = STUDY.PAYOFF.funded.market_history(pd.Timestamp(kst_now()), start=cross.VALIDATION)
    raw, _ = cross.dense.closed_features(blocked, label_from=cross.VALIDATION, label_before=FIT_BEFORE,
                                         supplemental=supplemental, include_price_ratio=True)
    scopes = reserved[REF.CLOCK]
    features = STUDY.FRESH.score_features(scopes.iloc[:0].assign(contract=""), scopes, since=cross.VALIDATION,
                                          supplemental=supplemental)

    def closed(rows):
        return cross.design(rows, market).join(market[list(market_fields)], on="signal_at", validate="many_to_one")

    fields = [*cross.FEATURES, *extras, *market_fields]
    checked = closed(features)
    offered = book[REF.KEYS].merge(checked[[*REF.KEYS, *fields]], on=REF.KEYS, validate="one_to_one", how="left", indicator=True)
    if not offered._merge.eq("both").all():
        raise ValueError("Recreate every fixed nominee's features from its original closed-hour cross-section")
    train = closed(raw)
    with threadpool_limits(limits=2):
        train = attach_prior(cross.rate_candidates(parent["raw_models"], train))
        control = cross.rate_candidates(parent["raw_models"], offered.drop(columns="_merge"))
    expected = ["probability", "price_up_probability", "price_down_probability"]
    if not control.verdict.equals(book.verdict) or not np.allclose(control[expected], book[expected], atol=1.e-10, rtol=0.):
        raise ValueError("Reproduce the original contract, direction and raw probability before any correction")
    return train, attach_prior(book.join(offered[fields].drop(columns=list(BASE.TECHNICAL), errors="ignore")))


def design(rows, center, scale):
    normalized = np.tanh(((rows[list(cross.FEATURES)] - center) / scale).fillna(0.))
    state_terms = [rows.market_regime.eq(state).to_numpy(dtype=float) for state in rank.REGIMES]
    context = normalized[list(REGIME_TERMS)].to_numpy()
    return np.column_stack([np.ones(len(rows)), normalized.to_numpy(), *state_terms,
                            *(0.5 * state[:, None] * context for state in state_terms)])


def proxy_models(rows, reserved):
    ratio = rows.proxy_price_ratio - 1.
    nonflat = rows.loc[ratio.abs().gt(cross.depth.RAW.FLAT_TOLERANCE)].reset_index(drop=True)
    moments = reserved[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    training_clocks = nonflat[REF.WINDOW].drop_duplicates()
    if (not nonflat.complete_at.lt(FIT_BEFORE).all()
            or len(cross.dense.windows.separate_from(training_clocks, moments)) != len(training_clocks)):
        raise ValueError("Proxy training cannot see a reserved price window or use an outcome after June 2025")
    # Match the frozen nomination process before dropping flat outcomes from its sign fit.
    selected = rank.nomination.leaders(rows.loc[rows.probability.ge(rank.RAW_SUPPORT)])
    selected = selected.loc[(selected.proxy_price_ratio - 1.).abs().gt(cross.depth.RAW.FLAT_TOLERANCE)]
    columns = list(cross.FEATURES)
    center = nonflat[columns].median()
    scale = (nonflat[columns].quantile(.75) - nonflat[columns].quantile(.25)).clip(lower=.05)
    fits, details = {}, {}
    for name, sample in zip(METHODS[1:], (nonflat, selected), strict=True):
        label = sample.proxy_price_ratio.gt(1.)
        if label.nunique() != 2:
            raise ValueError("Both price directions must occur in each earlier training sample")
        fits[name] = BASE.regularized_adjustment(sample, label, "original_up_nonflat", True,
                                                design_matrix=lambda subset, _: design(subset, center, scale))
        details[name] = {"windows": len(sample), "clocks": sample.signal_at.nunique(), "up": int(label.sum()),
                         "last_proxy_end_kst": sample.complete_at.max().isoformat()}
    return fits, center, scale, details


def proxy_forecasts(book, reserved, parent, hashes):
    if CACHE.is_file():
        saved = json.loads(CACHE.read_bytes())
        if saved["sources"] == hashes and STUDY.proof_hash(saved["proof"]) == saved["proof_sha256"]:
            return saved["proof"]
    train, targets = panels(book, reserved, parent)
    print("Training 2025 proxy corrections", len(train), "liquid contract windows", flush=True)
    with threadpool_limits(limits=2):
        fitted, center, scale, metadata = proxy_models(train, reserved)
        matrix = design(targets, center, scale)
        original = targets.original_up_nonflat
        probabilities = {name: expit(logit(original.clip(1.e-4, 1. - 1.e-4)) + matrix @ coefficients)
                         for name, coefficients in fitted.items()}
    forecasts = targets.assign(registered_direction=original, **probabilities)
    proof = {"training": metadata, "proxy_forecasts": cross.RECORD(forecasts, [*REF.KEYS, *METHODS])}
    write_json(CACHE, {"sources": hashes, "proof": proof, "proof_sha256": STUDY.proof_hash(proof)})
    return proof


def evaluate(book, proxy, methods=METHODS):
    availability = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    learn = book.signal_at.ge(FIT_BEFORE) & availability.lt(REF.START)
    test = book.signal_at.ge(REF.START)
    if not book.loc[learn, "cohort"].eq("exact_2025").all():
        raise ValueError("Calibrate only on reserved July–December 2025 funded trades")
    scored = {}
    for name in methods:
        ready = book.assign(original_up_nonflat=proxy[name])
        fit = paid.fit(ready.loc[learn], "hourly")
        scored[name] = paid.score(ready.loc[test], fit, "hourly")
    return scored, {"calibration_contracts": int(learn.sum()), "calibration_first_signal_kst": book.loc[learn, "signal_at"].min().isoformat(),
                    "calibration_last_settlement_kst": availability.loc[learn].max().isoformat(), "test_first_signal_kst": book.loc[test, "signal_at"].min().isoformat()}


def verify(scored):
    incumbent = scored[METHODS[0]]
    results = {}
    for name, arm in scored.items():
        if not arm[REF.KEYS].equals(incumbent[REF.KEYS]):
            raise ValueError("Apply both models to the very same exact minute fills")
        aligned = arm.assign(incumbent_side=incumbent.verdict, incumbent_net=incumbent.net_pct,
                             incumbent_price_hit=incumbent.direction_hit)
        def leaders(rows):
            return (rows.sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True])
                    .drop_duplicates(["signal_at", "verdict"]))

        accepted, control = leaders(aligned), leaders(incumbent)
        results[name] = {}
        for cohort, rows in aligned.groupby("cohort"):
            reference = incumbent.loc[incumbent.cohort.eq(cohort)]
            details, policies = {}, {side: {} for side in cross.SIDES}
            for state in ("all", *rank.REGIMES):
                subset = rows if state == "all" else rows.loc[rows.market_regime.eq(state)]
                directions = paid.position_summary(subset)
                nonflat = subset.loc[subset.price_sign.ne(0.)]
                baseline = reference.loc[nonflat.index]
                target = nonflat.price_sign.gt(0.).astype(float)
                prior = baseline.prefill_price_up.div(baseline.prefill_price_up + baseline.prefill_price_down)
                revised = nonflat.prefill_price_up.div(nonflat.prefill_price_up + nonflat.prefill_price_down)
                ordered = accepted.loc[accepted.index.isin(subset.index)]
                fixed = control.loc[control.index.isin(subset.index)]
                directions["brier_nonflat"] = {"fixed": float((prior - target).pow(2).mean()), "trial": float((revised - target).pow(2).mean())} if len(nonflat) else None
                directions["score_strength_agreement"] = int(subset.verdict.eq(np.where(subset.signed_strength.ge(0.), "LONG", "SHORT")).sum())
                details[state] = directions
                for side in cross.SIDES:
                    after, before = (panel.loc[panel.verdict.eq(side)] for panel in (ordered, fixed))
                    left = BASE.history.evaluate(before, side, TARGET)
                    right = BASE.history.evaluate(after, side, TARGET)
                    matched = rank.nomination.compare_admitted_counts(after, before)
                    stability = matched["omit_each_month"]
                    order = score_win_order(after, "probability", ("block_start",))
                    trade_pass = (right["passes"] and matched["positions_per_arm"] >= MIN_CALIBRATION and len(stability) >= MIN_CONFIRMATION_MONTHS
                                  and order["win_loss_pairs"] >= MIN_CALIBRATION and order["winning_score_higher_pct"] > 50.
                                  and matched["trial"]["gross_direction_hits"] > matched["fixed"]["gross_direction_hits"]
                                  and all(check["net_delta_pct_points"] > 0. and check["losses_avoided"] > 0 for check in stability.values()))
                    policies[side][state] = {"fixed_at_55": left, "trial_at_55": right, "matched_at_55": matched,
                                            "score_win_order": order, "passes": bool(trade_pass)}
            results[name][cohort] = {"paired_price_direction": details, "trade_policy_at_55": policies}
    return results


def adaptive_replay(incumbent, trial, *, use_earlier_same_calendar=False):
    if not incumbent[REF.KEYS].equals(trial[REF.KEYS]):
        raise ValueError("Replay each adaptive decision against its original paid market window")
    leaders = rank.nomination.leaders(trial).copy()
    fixed = incumbent.loc[leaders.index]
    leaders["fixed_score"] = fixed.probability.where(fixed.verdict.eq(leaders.verdict))
    leaders["fixed_side"] = fixed.verdict
    leaders["fixed_net"] = fixed.net_pct
    leaders["trial_net"] = leaders.net_pct
    leaders["fill_at"] = leaders.timestamp
    leaders["available_at"] = leaders.complete_at + policy.READY_LAG
    leaders["review_at"] = leaders.signal_at.dt.floor(f"{policy.REVIEW_HOURS}h")
    fields = ["signal_at", "fill_at", "complete_at", "probability", "verdict", "price_sign",
              "fixed_score", "fixed_side", "fixed_net", "trial_net"]
    output, decisions = {}, []
    for cohort, offers in leaders.groupby("cohort", sort=True):
        held = offers.sort_values("signal_at")
        earlier = leaders if use_earlier_same_calendar else leaders.loc[leaders.cohort.ne(cohort)]
        selected, final = [], {}
        for (side, regime), windows in held.groupby(["verdict", "market_regime"], sort=True):
            status = {}
            history = earlier.loc[earlier.verdict.eq(side) & earlier.market_regime.eq(regime)]
            signal_blocks = dict(tuple(windows.groupby("review_at", sort=True)))
            cadence = pd.Timedelta(hours=policy.REVIEW_HOURS)
            updated = history.available_at.dt.floor(cadence) + cadence
            stale = (history.signal_at + policy.LOOKBACK).dt.floor(cadence) + cadence
            history_events = set(updated).union(stale)
            reviews = set(signal_blocks).union(history_events)
            for review_at in sorted(block for block in reviews if REF.START <= block <= windows.review_at.max()):
                known = history.loc[history.available_at.lt(review_at)].sort_values("signal_at")
                previous = status
                if not status or review_at in history_events or status["status"] == "confirmation_failed":
                    status = policy.next_state(cross.RECORD(known, fields), status, review_at)
                proposed = signal_blocks.get(review_at)
                if proposed is None:
                    continue
                at_boundary = proposed.signal_at.eq(review_at)
                approvals = 0
                for available, choice in ((at_boundary, previous), (~at_boundary, status)):
                    if choice.get("status") == "confirmed":
                        eligible = proposed.loc[available & proposed.probability.ge(choice["cut"])]
                        selected.extend(eligible.index)
                        approvals += len(eligible)
                decisions.append({"cohort": cohort, "side": side, "regime": regime, "review_at_kst": review_at.isoformat(),
                    "latest_known_settlement_kst": known.available_at.max().isoformat() if len(known) else None, "training_contracts": len(known),
                    "status": status["status"], "cut": status["cut"], "prior_status_at_exact_review_time": previous.get("status"),
                    "considered_signals": len(proposed), "admitted": approvals})
            final[f"{side}/{regime}"] = status["status"]
        accepted = (held.loc[selected].sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
                    .drop_duplicates("signal_at"))
        output[cohort] = {"opportunities": len(held), "position_results": BASE.performance(accepted), "last_review_by_side_and_regime": final}
    return {"cadence_hours": policy.REVIEW_HOURS, "cut_choices": list(policy.CUTS), "calendars": output, "decisions": decisions,
            "use_earlier_same_calendar": use_earlier_same_calendar}


def main():
    raw, reserved, parent, costs, sources = source_book()
    proof = proxy_forecasts(raw, reserved, parent, sources)
    proxy = pd.DataFrame(proof["proxy_forecasts"])
    proxy.signal_at = pd.to_datetime(proxy.signal_at, format="ISO8601")
    aligned = raw[REF.KEYS].merge(proxy, on=REF.KEYS, validate="one_to_one", how="left")
    if aligned[list(METHODS)].isna().any(axis=None):
        raise ValueError("The priced nominees are missing a sealed sign forecast")
    with threadpool_limits(limits=2):
        arms, watermarks = evaluate(attach_prior(raw), aligned)
    evaluation = verify(arms)
    forecasts = {name: cross.RECORD(rows, [*cross.FIELDS, "incumbent_side", "prefill_price_up", "prefill_price_down", "signed_strength"])
                 for name, rows in arms.items()}
    adaptive = adaptive_replay(arms[METHODS[0]], arms["offered_contracts"])
    evidence = {**proof, "calibration": watermarks, "forecasts": forecasts, "independent": evaluation, "adaptive_replay": adaptive}
    write_json(OUT, {**costs, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": sources,
              "proof": evidence, "proof_sha256": STUDY.proof_hash(evidence),
              "scope": "Estimate the price sign on first-half 2025 hourly proxies, comparing the whole liquid universe with the original "
                       "selector's candidates. Embargo every reserved clock. Calibrate separate direction and funded-cost heads from "
                       "exact July–December 2025 outcomes, then compare the same contracts, time and costs on three reserved 2026 calendars. "
                       "Replay six-hour threshold reviews on each listed side and market regime using only earlier settlements from the other calendars."})
    for name, groups in evaluation.items():
        print(name, {cohort: (row["paired_price_direction"]["all"]["more_correct_directions"],
                            round(row["paired_price_direction"]["all"]["net_delta_pct_points"], 3)) for cohort, row in groups.items()}, flush=True)


if __name__ == "__main__":
    main()
