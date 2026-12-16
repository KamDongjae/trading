"""Observe the fixed-55 raw price direction model on the existing USD-M paper nominations."""

from hashlib import sha256
from io import BytesIO
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_return_scale_paper as baseline
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, STATES, TARGET, kst_now, observed_target


PLAN = ROOT / "results/.cache/binance_raw_price_direction_paper.joblib"
METHOD = "price_only"
ROLE = ("long", "short")
MARKET = ("btc_r4", "btc_r24")
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_raw_price_direction_forecast (
    revision TEXT NOT NULL,
    joint_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    leader_role TEXT NOT NULL CHECK (leader_role IN ('long', 'short')),
    forecast TEXT NOT NULL,
    PRIMARY KEY(revision, signal_at),
    FOREIGN KEY(joint_revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    CHECK(signal_at <= sealed_at AND sealed_at < fill_at)
);
"""


def load(parent, path=PLAN):
    if parent is None or not path.is_file():
        return None
    saved = joblib.load(path)
    meta = saved["metadata"]
    if (meta["revision"] != universe.identity(meta) or meta["baseline_revision"] != parent["revision"]
            or meta["joint_revision"] != parent["joint_revision"] or meta["method"] != METHOD
            or any(meta[key] != parent[key] for key in universe.COSTS)
            or meta["model_sha256"] != sha256(saved["model_bytes"]).hexdigest()
            or not pd.Timestamp(meta["training"]["cutoff_kst"]) <= pd.Timestamp(meta["registered_at_kst"])):
        raise ValueError("The price direction trial must retain its pre-2026 fit, original costs and paper nomination")
    return {"metadata": meta, "model": joblib.load(BytesIO(saved["model_bytes"]))}


def register(parent, dataset, *, path=PLAN, now=kst_now, evidence=None):
    import score_entry_binance_candle_funded_raw_price_direction as research

    if path.is_file():
        return load(parent, path)
    source, hashes, _, earlier, held = dataset
    raw = (research.OUT if evidence is None else evidence).read_bytes()
    report = json.loads(raw)
    feature_rows = pd.concat([earlier, held], ignore_index=True)[["signal_at", "contract", "raw_price_ratio", *research.lag.FIELDS]]
    digest = sha256(feature_rows.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()
    if (report["status"] != "historical_validation" or report["sources"]["price_sign_and_lag_sha256"] != digest
            or any(report["sources"][key] != value for key, value in hashes.items()) or parent["sources"] != hashes
            or any(source[key] != parent[key] or report[key] != parent[key] for key in universe.COSTS)):
        raise ValueError("Register from the verified historical raw price study and the same exact-cost archive")
    cutoff = research.SCORE.REPLAY.BEFORE_2026
    with threadpool_limits(limits=1):
        training = research.nomination_history(earlier)
        training = training.loc[(training.complete_at + research.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
        receipt = research.SCORE.fit_receipt(training, cutoff)
        if receipt != report["prior_fit"]:
            raise ValueError("Live paper calibration must reproduce the earlier paid clock sample")
        fitted = research.fit(training)
    model = BytesIO()
    joblib.dump(fitted, model, compress=3)
    data = model.getvalue()
    meta = {**{key: parent[key] for key in universe.COSTS}, "baseline_revision": parent["revision"],
            "joint_revision": parent["joint_revision"], "method": METHOD, "registered_at_kst": now().isoformat(),
            "training": receipt, "sources": hashes, "historical_report_sha256": sha256(raw).hexdigest(),
            "model_sha256": sha256(data).hexdigest()}
    meta["revision"] = universe.identity(meta)
    storage.save_once(path, {"metadata": meta, "model_bytes": data})
    return load(parent, path)


def nominate(features, probabilities):
    actions = []
    for index, role in enumerate(ROLE):
        contract = features.at[index, "contract"]
        for side in ROLE:
            actions.append((index, role, side, contract, probabilities[f"{role}_leader_{side}_probability"]))
    return min(actions, key=lambda a: (-a[4], a[1] != a[2], a[3], a[2]))


def publish(db, candidate, paired, leaders, now):
    import score_entry_binance_candle_funded_raw_price_direction as research

    meta = candidate["metadata"]
    pair = paired.iloc[0]
    signal, fill = pair.signal_at, pair.timestamp
    if not pd.Timestamp(meta["registered_at_kst"]) < signal:
        return {"status": "outside_registration_window"}
    fixed = db.execute("""SELECT sealed_at, probabilities FROM paper_joint_return_scale_forecast
                          WHERE revision=? AND joint_revision=? AND signal_at=?""",
                       (meta["baseline_revision"], meta["joint_revision"], signal.isoformat())).fetchone()
    if fixed is None:
        return {"status": "missing_fixed_forecast"}
    fields = [*(key for key in research.PRICE_INPUTS if key not in MARKET), *research.COST_INPUTS]
    features = baseline.leader_features(paired, leaders, fields).assign(**{key: pair[key] for key in MARKET})
    raw = json.loads(fixed["probabilities"])
    index, role, fixed_side, contract, fixed_score = nominate(features, raw)
    nominated = features.iloc[[index]].assign(
        calibrated_long=raw[f"{role}_leader_long_probability"], calibrated_short=raw[f"{role}_leader_short_probability"])
    forecast = research.forecast(candidate["model"], nominated, METHOD).iloc[0]
    sealed = max(now(), pd.Timestamp(fixed["sealed_at"]))
    if not signal <= sealed < fill:
        return {"status": "missed_paper_fill"}
    payload = {"fixed_side": fixed_side.upper(), "fixed_score": float(fixed_score), "verdict": forecast.verdict,
               **{key: float(forecast[key]) for key in ("probability", "price_up_probability", "price_down_probability",
                                                      "price_flat_probability", "calibrated_long", "calibrated_short")}}
    db.execute("INSERT OR IGNORE INTO paper_raw_price_direction_forecast VALUES (?,?,?,?,?,?,?,?)",
               (meta["revision"], meta["joint_revision"], signal.isoformat(), fill.isoformat(), sealed.isoformat(),
                contract, role, json.dumps(payload, allow_nan=False)))
    saved = db.execute("""SELECT sealed_at, forecast FROM paper_raw_price_direction_forecast
                          WHERE revision=? AND signal_at=?""", (meta["revision"], signal.isoformat())).fetchone()
    return {"status": "sealed_before_fill", "sealed_at_kst": saved["sealed_at"], "contract": contract, **json.loads(saved["forecast"])}


def quote_ratio(price_only, direction, fee, slip):
    sign = 1. if direction == "long" else -1.
    return (1. + sign * (price_only / 100. + fee)) / (1. - sign * fee) * (1. + sign * slip) / (1. - sign * slip)


def matched_trade_outcomes(rows):
    months = {}
    for row in rows:
        months.setdefault(row["signal_at"][:7], []).append(row)
    arms = {"trial": [], "fixed": []}
    reserved, by_month, pending = {}, {}, {}
    for month, group in sorted(months.items()):
        ranked = {}
        for arm, score in (("trial", "probability"), ("fixed", "fixed_score")):
            ranked[arm] = sorted((row for row in group if row[score] >= TARGET),
                                 key=lambda row: (-row[score], row["signal_at"]))
        count = min(map(len, ranked.values()))
        if not count:
            continue
        reserved[month] = count
        selected = {arm: eligible[:count] for arm, eligible in ranked.items()}
        missing = {row["signal_at"] for arm, eligible in selected.items() for row in eligible if row[f"{arm}_net"] is None}
        if missing:
            pending[month] = len(missing)
            continue
        for arm, eligible in selected.items():
            arms[arm].extend((month, row[f"{arm}_net"]) for row in eligible)
        by_month[month] = count

    def results(omit=None):
        reports = {}
        for arm, positions in arms.items():
            net = pd.Series([value for month, value in positions if month != omit], dtype=float)
            reports[arm] = {**observed_target(net), "losses": int(net.le(0.).sum())}
        trial, fixed = reports["trial"], reports["fixed"]
        return {**reports, "positions_per_arm": trial["n"],
                "net_delta_pct_points": trial["sum_net_pct"] - fixed["sum_net_pct"] if trial["n"] else None,
                "losses_avoided": fixed["losses"] - trial["losses"] if trial["n"] else None}

    omissions = {}
    for month in by_month:
        result = results(month)
        omissions[month] = {key: result[key] for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided")}
    return {**results(), "reserved_positions_by_month": reserved, "matched_positions_by_month": by_month,
            "missing_matched_funding_clocks_by_month": pending, "omit_each_month": omissions}


def cohort_metrics(rows):
    priced = [row for row in rows if row["price_sign"] is not None]
    nonflat = [row for row in priced if row["price_sign"] != 0]
    paid = [row for row in rows if row["trial_net"] is not None]
    shown = {}
    for arm, side, probability in (("trial", "verdict", "probability"), ("fixed", "fixed_side", "fixed_score")):
        right = sum((row["price_sign"] > 0) == (row[side] == "LONG") for row in nonflat)
        admitted = [row for row in paid if row[probability] >= TARGET]
        net = pd.Series([row[f"{arm}_net"] for row in admitted], dtype=float)
        losses = {"wrong_price_direction": 0, "right_price_direction": 0, "flat_price": 0, "price_missing": 0}
        for row in admitted:
            if row[f"{arm}_net"] > 0.:
                continue
            sign = row["price_sign"]
            if sign is None:
                losses["price_missing"] += 1
            elif sign == 0:
                losses["flat_price"] += 1
            elif (sign > 0) == (row[side] == "LONG"):
                losses["right_price_direction"] += 1
            else:
                losses["wrong_price_direction"] += 1
        shown[arm] = {"direction_correct": right, "nonflat_clocks": len(nonflat), "priced_clocks": len(priced),
                      "actual_price_accuracy_pct": 100. * right / len(nonflat) if nonflat else None,
                      "funded_at_55": {**observed_target(net), "losses": int(net.le(0.).sum())},
                      "loss_reason_at_55": losses}
    fixed_admitted = [row for row in paid if row["fixed_score"] >= TARGET]
    return {"verified_clocks": len(paid), "price_verified_clocks": len(priced),
            "direction_changes": sum(row["verdict"] != row["fixed_side"] for row in paid), **shown,
            "same_count_and_cost_at_55": matched_trade_outcomes(rows),
            "same_fixed_admission_clocks": {arm: observed_target(pd.Series([row[f"{arm}_net"] for row in fixed_admitted], dtype=float))
                                            for arm in ("trial", "fixed")}}


def summarize(db, candidate, parent, offers, observed, checked):
    from score_entry_binance_candle_return_settlement_audit import disjoint_signals

    meta = candidate["metadata"]
    history = db.execute("""SELECT trial.*, fixed.sealed_at AS fixed_sealed_at,
                                  price.net_pct AS native_price_only, paid.verified_at,
                                  paid.long_leader_long_pct, paid.long_leader_short_pct,
                                  paid.short_leader_long_pct, paid.short_leader_short_pct
                           FROM paper_raw_price_direction_forecast trial
                           JOIN paper_joint_return_scale_forecast fixed
                           ON fixed.joint_revision=trial.joint_revision AND fixed.signal_at=trial.signal_at AND fixed.revision=?
                           LEFT JOIN calibrated_paper_signal price ON price.signal_at=trial.signal_at AND price.contract=trial.contract
                           AND price.revision=CASE trial.leader_role WHEN 'long' THEN ? ELSE ? END AND price.settled_at<=?
                           LEFT JOIN paper_joint_four_action_payout paid
                           ON paid.revision=trial.joint_revision AND paid.signal_at=trial.signal_at AND paid.verified_at<=?
                           WHERE trial.revision=? AND trial.joint_revision=? AND trial.sealed_at<=?
                           ORDER BY trial.fill_at,trial.signal_at""",
                         (meta["baseline_revision"], universe.side_revision(parent,"LONG"), universe.side_revision(parent,"SHORT"),
                          checked.isoformat(), checked.isoformat(), meta["revision"], meta["joint_revision"], observed.isoformat())).fetchall()
    hold = pd.Timedelta(minutes=meta["hold_minutes"])
    if any(not pd.Timestamp(meta["registered_at_kst"]) < pd.Timestamp(row["signal_at"])
           <= pd.Timestamp(row["fixed_sealed_at"]) <= pd.Timestamp(row["sealed_at"]) < pd.Timestamp(row["fill_at"]) for row in history):
        raise ValueError("Every observed raw price score must be sealed before its original paper fill")
    context = offers.set_index("signal_at", verify_integrity=True)
    states = {row["signal_at"]: context.at[pd.Timestamp(row["signal_at"]), "market_regime"] for row in history}
    actions = {row["signal_at"]: json.loads(row["forecast"]) for row in history}
    alignment = {"published_clocks": len(actions), "aligned_direction_and_strength": 0,
                 "admitted_at_55": 0, "admitted_with_opposite_score_higher": 0}
    for action in actions.values():
        side = "LONG" if action["price_up_probability"] >= action["price_down_probability"] else "SHORT"
        price_aligned = action["verdict"] == side
        side_score = action[f"calibrated_{action['verdict'].lower()}"]
        alignment["aligned_direction_and_strength"] += int(price_aligned and np.isclose(action["probability"], side_score, rtol=0., atol=1.e-12))
        if action["probability"] >= TARGET:
            alignment["admitted_at_55"] += 1
            alignment["admitted_with_opposite_score_higher"] += int(side_score < max(action["calibrated_long"], action["calibrated_short"]))
    due = {row["signal_at"] for row in history if pd.Timestamp(row["fill_at"]) + hold <= observed}
    settled = {}
    for row in history:
        if row["signal_at"] not in due:
            continue
        current = context.loc[pd.Timestamp(row["signal_at"])]
        role = row["leader_role"]
        if current[f"{role}_contract"] != row["contract"]:
            raise ValueError("The funded outcome does not match the reserved contract")
        action = actions[row["signal_at"]]
        sign = None
        if row["native_price_only"] is not None:
            ratio = quote_ratio(row["native_price_only"], role, meta["fee_per_side"], meta["slippage_per_side"])
            if not np.isfinite(ratio) or ratio <= 0.:
                raise ValueError("A raw price observation needs finite positive boundary prices")
            sign = 0 if abs(ratio - 1.) <= 1.e-12 else (1 if ratio > 1. else -1)
        settled[row["signal_at"]] = {**action, "signal_at": row["signal_at"], "market_regime": current.market_regime,
                                    "price_sign": sign, "trial_net": row[f"{role}_leader_{action['verdict'].lower()}_pct"],
                                    "fixed_net": row[f"{role}_leader_{action['fixed_side'].lower()}_pct"]}

    def observed_cohort(candidates):
        reserved = disjoint_signals(candidates, hold)
        selected = [settled[signal] for signal in reserved if signal in settled]
        return selected, {"disjoint_reserved": len(reserved), "awaiting_four_hours": len(reserved) - len(selected),
                          "due_without_price": sum(row["price_sign"] is None for row in selected),
                          "due_without_funding": sum(row["trial_net"] is None for row in selected)}

    global_outcomes, coverage = observed_cohort(history)
    separate = {}
    for state in STATES:
        candidates = [row for row in history if states[row["signal_at"]] == state]
        state_outcomes, state_coverage = observed_cohort(candidates)
        separate[state] = {"published_before_fill": len(candidates), **state_coverage, **cohort_metrics(state_outcomes)}

    return {"status": "observing" if history else "awaiting_first_publication", "mode": "paper_only", "revision": meta["revision"],
            "registered_at_kst": meta["registered_at_kst"], "published_before_fill": len(history),
            **coverage, "sealed_score_direction_alignment": alignment, "overall": cohort_metrics(global_outcomes),
            "by_regime": {state: cohort_metrics([row for row in global_outcomes if row["market_regime"] == state]) for state in STATES},
            "separate_regime_cohorts": separate,
            "same_count_scope": "Within each month, rank mature reserved scores at or above 55 and use the smaller arm count. Wait for all selected funding receipts before comparing the month. The same-fixed-admission output forces both choices on identical fixed-55 clocks.",
            "separate_cohort_scope": "Each regime reserves non-overlapping four-hour windows. Different regimes can overlap and are not aggregated."}
