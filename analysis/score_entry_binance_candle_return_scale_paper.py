"""Seal the fixed funded-return forecasts before the first untouched paper fill."""

import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_four_action_paper as payouts
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_return_scale_paper.joblib"
MODE = "constant_adjustment"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_return_scale_forecast (
    revision TEXT NOT NULL,
    joint_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (joint_revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    CHECK (signal_at <= sealed_at)
);
"""


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    import joblib

    plan = joblib.load(path)
    if (plan["revision"] != universe.identity(plan) or plan["joint_revision"] != parent["revision"]
            or plan["mode"] != MODE or any(plan[key] != parent[key] for key in universe.COSTS)
            or pd.Timestamp(plan["registered_at_kst"]) <= pd.Timestamp(parent["registered_at_kst"])):
        raise ValueError("The fixed return forecast must preserve its parent, costs and publication date")
    return plan


def register(parent, *, path=PLAN, now=kst_now):
    import score_entry_binance_candle_funded_return_scale as training

    if path.is_file():
        return load(parent, path)
    first, extra, sources = training.archive.sources()
    if (first["expanded_revision"] != parent["expanded_revision"] or any(first[key] != parent[key] for key in universe.COSTS)
            or sources["directional_sha256"] != parent["directional_source_sha256"]
            or sources["additional_2025_sha256"] != parent["replay_sha256"]):
        raise ValueError("Register the study with the original paired forecast and the pre-2026 priced training population")
    earlier = training.archive.context.observations(first, extra).loc[lambda rows: rows.calendar.eq(training.PRIOR.CALENDARS[0])]
    earlier = training.calibration.contracts(earlier)
    fit = training.SCORE.fit_receipt(earlier, training.SCORE.REPLAY.BEFORE_2026)
    earlier = training.paid_labels(earlier, first["fee_per_side"], first["slippage_per_side"])
    design = training.archive.context.RE.inputs(earlier)
    required = ["r4", "relative24"]
    if not np.isfinite(design[required]).all(axis=None):
        raise ValueError("All training forecasts must have their original closed-hour features")
    coefficients = training.fit_distribution(design, MODE).tolist()
    plan = {**{key: parent[key] for key in universe.COSTS}, "joint_revision": parent["revision"], "mode": MODE,
            "registered_at_kst": now().isoformat(), "sources": sources, "fit": fit, "coefficients": coefficients}
    plan["revision"] = universe.identity(plan)
    storage.save_once(path, plan)
    return load(parent, path)


def leader_features(paired, leaders, fields):
    pair = paired.iloc[0]
    rows = []
    for role, leader in zip(("long", "short"), leaders, strict=True):
        contract = leader["contract"]
        if (contract != pair[f"{role}_contract"] or leader["verdict"] != role.upper()
                or leader["signal_at"] != pair.signal_at.isoformat() or leader["fill_at"] != pair.timestamp.isoformat()
                or float(leader[f"p_{role}"]) != pair[f"{role}_probability"]):
            raise ValueError("The return forecast must use both original directional leader scores before fill")
        rows.append({"contract": contract, "market_regime": pair.market_regime, "long_leader": contract == pair.long_contract,
                     "short_leader": contract == pair.short_contract, **{key: pair[f"{role}_{key}"] for key in fields},
                     "p_calibrated_long": leader["p_long"], "p_calibrated_short": leader["p_short"]})
    features = pd.DataFrame(rows)
    if (not np.isfinite(features[list(fields)]).all(axis=None)
            or features.drop_duplicates().contract.duplicated().any()):
        raise ValueError("Both roles must reproduce the same closed inputs on a shared contract")
    return features


def seal(db, plan, pair, scored, parent_seal, now):
    payload = {f"{role}_leader_{side}_probability": float(scored[f"calibrated_{side}"].iat[index])
               for index, role in enumerate(("long", "short")) for side in ("long", "short")}
    sealed = max(parent_seal, now())
    if not pair.signal_at <= sealed < pair.timestamp:
        return {"status": "missed_paper_fill"}
    db.execute("INSERT OR IGNORE INTO paper_joint_return_scale_forecast VALUES (?,?,?,?,?)",
               (plan["revision"], plan["joint_revision"], pair.signal_at.isoformat(), sealed.isoformat(), json.dumps(payload, allow_nan=False)))
    saved = db.execute("SELECT sealed_at FROM paper_joint_return_scale_forecast WHERE revision=? AND signal_at=?",
                       (plan["revision"], pair.signal_at.isoformat())).fetchone()
    return {"status": "sealed_before_fill", "decided_at_kst": saved[0]}


def publish(db, plan, paired, leaders, parent_seal, now):
    import score_entry_binance_candle_funded_return_scale as model

    pair = paired.iloc[0]
    if pd.Timestamp(plan["registered_at_kst"]) >= pair.signal_at:
        return {"status": "outside_registration_window"}
    features = leader_features(paired, leaders, ("r4", "relative24"))
    scored = model.forecast_return(features, np.asarray(plan["coefficients"]), plan["mode"])
    return seal(db, plan, pair, scored, parent_seal, now)


def actions(offers):
    offers = offers.assign(calendar="forward")
    parts = []
    for role in ("long", "short"):
        for side in ("long", "short"):
            raw = offers.get(f"{role}_leader_raw_{side}_probability", offers[f"{role}_probability"] if role == side else np.nan)
            parts.append(offers.assign(ticker=offers[f"{role}_ticker"], contract=offers[f"{role}_contract"],
                                       verdict=side.upper(), native=role == side, raw_score=raw,
                                       probability=offers[f"{role}_leader_{side}_probability"], net_pct=offers[f"{role}_leader_{side}_pct"]))
    return (pd.concat(parts, ignore_index=True).sort_values("native", ascending=False, kind="stable")
            .drop_duplicates(["signal_at", "contract", "verdict"]))


def settlement_counts(scored, observed):
    from score_entry_binance_candle_funding_paper_costs import READY_LAG

    completed = scored.complete_at.le(observed)
    pending = completed & scored.net_pct.isna()
    late = pending & (scored.complete_at + READY_LAG).le(observed)
    return {"sealed_clocks": len(scored), "funded_clocks": int(scored.net_pct.notna().sum()),
            "awaiting_four_hours": int((~completed).sum()), "due_without_receipts": int(pending.sum()),
            "funding_window_open_after_close": int((pending & ~late).sum()),
            "due_without_verified_settlement_after_lag": int(late.sum())}


def read_forecasts(db, plan, observed):
    sealed = pd.read_sql_query("""SELECT signal_at,sealed_at,probabilities FROM paper_joint_return_scale_forecast
                                  WHERE revision=? AND joint_revision=? AND sealed_at<=?""",
                               db, params=(plan["revision"], plan["joint_revision"], observed.isoformat()))
    for column in ("signal_at", "sealed_at"):
        sealed[column] = pd.to_datetime(sealed[column], format="ISO8601")
    return sealed


def verified_actions(db, plan, offers, observed, checked, sealed):
    matched = offers.merge(sealed, on="signal_at", validate="one_to_one")
    if (len(matched) != len(sealed) or not matched.decided_at.le(matched.sealed_at).all()
            or not matched.sealed_at.lt(matched.timestamp).all() or not matched.signal_at.gt(pd.Timestamp(plan["registered_at_kst"])).all()):
        raise ValueError("A forward return score must follow its original joint seal and precede its fill")
    evidence = payouts.read(db, plan["joint_revision"], offers, checked)
    money = list(payouts.PAYOUTS.values())
    exact = evidence.loc[evidence.complete_at.le(observed), ["signal_at", *money]]
    matched = matched.merge(exact, on="signal_at", how="left", validate="one_to_one")
    payload = pd.DataFrame.from_records(matched.pop("probabilities").map(json.loads))
    names = [f"{role}_leader_{side}_probability" for role in ("long", "short") for side in ("long", "short")]
    if (set(payload) != set(names) or not payload[names].apply(lambda column: column.between(0., 1.)).all(axis=None)
            or (payload[names[:2]].sum(axis=1) > 1. + 1.e-10).any() or (payload[names[2:]].sum(axis=1) > 1. + 1.e-10).any()):
        raise ValueError("Every sealed contract needs two finite, mutually exclusive probabilities")
    return actions(matched.join(payload))


def summarize(db, plan, offers, observed, checked, *, reference=None):
    import score_entry_binance_candle_funded_return_scale as model

    four = model.calibration.paid_four
    sealed = read_forecasts(db, plan, observed)
    result = {"status": "awaiting_first_publication" if sealed.empty else "observing", "revision": plan["revision"],
              "registered_at_kst": plan["registered_at_kst"], "mode": "paper_only"}
    if sealed.empty:
        return result
    candidates = verified_actions(db, plan, offers, observed, checked, sealed)
    raw = four.native_control(candidates)
    ranked = four.top(candidates, ["probability"])
    booked = four.STUDY.AUDIT.execute(ranked.loc[ranked.probability.ge(TARGET)], "probability")
    raw_booked = four.STUDY.AUDIT.execute(raw.loc[raw.probability.ge(TARGET)], "probability")
    rank_book = four.STUDY.AUDIT.execute(ranked, "probability")

    def measure(scored, control, entries, raw_entries, ordering):
        paid = entries.loc[entries.net_pct.notna()]
        proof = four.compare(control.dropna(subset=["net_pct"]), paid, ordering.dropna(subset=["net_pct"]))
        counts = settlement_counts(scored, observed)
        return {**counts,
                "at_55": proof["paid"], "raw_at_55": four.STUDY.AUDIT.quality(raw_entries)["verified"],
                "policy_attribution": model.policy_attribution(scored, control, entries, raw_entries),
                "net_delta_at_same_count_pct": proof["net_delta_at_same_count_pct"], "score_order": proof["score_order"],
                "passes_forward_55_profit_and_score": bool(not counts["due_without_receipts"] and proof["passes_with_same_count_improvement"])}

    result["overall"] = measure(ranked, raw, booked, raw_booked, rank_book)
    result["by_regime"] = {regime: measure(*(table.loc[table.market_regime.eq(regime)] for table in
                                               (ranked, raw, booked, raw_booked, rank_book))) for regime in model.SCORE.STATES}
    for regime, report in (("all", result["overall"]), *result["by_regime"].items()):
        rows = candidates if regime == "all" else candidates.loc[candidates.market_regime.eq(regime)]
        report["same_contract_direction_score_order"] = model.direction_order(rows)
    if reference is not None:
        reference_seals = read_forecasts(db, reference, observed)
        matched = reference_seals.merge(sealed[["signal_at", "sealed_at"]], on="signal_at", suffixes=("", "_trial"), validate="one_to_one")
        if len(matched) != len(sealed) or not matched.sealed_at.le(matched.sealed_at_trial).all():
            raise ValueError("Every recalibrated forecast needs an earlier fixed forecast at the same clock")
        control = verified_actions(db, reference, offers, observed, checked, matched)
        control_rank = four.top(control, ["probability"])
        control_book = four.STUDY.AUDIT.execute(control_rank.loc[control_rank.probability.ge(TARGET)], "probability")

        def reference_summary(rows, trial_rank, ref_rank, trial_book, ref_book, *, by_decision=False):
            attribution = model.policy_attribution(trial_rank, ref_rank, trial_book, ref_book)
            return {"same_contract_direction_score_order": model.direction_order(rows)["fixed"],
                    "at_55": four.metric(ref_book.dropna(subset=["net_pct"])),
                    "policy_attribution": attribution if by_decision else attribution["overall"]}

        compared = (control, ranked, control_rank, booked, control_book)
        result["reference"] = {"revision": reference["revision"], "comparison_starts_at_kst": sealed.signal_at.min().isoformat(),
                               "policy_attribution_labels": {"fixed": plan["mode"], "raw": reference["mode"]},
                               **reference_summary(*compared, by_decision=True),
                               "by_regime": {state: reference_summary(*(rows.loc[rows.market_regime.eq(state)] for rows in compared))
                                             for state in model.SCORE.STATES}}
    return result


if __name__ == "__main__":
    import argparse
    import joblib
    import score_entry_binance_candle_joint_direction_shadow as shadow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = joblib.load(shadow.PLAN)["metadata"]
    print(json.dumps(register(parent), ensure_ascii=False), flush=True)
