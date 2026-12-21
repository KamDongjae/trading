"""Freeze and confirm paper entry cutoffs for the raw price direction model."""

from decimal import Decimal
import json
from math import isfinite

import pandas as pd

from score_entry_binance_candle_funding_broader_calibration import LOOKBACK
from score_entry_binance_candle_funding_paper_costs import READY_LAG
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, observed_target, score_win_order


CUTS = (TARGET, .575, .60)
MIN_COMPENSATED_WIN_PCT = 40
WIN_RETURN_PREMIUM = Decimal("1.2")
REGIMES = tuple(state for state in STATES if state != "unknown")
REVIEW_HOURS = 6
FAILED_STATES = ("confirmation_failed", "performance_failed")
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_raw_price_direction_policy_review (
    revision TEXT NOT NULL,
    block_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL CHECK(sealed_at >= block_at),
    rules TEXT NOT NULL,
    PRIMARY KEY(revision, block_at)
);
"""


def disjoint_entries(rows):
    if not rows or "fill_at" not in rows[0]:
        return rows  # Older observation tapes already supply their reserved clocks.
    entries, available_at = [], pd.Timestamp.min
    for row in sorted(rows, key=lambda item: item["signal_at"]):
        start, end = (pd.Timestamp(row[key]) for key in ("fill_at", "complete_at"))
        if start >= available_at:
            entries.append(row)
            available_at = end
    return entries


def matched_trade_outcomes(rows, trial_cut=TARGET):
    months = {}
    for arm, score, floor in (("trial", "probability", trial_cut), ("fixed", "fixed_score", TARGET)):
        for row in disjoint_entries([row for row in rows if row[score] is not None and row[score] >= floor]):
            months.setdefault(row["signal_at"][:7], {"trial": [], "fixed": []})[arm].append(row)
    arms = {"trial": [], "fixed": []}
    reserved, by_month, pending = {}, {}, {}
    for month, positions in sorted(months.items()):
        ranked = {arm: sorted(positions[arm], key=lambda row: (-row[score], row["signal_at"]))
                  for arm, score in (("trial", "probability"), ("fixed", "fixed_score"))}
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
        omissions[month] = {key: result[key] for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided", "fixed", "trial")}
    return {**results(), "reserved_positions_by_month": reserved, "matched_positions_by_month": by_month,
            "missing_matched_funding_clocks_by_month": pending, "omit_each_month": omissions}


def funded_performance_gate(paid, reference=None):
    """Use the 55%+ matched control's funded return as the bar for lower win rates."""
    reference_n = reference["n"] if reference else 0
    reference_product = None
    benchmark = None
    if reference_n:
        wins = reference["wins"]
        average = reference["mean_net_pct"]
        if average is not None and isfinite(average):
            reference_product = Decimal(str(average)) * (100 * wins)
            benchmark = {"n": reference_n, "win_pct": 100 * wins / reference_n, "mean_net_pct": average}
            if 100 * wins < round(TARGET * 100) * reference_n or average <= 0.:
                reference_product = None
    threshold = float(WIN_RETURN_PREMIUM * reference_product / reference_n) if reference_product is not None else None
    n, wins = paid["n"], paid["wins"]
    mean_pct = paid["mean_net_pct"]
    product, criterion = None, None
    awaiting_reference = False
    if n and mean_pct is not None and isfinite(mean_pct):
        weighted_return = Decimal(str(mean_pct)) * (100 * wins)
        product = float(weighted_return / n)
        if 100 * wins >= round(TARGET * 100) * n and mean_pct > 0.:
            criterion = "win_rate_at_least_55_with_positive_return"
        elif MIN_COMPENSATED_WIN_PCT * n <= 100 * wins < round(TARGET * 100) * n and mean_pct > 0.:
            awaiting_reference = reference_product is None
            if not awaiting_reference and weighted_return * reference_n > WIN_RETURN_PREMIUM * reference_product * n:
                criterion = "win_rate_times_mean_net_return"
    return {"passes": criterion is not None, "criterion": criterion,
            "win_rate_times_mean_net_pct": product, "product_threshold_exclusive": threshold,
            "reference": benchmark, "reference_qualifies": reference_product is not None,
            "awaiting_reference": awaiting_reference}


def matched_reference(matched):
    if not matched["missing_matched_funding_clocks_by_month"]:
        return matched["fixed"]
    return None


def proof(rows, cut, *, diagnostics=False):
    admitted = disjoint_entries([row for row in rows if row["probability"] >= cut])
    verified = [row for row in admitted if row["trial_net"] is not None and row["price_sign"] is not None
                and row.get("fixed_price_sign", row["price_sign"]) is not None]
    net = pd.Series([row["trial_net"] for row in verified], dtype=float)
    months = {row["signal_at"][:7] for row in verified}
    matched = matched_trade_outcomes(rows, cut)
    enough = (len(admitted) == len(verified) >= MIN_CALIBRATION and len(months) >= MIN_CONFIRMATION_MONTHS
              and len(matched["matched_positions_by_month"]) >= MIN_CONFIRMATION_MONTHS
              and matched["positions_per_arm"] >= MIN_CALIBRATION and not matched["missing_matched_funding_clocks_by_month"])
    paid = observed_target(net)
    reference = matched_reference(matched)
    performance = funded_performance_gate(paid, reference)
    compensated = performance["criterion"] == "win_rate_times_mean_net_return"
    matched_performance = funded_performance_gate(matched["trial"], reference)
    trimmed = observed_target(net.drop(net.idxmax())) if len(net) else paid
    entry_months = pd.Series([row["signal_at"][:7] for row in verified], dtype=str)
    omitted = {month: observed_target(net.loc[entry_months.ne(month)]) for month in sorted(months)}
    matched_folds = matched["omit_each_month"]
    omitted_performance = {month: funded_performance_gate(item, matched_folds.get(month, {}).get("fixed") if reference else None)
                           for month, item in omitted.items()}
    compensated_folds = {month for month, item in matched_folds.items()
                         if compensated and funded_performance_gate(item["trial"], item["fixed"])["criterion"]
                         == "win_rate_times_mean_net_return"}
    price_gain = sum(int(row["price_sign"] == (1 if row["verdict"] == "LONG" else -1))
                     - int(row.get("fixed_price_sign", row["price_sign"]) == (1 if row["fixed_side"] == "LONG" else -1))
                     for row in verified)
    score_cohort = disjoint_entries([row for row in rows if row.get("score_valid", True)])
    realized_scores = pd.DataFrame([row for row in score_cohort if row["trial_net"] is not None],
                                   columns=["probability", "trial_net", "verdict"]).rename(columns={"trial_net": "net_pct"})
    ordering = score_win_order(realized_scores, "probability", ("verdict",))
    checks = {
        "sufficient_settled_and_matched_trades": enough,
        "win_rate_and_profit": performance["passes"] and (not compensated or matched_performance["passes"]),
        "without_best_trade": funded_performance_gate(trimmed, reference)["passes"],
        "each_month_omission": all(item["passes"] for item in omitted_performance.values()),
        "price_direction_not_worse": price_gain >= 0,
        "order_of_winners_and_losses": ordering["win_loss_pairs"] >= MIN_CALIBRATION and ordering["winning_score_higher_pct"] > 50.,
        "equal_count_each_month_omission": all(
            item["positions_per_arm"] > 0 and item["net_delta_pct_points"] > 0.
            and (item["losses_avoided"] > 0 or month in compensated_folds) for month, item in matched_folds.items()),
    }
    return {"enough_evidence": bool(enough), "admitted_clocks": len(admitted), "verified_clocks": len(verified),
            "verified_trade_months": len(months), "funded": paid, "performance_gate": performance, "funded_without_best_trade": trimmed,
            "funded_omit_each_entry_month": omitted, "performance_gate_omit_each_entry_month": omitted_performance,
            "extra_correct_price_directions_on_same_clocks": price_gain, "score_order": ordering,
            "matched_trade_count_and_cost": matched,
            **({"failed_checks": [name for name, passed in checks.items() if not passed]} if diagnostics else {}),
            "passes": all(checks.values())}


def recent_performance(returns, reference=None):
    sample = pd.Series(list(returns), dtype=float).iloc[-MIN_CALIBRATION:]
    verified = sample.dropna()
    paid = observed_target(verified)
    performance = funded_performance_gate(paid, reference)
    enough = len(verified) == MIN_CALIBRATION
    return {"window_positions": MIN_CALIBRATION, "observed_positions": len(sample), "funded": paid, "performance_gate": performance,
            "missing_positions": len(sample) - len(verified), "enough_evidence": enough,
            "passes": bool(enough and performance["passes"])}


def monitor_rule(rows, cut, confirmed_at):
    later = [row for row in rows if row["signal_at"] > confirmed_at]
    held = disjoint_entries([row for row in later if row["probability"] >= cut])
    reference = None
    if len(held) >= MIN_CALIBRATION:
        start, end = held[-MIN_CALIBRATION]["signal_at"], held[-1]["signal_at"]
        matched = matched_trade_outcomes([row for row in later if start <= row["signal_at"] <= end], cut)
        if matched["positions_per_arm"] == MIN_CALIBRATION:
            reference = matched_reference(matched)
    performance = recent_performance((row["trial_net"] if row["price_sign"] is not None else None for row in held), reference)
    return {**performance, "first_signal_at_kst": held[-MIN_CALIBRATION]["signal_at"] if len(held) >= MIN_CALIBRATION
            else (held[0]["signal_at"] if held else None), "latest_signal_at_kst": held[-1]["signal_at"] if held else None}


def next_state(rows, previous, checked, *, cuts=CUTS):
    cut = previous.get("cut")
    if cut is not None and previous["status"] not in FAILED_STATES:
        expected = [row for row in rows if row["signal_at"] > previous["selected_at_kst"]]
        forward = proof(expected, cut, diagnostics=True)
        status = "awaiting_confirmation"
        if forward["enough_evidence"]:
            if forward["performance_gate"]["awaiting_reference"]:
                status = "awaiting_matched_reference"
            else:
                status = "confirmed" if forward["passes"] else "confirmation_failed"
        confirmation = previous.get("confirmed_at_kst")
        result = {**previous, "status": status, "forward": forward}
        if confirmation is not None:
            recent = monitor_rule(rows, cut, confirmation)
            result["post_confirmation"] = recent
            if recent["enough_evidence"] and not recent["passes"]:
                result["status"] = "awaiting_matched_reference" if recent["performance_gate"]["awaiting_reference"] else "performance_failed"
        elif status == "confirmed":
            result["confirmed_at_kst"] = checked.isoformat()
        return result
    recent = [row for row in rows if row["signal_at"] >= (checked - LOOKBACK).isoformat()]
    training = [(cut, proof(recent, cut, diagnostics=True)) for cut in cuts]
    candidates = [(min(item["net_delta_pct_points"] for item in evidence["matched_trade_count_and_cost"]["omit_each_month"].values()),
                   evidence["verified_clocks"], -cut, evidence) for cut, evidence in training if evidence["passes"]]
    if not candidates:
        scorable = disjoint_entries([row for row in recent if row.get("score_valid", True)])
        return {"status": "awaiting_training", "cut": None,
                "settled_training_clocks": sum(row["trial_net"] is not None and row["price_sign"] is not None for row in scorable),
                "training_reason": "performance_checks_failed" if any(item["enough_evidence"] for _, item in training)
                else "insufficient_settled_and_matched_trades",
                "cut_evidence": {f"{cutoff:.3f}": {
                    **{key: item[key] for key in ("admitted_clocks", "verified_clocks", "verified_trade_months", "performance_gate", "failed_checks")},
                    "matched_positions_per_arm": item["matched_trade_count_and_cost"]["positions_per_arm"]}
                    for cutoff, item in training}}
    _, _, negative_cut, evidence = max(candidates, key=lambda candidate: candidate[:3])
    return {"status": "awaiting_confirmation", "cut": -negative_cut, "selected_at_kst": checked.isoformat(), "training": evidence}


def restore_confirmation_times(previous, snapshots, *, selected_field="selected_at_kst"):
    missing = {state for state, rule in previous.items() if rule["status"] == "confirmed" and "confirmed_at_kst" not in rule}
    if not missing:
        return
    for row in snapshots:
        past = json.loads(row["rules"])
        for state in tuple(missing):
            rule = past.get(state, {})
            if rule.get("status") == "confirmed" and rule.get(selected_field) == previous[state][selected_field]:
                previous[state]["confirmed_at_kst"] = row["sealed_at"]
                missing.remove(state)
        if not missing:
            break


def review(db, revision, regimes, checked, *, cuts=CUTS):
    block = checked.floor(f"{REVIEW_HOURS}h").isoformat()
    latest = db.execute("""SELECT block_at,sealed_at,rules FROM paper_raw_price_direction_policy_review
                           WHERE revision=? AND sealed_at<=? ORDER BY block_at DESC LIMIT 1""",
                        (revision, checked.isoformat())).fetchone()
    if latest is None or latest["block_at"] != block:
        previous = {} if latest is None else json.loads(latest["rules"])
        if latest is not None:
            restore_confirmation_times(previous, db.execute("""SELECT sealed_at,rules FROM paper_raw_price_direction_policy_review
                                       WHERE revision=? AND sealed_at<=? ORDER BY block_at""", (revision, latest["sealed_at"])))
        rules = {state: next_state([row for row in regimes[state] if pd.Timestamp(row["complete_at"]) + READY_LAG <= checked],
                                   previous.get(state, {}), checked, cuts=cuts) for state in REGIMES}
        with db:
            db.execute("INSERT OR IGNORE INTO paper_raw_price_direction_policy_review VALUES (?,?,?,?)",
                       (revision, block, checked.isoformat(), json.dumps(rules, allow_nan=False)))
        latest = db.execute("SELECT block_at,sealed_at,rules FROM paper_raw_price_direction_policy_review WHERE revision=? AND block_at=?",
                            (revision, block)).fetchone()
        if latest["sealed_at"] > checked.isoformat():
            raise ValueError("A paper rule cannot be read before its review was sealed")
    return {"status": "reviewed", "cadence_hours": REVIEW_HOURS, "block_kst": latest["block_at"],
            "sealed_at_kst": latest["sealed_at"], "by_regime": json.loads(latest["rules"])}


def admission(db, revision, signal, state, probability):
    latest = db.execute("""SELECT sealed_at,rules FROM paper_raw_price_direction_policy_review
                           WHERE revision=? AND sealed_at<? ORDER BY block_at DESC LIMIT 1""",
                        (revision, signal.isoformat())).fetchone()
    if latest is None:
        return {"status": "awaiting_review", "eligible": False}
    rule = json.loads(latest["rules"]).get(state, {})
    cut = rule.get("cut")
    status = rule.get("status", "awaiting_training")
    evidence = (rule.get("forward") or {}).get("performance_gate", {})
    if (status == "confirmed" and evidence.get("criterion") == "win_rate_times_mean_net_return"
            and not evidence.get("reference_qualifies")):
        status = "awaiting_matched_reference"
    return {"status": status, "cut": cut, "review_sealed_at_kst": latest["sealed_at"],
            "eligible": status == "confirmed" and probability >= cut}
