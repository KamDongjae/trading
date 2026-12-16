"""Separate entry and exit-time effects while retaining every original Binance trade."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_cross_section_confirmed_exits as source
import score_entry_binance_candle_funded_entry_timing as timing
from score_entry_binance_funding_payments import parse_events
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


STUDY, REF, ARCHIVE, REPLAY = source.STUDY, source.REF, source.ARCHIVE, source.REPLAY
OUT = source.OUT.with_stem("score_entry_binance_candle_entry_boundary_replay")
BASE, LAST, HOLD, MINUTE = timing.BASE, timing.LAST, timing.HOLD, timing.MINUTE
FIXED = "fixed_5m"
MODES = (FIXED, "fixed_up_to_10m", "fixed_up_to_15m", "wait_after_chase", "quiet_after_fast_move")
FIELDS = [*source.FIELDS, "latest_delay"]


def reserved_delays(book):
    book = book.sort_values("signal_at")
    limit = (book.timestamp.shift(-1) - book.signal_at - HOLD * MINUTE) / MINUTE
    limit = limit.fillna(LAST).clip(upper=LAST).astype(int)
    if not limit.between(BASE, LAST).all():
        raise ValueError("An unchanged four-hour entry must fit before the next original position")
    return limit


def book_and_sources():
    book, controls, failed, terms, hashes = source.books()
    report_bytes = source.OUT.read_bytes()
    previous = json.loads(report_bytes)
    if (previous["status"] != "historical_validation" or previous["sources"] != hashes
            or any(previous[key] != value for key, value in terms.items())
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or previous["evidence"]["fixed_4h_verified_positions"] != len(book)):
        raise ValueError("Entry replays require the same exact price and funding baseline")
    limits = pd.concat([reserved_delays(controls), reserved_delays(failed)]).groupby(level=[0, 1, 2]).min()
    if not book.index.isin(limits.index).all():
        raise ValueError("Each original candidate needs a maximum allowed entry delay")
    return book.assign(latest_delay=limits), controls, failed, terms, {
        **hashes, source.OUT.name: sha256(report_bytes).hexdigest(), source.CACHE.name: sha256(source.CACHE.read_bytes()).hexdigest()}


def entry_offsets(minute_path, side, limit):
    offsets = {FIXED: BASE, "fixed_up_to_10m": min(10, limit), "fixed_up_to_15m": limit,
               "wait_after_chase": BASE, "quiet_after_fast_move": BASE}
    # At minute five, use only the close of minute three. Leave minute four between observation and modeled fill.
    reference = minute_path[0, 0]
    last_known = BASE - 2
    if minute_path[0, 2] <= 0. or minute_path[last_known, 2] <= 0.:
        return offsets
    sign = 1. if side == "LONG" else -1.
    known = sign * 100. * (minute_path[last_known, 1] / reference - 1.)
    chase = known >= .50
    fast = abs(known) >= .75
    if chase:
        offsets["wait_after_chase"] = limit
    if fast:
        offsets["quiet_after_fast_move"] = limit
    for delay in range(BASE + 1, limit):
        bar = delay - 2
        if minute_path[bar, 2] <= 0.:
            continue
        move = sign * 100. * (minute_path[bar, 1] / reference - 1.)
        if chase and offsets["wait_after_chase"] == limit and move <= .25:
            offsets["wait_after_chase"] = delay
        recent = minute_path[bar - 2:bar + 1]
        if (fast and offsets["quiet_after_fast_move"] == limit and (recent[:, 2] > 0.).all()
                and abs(move) <= abs(known) and 100. * np.max(np.abs(np.diff(np.log(recent[:, 1])))) <= .20):
            offsets["quiet_after_fast_move"] = delay
    return offsets


def price_parts(path, side, offset, baseline, trial):
    sign = 1. if side == "LONG" else -1.
    entry0, entry1 = path[BASE, 0], path[offset, 0]
    close0, close1 = path[BASE + HOLD - 1, 1], path[offset + HOLD - 1, 1]
    net00, net11 = baseline["price_net_pct"], trial["price_net_pct"]
    net10 = source.STOP.net_at_price(entry1, close0, sign)
    net01 = source.STOP.net_at_price(entry0, close1, sign)
    entry = .5 * ((net10 - net00) + (net11 - net01))
    exit = .5 * ((net01 - net00) + (net11 - net10))
    funding = trial["funding_pct"] - baseline["funding_pct"]
    if not np.isclose(entry + exit + funding, trial["net_pct"] - baseline["net_pct"], rtol=0., atol=1.e-10):
        raise ValueError("Entry price, later exit and funding must reconcile with the whole return change")
    return float(entry), float(exit), float(funding), bool(sign * (close1 - entry1) > 0.)


def label_positions(book, paths, saved):
    def settle(row):
        path = paths.get(row.Index)
        if path is None:
            return row.Index, None, "missing complete minute path"
        start = row.signal_at - timing.MAX_PRIOR_AGE
        old_end = row.complete_at + source.exits.AUDIT.CASH.OUTSIDE
        key = f"{row.contract}/{start.isoformat()}/{old_end.isoformat()}"
        amounts = saved.get(key)
        if amounts is None:
            return row.Index, None, "verified original funding event window unavailable"
        events = parse_events(amounts, row.contract, start, old_end)
        offsets = entry_offsets(path, row.verdict, row.latest_delay)
        priced = {offset: timing.position(row, path, events, offset) for offset in set(offsets.values())}
        fixed = priced[BASE]
        if fixed["error"] is not None or not np.isclose(fixed["net_pct"], row.net_pct, rtol=0., atol=1.e-9):
            return row.Index, None, fixed["error"] or "original five-minute funded return differs"
        variants = {}
        for name, offset in offsets.items():
            current = priced[offset]
            if current["error"] is None:
                parts = price_parts(path, row.verdict, offset, fixed, current)
                variants[name] = {**current, **dict(zip(("entry_effect", "exit_effect", "funding_effect", "direction_hit"), parts, strict=True))}
            else:
                variants[name] = current
        return row.Index, variants, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(settle, book.itertuples()))
    errors = [{"signal_at": key[0].isoformat(), "contract": key[1], "reason": failure}
              for key, _, failure in checks if failure is not None]
    evaluated = {}
    original = book.drop(columns=["timestamp", "complete_at", "net_pct", "direction_hit"])
    fields = ["timestamp", "complete_at", "delay_minutes", "price_net_pct", "net_pct", "funding_pct", "error",
              "entry_effect", "exit_effect", "funding_effect", "direction_hit"]
    for mode in MODES:
        matched = {key: values[mode] for key, values, _ in checks if values is not None}
        data = pd.DataFrame.from_dict(matched, orient="index", columns=fields).reindex(book.index)
        evaluated[mode] = original.join(data, validate="one_to_one")
    return evaluated, errors


def compare(rows, original, delayed):
    fixed, trial = original.reindex(rows.index), delayed.reindex(rows.index)
    valid = fixed.net_pct.notna() & trial.net_pct.notna()
    fixed, trial = fixed.loc[valid], trial.loc[valid]
    ordered = trial.sort_values("timestamp")
    if ordered.timestamp.shift(-1).lt(ordered.complete_at).any():
        raise ValueError("A timing rule cannot consume the next reserved capital window")
    outcome = REPLAY.robust_comparison(fixed, trial)
    hits, prior_hits = int(trial.direction_hit.sum()), int(fixed.direction_hit.sum())
    components = {key: float(trial[key].sum()) for key in ("entry_effect", "exit_effect", "funding_effect")}
    if not np.isclose(sum(components.values()), outcome["net_delta_pct_points"], rtol=0., atol=1.e-8):
        raise ValueError("The matched return decomposition does not sum to the observed gain")
    direction_and_cost = {label: {
        "right_direction_net_losses": int((frame.direction_hit & frame.net_pct.le(0.)).sum()),
        "wrong_direction_net_wins": int((~frame.direction_hit & frame.net_pct.gt(0.)).sum())}
        for label, frame in (("original", fixed), ("delayed", trial))}
    return {**outcome, "scheduled": len(rows), "unverified": int((~valid).sum()), "direction_hits": hits,
            "original_direction_hits": prior_hits, "later_fills": int(trial.delay_minutes.gt(BASE).sum()),
            "direction_and_cost": direction_and_cost, "return_components_pct_points": components,
            "passes": bool(outcome["passes"] and valid.all() and hits >= prior_hits)}


def review(book, controls, failed, variants):
    latest_receipt = book.signal_at + (HOLD + book.latest_delay) * MINUTE + STUDY.AUDIT.SETTLEMENT_LAG
    calibration = controls.loc[latest_receipt.reindex(controls.index).lt(REF.START)]
    held = controls.loc[controls.signal_at.ge(REF.START)]
    fixed = variants[FIXED]
    rules = {}
    for key, past in calibration.groupby(["market_regime", "verdict"]):
        ratings = {name: compare(past, fixed, trial) for name, trial in variants.items()}
        accepted = {name: proof["net_delta_pct_points"] for name, proof in ratings.items() if proof["passes"]}
        rules[key] = max(accepted, key=accepted.get, default=FIXED)
    tested = pd.concat([held, failed.loc[~failed.index.isin(held.index)]])
    chosen = pd.concat([variants[rules.get(label, FIXED)].loc[rows.index] for label, rows in tested.groupby(["market_regime", "verdict"])])
    scopes = {"all": held, "failed_cut_diagnostic": failed, **dict(tuple(held.groupby("cohort"))),
              **{f"regime/{state}": rows for state, rows in held.groupby("market_regime")}}
    return {"sealed_positions": len(book), "training_positions": len(calibration), "held_positions": len(held),
            "latest_possible_training_receipt_kst": latest_receipt.loc[calibration.index].max().isoformat(),
            "frozen_by_context": {"/".join(key): value for key, value in rules.items()},
            "independent": {scope: {mode: compare(rows, fixed, trial) for mode, trial in {**variants, "prior_selected": chosen}.items()}
                            for scope, rows in scopes.items()}}


def main():
    book, controls, failed, terms, hashes = book_and_sources()
    plan = ARCHIVE.cross.RECORD(book.sort_values(["signal_at", "contract", "verdict"]), FIELDS)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (any(report[key] != value for key, value in terms.items()) or tuple(report["policies"]) != MODES
                or report["sources"] != hashes or report["seal_sha256"] != STUDY.proof_hash(plan)
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("Keep the original signals, costs and window reservations before repricing")
    else:
        report = {**terms, "status": "sealed_before_entry_replay", "observed_at_kst": kst_now().isoformat(),
                  "sources": hashes, "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "policies": MODES}
        write_json(OUT, report)
    paths, coverage = timing.quote_paths(book, observed=pd.Timestamp(report["observed_at_kst"]))
    variants, errors = label_positions(book, paths, json.loads(source.CACHE.read_bytes()))
    proof = review(book, controls, failed, variants)
    write_json(OUT, {**report, "status": "incomplete_pricing" if errors else "historical_validation", "funding_errors": errors,
        "quote_coverage": coverage, "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof), "scope": (
            "Retain the sealed score, contract, direction, transaction costs and four-hour hold. Delay only when it fits "
            "before the next original position. The two conditional rules read only completed traded candles with one full "
            "minute of lag; they either wait for a less expensive entry after chasing or wait for quiet after a fast move. "
            "Reconcile the exact five-minute reference and value both fills with their own funding cashflows. Separate price "
            "changes from the later opening and later closing price by averaging their marginal contributions in either order. "
            "These mixed endpoints explain the difference and do not represent additional trades.")})
    for name, row in proof["independent"]["all"].items():
        print(name, row["trial"]["wins"], row["trial"]["n"], row["later_fills"], row["direction_hits"],
              round(row["net_delta_pct_points"], 3), row["return_components_pct_points"], row["passes"])


if __name__ == "__main__":
    main()
