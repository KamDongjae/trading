"""Reprice confirmed and resting stops on the original Binance cross-section entries."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_conditional_tail_walk as tails
import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_funded_calibrated_exits as exits
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, epoch_ms, parse_events
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


ARCHIVE, REPLAY, STUDY = confidence.ARCHIVE, confidence.replay, confidence.STUDY
REF, EARLY, STOP = confidence.REF, exits.EARLY, exits.STOP
OUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_cross_section_confirmed_exits")
CACHE = OUT.parent / ".cache/binance_cross_section_confirmed_exit_events.json"
FIXED = EARLY.FIXED
RECIPES = {FIXED: {}, "resting_stop_5": {"stop": 5.}, "resting_stop_8": {"stop": 8.},
           "resting_stop_8_take_4": {"stop": 8., "take": 4.}, "closed_3_of_5_below_minus_5": {"confirmed": 5.},
           "closed_3_of_5_below_minus_8": {"confirmed": 8.}, "closed_3_of_5_with_hard_cap": {"confirmed": 5., "hard_stop": 12.}}
FIELDS = [*REF.CLOCK, "contract", "ticker", "verdict", "probability", "net_pct", "cohort"]
KEYS = [*REF.KEYS, "verdict"]


def books():
    prior, sources = confidence.training_book()
    history, _, terms, _ = ARCHIVE.sources()
    fresh, fresh_hash = tails.fresh_entries(terms)
    failed, policy_hash = tails.confirmation(history)
    controls = pd.concat([REPLAY.entries(prior).assign(cohort="prior_2025"), REPLAY.entries(history), fresh], ignore_index=True)
    ordered = controls.sort_values("timestamp")
    if (ordered.timestamp.shift(-1).lt(ordered.complete_at).any() or not ordered.signal_at.is_unique
            or not np.isfinite(ordered.net_pct).all()):
        raise ValueError("The fixed-score control must retain one exact position per non-overlapping four-hour clock")
    rows = pd.concat([controls, failed], ignore_index=True)
    if rows.groupby(KEYS)[["timestamp", "complete_at", "net_pct"]].nunique().gt(1).any(axis=None):
        raise ValueError("Every reused entry must have an identical original funded receipt")
    unique = EARLY.position_index(rows.drop_duplicates(KEYS).assign(log_atr=0.))
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    hashes = {**sources, tails.fresh.OUT.name: fresh_hash, tails.reviews.OUT.name: policy_hash,
              **{path.name: sha256(path.read_bytes()).hexdigest() for path in refs}}
    return unique, EARLY.position_index(controls), EARLY.position_index(failed), terms, hashes


def simulate(bars, minutes, side, atr, *, confirmed=None, hard_stop=None, **recipe):
    if confirmed is None:
        return STOP.simulate(bars, minutes, side, atr, **recipe)
    fixed = STOP.simulate(bars, minutes, side, atr, stop=hard_stop)
    breached = STOP.net_at_price(bars[0, 0], bars[:, 3], side) <= -confirmed
    # A missing traded minute cannot contribute either a breach or a confirmation.
    count = np.convolve(breached.astype(int), np.ones(5, dtype=int), mode="valid") if len(bars) >= 5 else np.array([])
    offsets = np.flatnonzero((count >= 3) & (minutes[4:] - minutes[:-4] == 4) & breached[4:]) + 4
    if len(offsets):
        fill = offsets[0] + 1
        if fill < len(bars) and minutes[fill] <= fixed[1]:
            return float(bars[fill, 0]), int(minutes[fill]), "confirmed_adverse_closes", False
    return fixed


def seed_funding(rows, paths, observed, *, cache=CACHE):
    files = ("binance_direction_pair_stop_funding.json", "binance_universe_protective_exit_funding.json",
             "binance_prefill_exit_funding.json", "binance_funded_expanded_entry_exit_events.json")
    seeded = json.loads(cache.read_bytes()) if cache.is_file() else {}
    for path in (CACHE, *(CACHE.with_name(name) for name in files)):
        if path == cache:
            continue
        if path.is_file():
            for key, value in json.loads(path.read_bytes()).items():
                seeded.setdefault(key, value)
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    for ticker, group in rows.groupby("ticker"):
        file = directory / f"binance_{ticker}_funding.csv"
        if not file.is_file():
            continue
        raw = pd.read_csv(file, usecols=["ts_kst", "funding_rate", "mark_price"], parse_dates=["ts_kst"]).set_index("ts_kst")
        if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
            continue
        for row in group.itertuples():
            if row.Index not in paths:
                continue
            start, end = row.signal_at - MAX_PRIOR_AGE, min(row.complete_at + exits.AUDIT.CASH.OUTSIDE, observed)
            key = f"{row.contract}/{start.isoformat()}/{end.isoformat()}"
            if key in seeded:
                continue
            view = raw.loc[start:end]
            events = [{"symbol": row.contract, "fundingTime": epoch_ms(stamp), "fundingRate": rate, "markPrice": mark}
                      for stamp, (rate, mark) in view.iterrows() if np.isfinite(rate) and np.isfinite(mark)]
            bars, _ = paths[row.Index]
            side = 1 if row.verdict == "LONG" else -1
            reference = STOP.net_at_price(bars[0, 0], bars[-1, 3], side)
            try:
                exact = cashflows(row._replace(net_pct=reference), bars[0, 0],
                                  parse_events(events, row.contract, start, end), require_after=True)
            except ValueError:
                continue
            if np.isclose(exact["all_in_net_pct"], row.net_pct, atol=1.e-9, rtol=0.):
                seeded[key] = events
    write_json(cache, seeded)


def compare(book, candidate, baseline):
    result = exits.paired_result(book, candidate, baseline)
    trial, fixed = candidate.reindex(book.index).net_pct, baseline.reindex(book.index).net_pct
    verified = trial.notna() & fixed.notna()
    cut, hold = trial.loc[verified], fixed.loc[verified]
    return {**result, "wins_created": int((cut.gt(0.) & hold.le(0.)).sum()),
            "wins_lost": int((cut.le(0.) & hold.gt(0.)).sum()),
            "eight_pct_losses_avoided": int(hold.le(-8. + 1.e-10).sum() - cut.le(-8. + 1.e-10).sum()),
            "fifteen_pct_losses_avoided": int(hold.le(-15. + 1.e-10).sum() - cut.le(-15. + 1.e-10).sum()),
            "fixed_4h_target": observed_target(hold)}


def assess(controls, failed, alternatives):
    prior, held = (controls.loc[controls.signal_at.lt(REF.START)], controls.loc[controls.signal_at.ge(REF.START)])
    learned = {label: exits.approved(group, alternatives) for label, group in prior.groupby(["market_regime", "verdict"])}
    checked = pd.concat([held, failed.loc[~failed.index.isin(held.index)]])
    groups = [alternatives[learned.get(label, FIXED)].reindex(group.index)
              for label, group in checked.groupby(["market_regime", "verdict"])]
    changed = {**alternatives, "prior_selected_by_regime_and_side": pd.concat(groups)}
    scopes = {"all": held, "failed_52_5_cut_diagnostic": failed, **dict(tuple(held.groupby("cohort"))),
              **{f"regime/{state}": held.loc[held.market_regime.eq(state)] for state in confidence.REGIMES}}
    results = {name: {policy: compare(rows, positions, alternatives[FIXED])
                      for policy, positions in changed.items()} for name, rows in scopes.items()}
    return {"historical_2025_positions": len(prior), "independent_2026_positions": len(held),
            "learned_before_2026": {"/".join(key): value for key, value in learned.items()}, "independent": results}


def main():
    book, controls, failed, terms, hashes = books()
    plan = {"positions": ARCHIVE.cross.RECORD(book.sort_values(["signal_at", "contract", "verdict"]), FIELDS),
            "control_positions": ARCHIVE.cross.RECORD(controls, KEYS), "failed_cut_positions": ARCHIVE.cross.RECORD(failed, KEYS)}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (any(report[key] != value for key, value in terms.items())
                or report["sources"] != hashes or report["recipes"] != RECIPES or report["seal_sha256"] != STUDY.proof_hash(plan)
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("Do not change the frozen contracts, holding windows or exit recipes after pricing")
    else:
        report = {**terms, "status": "sealed_before_exit_replay", "observed_at_kst": kst_now().isoformat(),
                  "sources": hashes, "recipes": RECIPES, "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
        write_json(OUT, report)
    observed = pd.Timestamp(report["observed_at_kst"])
    paths, coverage = STOP.brackets.minute_paths(book, observed=observed)
    seed_funding(book, paths, observed)
    verified, cash, errors = exits.verify_funding(book, paths, observed, CACHE)
    alternatives, audited = EARLY.funded_exits(verified.dropna(subset=["price_net_pct"]), paths, cash,
                                               policies=RECIPES, simulator=simulate)
    proof = assess(controls, failed, alternatives)
    proof["fixed_4h_verified_positions"] = len(audited)
    proof["failed_cut_exit_samples"] = {name: ARCHIVE.cross.RECORD(frame.reindex(failed.index), [
        *KEYS, "net_pct", "exit_minute", "exit_reason"]) for name, frame in alternatives.items()}
    write_json(OUT, {**report, "status": "incomplete_pricing" if errors else "historical_validation",
        "minute_quote_coverage": coverage, "funding_errors": errors, "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": ("Retain the exact original entries, direction, score, fees, slippage and four-hour reservation. Confirm "
                  "resting stops against traded-minute ranges and gap opens. For a closed-minute stop, require three breaches in five "
                  "consecutive traded minutes and fill at the next available traded open. Reconcile the original cashflows and "
                  "charge adverse funding on ambiguous exit minutes. Select any adaptive stop using only paid 2025 evidence. "
                  "Keep the original four-hour target visible separately from any shorter hold.")})
    for name in ("all", "failed_52_5_cut_diagnostic"):
        print(name)
        for recipe, row in proof["independent"][name].items():
            paid = row["pessimistic_funding"]["verified"]
            print(recipe, paid["wins"], paid["n"], round(row["increment_vs_fixed_net_pct"], 2),
                  row["eight_pct_losses_avoided"], row["qualified"])


if __name__ == "__main__":
    main()
