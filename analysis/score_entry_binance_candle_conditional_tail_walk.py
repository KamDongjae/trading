"""Test historical conditional price tails against future exact funded losses."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score_entry_binance_candle_absolute_cut_walk as reviews
import score_entry_binance_candle_cross_section_fresh_holds as fresh
import score_entry_binance_candle_direction_confidence as confidence
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


ARCHIVE, REPLAY, BASE = confidence.ARCHIVE, confidence.replay, confidence.BASE
REF, STUDY = confidence.REF, confidence.STUDY
OUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_conditional_tail_walk")
HOUR = pd.Timedelta(hours=1)
HOLD, HISTORY_DAYS, MIN_HISTORY = 4, 42, 24
PRICE_JUMP, FUNDED_LOSS, VOLUME_MULTIPLE = 6., -8., 2.
SHRINK, RETENTION = 12., (.60, .75, .90)
MODES = ("volatility", "historical_tail", "conditional_tail")
PRICE_LIMITS = (5., 10., 15.)
TAPE_FIELDS = ("coin_move", "relative_move", "volatility", "volume_multiple", "history_count", "matching_count",
               "unconditional_tail", "matched_tail", "volume_matched_tail")


def closed_inputs(path):
    bars = BASE.cross.dense.market.bars(path)
    hourly = 100. * np.log(bars.close).diff()
    move = hourly.rolling(HOLD).sum()
    vol = hourly.rolling(24, min_periods=18).std()
    amount = bars.value.where(bars.value.gt(0.)).rolling(HOLD).sum()
    normal = amount.groupby(amount.index.hour % HOLD).transform(lambda phase: phase.shift().rolling(42, min_periods=18).median())
    return pd.DataFrame({"coin_move": move, "volatility": vol, "volume_multiple": amount.div(normal)}).shift(freq=HOUR)


def historical_rates(history, current, sign):
    known = history.dropna(subset=["future_move", "relative_move", "volume_multiple"])
    wild = sign * known.future_move <= -PRICE_JUMP
    same_sign = (sign * known.relative_move < 0.) == (sign * current.relative_move < 0.)
    same_volume = known.volume_multiple.ge(VOLUME_MULTIPLE) == (current.volume_multiple >= VOLUME_MULTIPLE)
    exact = same_sign & same_volume
    prior = (int(wild.sum()) + .5) / (len(known) + 1.)
    on_sign = (int(wild.loc[same_sign].sum()) + SHRINK * prior) / (int(same_sign.sum()) + SHRINK)
    on_both = (int(wild.loc[exact].sum()) + SHRINK * on_sign) / (int(exact.sum()) + SHRINK)
    return len(known), int(exact.sum()), prior, on_sign, on_both


def attach(book, directory):
    bitcoin = closed_inputs(directory / "binance_BTC_1h.csv")
    steps = pd.to_timedelta(np.arange(2 * HOLD, 24 * HISTORY_DAYS + 1, 2 * HOLD), unit="h")

    def candidates(item):
        ticker, group = item
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return []
        inputs = bitcoin.copy() if ticker == "BTC" else closed_inputs(path)
        relative = inputs.coin_move if ticker == "BTC" else inputs.coin_move - bitcoin.coin_move.reindex(inputs.index)
        tape = inputs.assign(relative_move=relative, future_move=inputs.coin_move.shift(-HOLD))
        records = []
        for row in group.itertuples():
            if row.signal_at not in tape.index:
                continue
            current = tape.loc[row.signal_at]
            if current[list(TAPE_FIELDS[:4])].isna().any():
                continue
            prior = tape.reindex(row.signal_at - steps)
            sign = 1. if row.verdict == "LONG" else -1.
            rates = historical_rates(prior, current, sign)
            records.append((row.Index, *current[list(TAPE_FIELDS[:4])].tolist(), *rates))
        return records

    with ThreadPoolExecutor(max_workers=4) as pool:
        tape = pd.DataFrame([row for group in pool.map(candidates, book.groupby("ticker")) for row in group],
                            columns=["row", *TAPE_FIELDS]).set_index("row")
    return book.join(tape, validate="one_to_one")


def design(rows, mode):
    covered = rows.history_count.ge(MIN_HISTORY)
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    context = confidence.direction_design(rows, "fixed_slope")
    features = [context, rows.probability, sign, rows.volatility.fillna(0.).clip(0., 8.), covered]
    if mode != "volatility":
        features.append(rows.unconditional_tail.where(covered, 0.))
    if mode == "conditional_tail":
        features.extend([rows.matched_tail.where(covered, 0.) - rows.unconditional_tail.where(covered, 0.),
                         rows.volume_matched_tail.where(covered, 0.) - rows.matched_tail.where(covered, 0.),
                         np.tanh(-sign * rows.relative_move.fillna(0.) / 4.),
                         np.log1p(rows.volume_multiple.fillna(0.).clip(0., 10.))])
    return np.column_stack(features)


def predict(known, held):
    label = known.net_pct.le(FUNDED_LOSS)
    scores = {}
    for name in MODES:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.09, max_iter=400))
        model.fit(design(known, name), label, logisticregression__sample_weight=weighted_windows(known))
        scores[name] = model.predict_proba(design(held, name))[:, 1]
    return {name: held.assign(adverse_risk=probability) for name, probability in scores.items()}


def matched(control, trial, ranking, *, ascending):
    cells = REPLAY.GROUPS
    limit = trial.groupby(cells).size().rename("positions")
    rows = control.sort_values([ranking, "signal_at", "contract"], ascending=[ascending, True, True]).join(limit, on=cells)
    fixed = rows.loc[rows.groupby(cells).cumcount().lt(rows.positions)]
    comparison = REPLAY.robust_comparison(fixed, trial)
    return {**comparison, "large_losses_avoided": int(fixed.net_pct.le(FUNDED_LOSS).sum() - trial.net_pct.le(FUNDED_LOSS).sum()),
            "price_hits_difference": int(trial.direction_hit.sum() - fixed.direction_hit.sum())}


def evaluate(rows, volatility, cap):
    included = rows.adverse_risk.le(cap)
    chosen, vetoed = rows.loc[included], rows.loc[~included]
    raw = matched(rows, chosen, "probability", ascending=False)
    vol = matched(volatility, chosen, "adverse_risk", ascending=True)
    return {"risk_cap": cap, "funded": observed_target(chosen.net_pct),
            "large_losses": int(chosen.net_pct.le(FUNDED_LOSS).sum()), "same_count_raw": raw, "same_count_volatility": vol,
            "vetoed": observed_target(vetoed.net_pct), "large_losses_vetoed": int(vetoed.net_pct.le(FUNDED_LOSS).sum()),
            "passes": bool(raw["passes"] and vol["passes"] and raw["large_losses_avoided"] > 0
                           and vol["large_losses_avoided"] >= 0 and raw["price_hits_difference"] >= 0)}


def jump_limits(rows):
    adverse = 100. * np.expm1(rows.coin_move / 100.) * np.where(rows.verdict.eq("SHORT"), 1., -1.)
    result = {}
    for cap in PRICE_LIMITS:
        veto = adverse.ge(cap)
        kept = rows.loc[~veto]
        parity = matched(rows, kept, "probability", ascending=False)
        result[f"{cap:.0f}"] = {"funded": observed_target(kept.net_pct), "vetoed": observed_target(rows.loc[veto, "net_pct"]),
            "large_losses_vetoed": int(rows.loc[veto, "net_pct"].le(FUNDED_LOSS).sum()),
            "same_count_raw": parity, "passes": bool(parity["passes"] and parity["large_losses_avoided"] > 0
                                                    and parity["price_hits_difference"] >= 0)}
    return result


def confirmation(held):
    path = reviews.OUT.read_bytes()
    report = json.loads(path)
    proof = report["evidence"]
    if STUDY.proof_hash(proof) != report["evidence_sha256"]:
        raise ValueError("Use the original failed threshold and its frozen confirmation interval")
    transitions = proof["replays"]["chronological"][reviews.MODES[0]]["transitions"]["range/SHORT"]
    failure = next(row for row in transitions if row["status"] == "confirmation_failed")
    picked = next(row for row in transitions if row["status"] == "awaiting_confirmation")
    group = held.loc[held.market_regime.eq("range") & held.verdict.eq("SHORT") & held.probability.ge(picked["cut"])
                     & held.signal_at.gt(pd.Timestamp(picked["review_at_kst"]))
                     & (held.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(pd.Timestamp(failure["review_at_kst"]))]
    measured, expected = observed_target(group.net_pct), failure["confirmation"]["funded"]
    if measured["n"] != expected["n"] or not np.isclose(measured["sum_net_pct"], expected["sum_net_pct"]):
        raise ValueError("The tail readback must reproduce the exact original failed confirmation")
    return group, sha256(path).hexdigest()


def fresh_entries(terms):
    blob = fresh.OUT.read_bytes()
    report = json.loads(blob)
    if (report["status"] != "settled" or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("Use the independently sealed fresh raw admissions")
    candidates = REF.PARSE(pd.DataFrame(report["plan"]["forecasts"]))
    scored = REPLAY.entries(candidates)
    priced = scored.merge(ARCHIVE.cross.depth.leaders.receipt_rows(report["new_exact_receipts"]), on=REF.KEYS,
                          how="left", validate="one_to_one")
    long = priced.verdict.eq("LONG")
    return priced.assign(net_pct=priced.long_net_pct.where(long, priced.short_net_pct),
                         direction_hit=priced.price_sign.eq(np.where(long, 1., -1.))), sha256(blob).hexdigest()


def main():
    old, sources = confidence.training_book()
    held, _, terms, _ = ARCHIVE.sources()
    checks, review_hash = confirmation(held)
    additional, fresh_hash = fresh_entries(terms)
    offered = REPLAY.attach_prior(pd.concat([old, held, additional], ignore_index=True))
    windows = offered[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    if offered.duplicated(REF.KEYS).any() or windows.timestamp.shift(-1).lt(windows.complete_at).any() or not np.isfinite(offered.net_pct).all():
        raise ValueError("Every candidate needs an exact outcome and a distinct validation clock")
    tape = attach(offered, STUDY.ROTATION.ARCHIVE.ROOT / "history_binance")
    frozen_features = tape[[*REF.KEYS, *TAPE_FIELDS]].sort_values(REF.KEYS).to_json(orient="records", date_format="iso", double_precision=15)
    older = tape.loc[tape.signal_at.lt(REF.START)]
    later = tape.loc[tape.signal_at.ge(REF.START)]
    scores, walked, fit = confidence.walk_2025_fit(older, later, predict)
    reference = REPLAY.entries(later)
    # The failed cut used 52.5; give its exact nominees their original clocks, not a new 55-point screen.
    failed = later.loc[pd.MultiIndex.from_frame(later[REF.KEYS]).isin(pd.MultiIndex.from_frame(checks[REF.KEYS]))]
    screens = {mode: {f"{keep:.2f}": float(REPLAY.entries(walked[mode].loc[walked[mode].signal_at.lt(REF.START)]).adverse_risk.quantile(keep))
                     for keep in RETENTION} for mode in MODES}
    cohorts = {"all": reference, **dict(tuple(reference.groupby("cohort"))),
               **{f"regime/{state}": reference.loc[reference.market_regime.eq(state)] for state in confidence.REGIMES}}
    outputs = {scope: {mode: {level: evaluate(scores[mode].loc[group.index], scores[MODES[0]].loc[group.index], cap)
                              for level, cap in screens[mode].items()} for mode in MODES} for scope, group in cohorts.items()}
    failed_outputs = {mode: {level: evaluate(scores[mode].loc[failed.index], scores[MODES[0]].loc[failed.index], cap)
                             for level, cap in screens[mode].items()} for mode in MODES}
    independent_jumps = REF.TOP.balanced.without_overlap(reference, failed[REF.WINDOW].drop_duplicates())
    jump_study = {"calibration_2025": jump_limits(REPLAY.entries(older)),
                  "independent_excluding_trigger_cases": {scope: jump_limits(rows) for scope, rows in {
                      "all": independent_jumps, **dict(tuple(independent_jumps.groupby("cohort"))),
                      **{f"regime/{state}": independent_jumps.loc[independent_jumps.market_regime.eq(state)]
                         for state in confidence.REGIMES}}.items()},
                  "trigger_case_diagnostic": jump_limits(failed)}
    risk_columns = ["signal_at", "contract", "probability", "net_pct", "adverse_risk"]
    evidence = {"coverage": {"earlier_candidates": len(older), "independent_candidates": len(later),
                             "earlier_history": int(older.history_count.ge(MIN_HISTORY).sum()),
                             "independent_history": int(later.history_count.ge(MIN_HISTORY).sum())},
                "fit_timing": fit, "prefill_features_sha256": sha256(frozen_features.encode()).hexdigest(),
                "thresholds_frozen_on_2025_walk": screens, "independent": outputs, "absolute_adverse_move": jump_study,
                "failed_cut_readback": {"positions": len(failed), "relative_gates": failed_outputs,
                    "positions_and_risk": {mode: ARCHIVE.cross.RECORD(scores[mode].loc[failed.index], risk_columns) for mode in MODES}}}
    paths = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, reviews.OUT.name: review_hash, fresh.OUT.name: fresh_hash,
                    **{path.name: sha256(path.read_bytes()).hexdigest() for path in paths}},
        "history_days": HISTORY_DAYS, "minimum_history_windows": MIN_HISTORY, "gross_adverse_pct": PRICE_JUMP,
        "funded_loss_pct": FUNDED_LOSS,
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Use prior disjoint eight-hour input/outcome pairs ending before the signal. Learn the four-hour adverse tail frequency "
            "from the same contract under similar closed relative direction and quote-volume conditions. The historical price proxy "
            "does not estimate funding. Evaluate the next exact funded loss with the original four-hour exit and score, leaving both "
            "the selected side and original score unchanged. Freeze risk cutoffs on out-of-time 2025 results and check 2026 separately, "
            "including the settled fresh holds and the exact failed 52.5-point threshold interval. Compare with the same number of "
                  "raw-ranked positions and positions ranked by the volatility-based risk control within each month, regime and side. "
                  "For the separate absolute adverse move comparison, exclude every hold that overlaps the 12 cases motivating that comparison. "
                  "Check the same absolute thresholds on earlier 2025 receipts before judging the other independent clocks.")})
    for mode, caps in outputs["all"].items():
        for level, r in caps.items():
            same = r["same_count_raw"]
            print(mode, level, r["funded"]["n"], same["large_losses_avoided"], round(same["net_delta_pct_points"], 3), r["passes"])


if __name__ == "__main__":
    main()
