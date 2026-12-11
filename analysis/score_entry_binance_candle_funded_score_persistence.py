"""Replay a frozen score on three closed hourly snapshots of the same contract."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_market_pressure_phases as pressure
import score_entry_binance_candle_funded_top_sides_breakeven as breakeven
import score_entry_binance_candle_funded_top_sides_exits as positions
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


TOP, STUDY = positions.top, positions.STUDY
OUT = TOP.OUT.with_stem("score_entry_binance_candle_funded_score_persistence")
HOUR = pd.Timedelta(hours=1)
GROUP = ["market_regime", "verdict"]
LAGS = (0, 1, 2)
SCORES = ["current_score", "previous_score", "two_hours_prior_score"]


def comparable_book(selected, base, prior, old_exit):
    archive, costs, sources = TOP.PRIOR.model.JOINT.read_tapes()
    original, _, _ = positions.holdings(selected, prior, old_exit, settlements=(archive, costs, sources))
    chosen = original.loc[original.source.eq("top_sides")].reset_index(drop=True)
    reserve = STUDY.CALIBRATION.history.intervals(pd.DataFrame(selected["reserved_clocks"]))[["timestamp", "complete_at"]]
    otherwise = archive.loc[archive.signal_at.ge(TOP.PRIOR.CUTOFF) & archive.origin.eq(TOP.PRIOR.model.ORIGIN.LIQUID)]
    otherwise = TOP.balanced.without_overlap(otherwise, reserve)
    mapping = json.loads((STUDY.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    ticker = {symbol: metadata["coin"] for symbol, metadata in mapping.items()}
    raw = otherwise.p_calibrated_long.where(otherwise.verdict.eq("LONG"), otherwise.p_calibrated_short)
    otherwise = otherwise.assign(source="disjoint_archive", ticker=otherwise.contract.map(ticker), probability=raw)
    tape = pd.concat([chosen, otherwise], ignore_index=True)
    if (not tape.complete_at.sub(tape.timestamp).eq(pd.Timedelta(minutes=costs["hold_minutes"])).all()
            or tape.net_pct.isna().any() or any(base["metadata"][key] != costs[key] for key in TOP.pairs.TIMINGS)):
        raise ValueError("All score snapshots must refer to the same registered, exactly funded four-hour outcome")
    return tape, costs, sources


def snapshots(tape, base, state):
    original = tape[["signal_at", "contract", "ticker", "cohort", "verdict", "market_regime", "source"]].reset_index(names="position")
    rows = []
    for lag in LAGS:
        clock = original.signal_at - lag * HOUR
        regime = clock.map(state)
        if lag == 0:
            regime = original.market_regime.where(original.source.eq("top_sides"), regime)
        rows.append(original.assign(signal_at=clock, market_regime=regime, lag=lag))
    all_snapshots = pd.concat(rows, ignore_index=True)
    valid = all_snapshots.loc[all_snapshots.ticker.notna() & all_snapshots.market_regime.isin(STUDY.CALIBRATION.STATES)]
    clean = STUDY.FRESH.score_features(valid, valid.iloc[:0], include_turnover=True)
    clean = clean.assign(origin=STUDY.ORIGIN.LIQUID, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=1):
        forecast = STUDY.fixed_calibration(STUDY.PAYOFF.predict_bands(base["payoff"], clean), base["calibration"])
    own = forecast.p_calibrated_long.where(clean.verdict.eq("LONG"), forecast.p_calibrated_short)
    scores = clean.assign(score=own).pivot(index="position", columns="lag", values="score").reindex(columns=LAGS)
    scores.columns = SCORES
    rated = tape.join(scores, validate="one_to_one")
    known = rated.loc[rated.source.eq("top_sides") & rated.current_score.notna()]
    if not np.allclose(known.probability, known.current_score, rtol=0., atol=1e-10):
        raise ValueError("The current scores must reproduce the sealed top-side candidates before using the earlier snapshots")
    regime = rated.signal_at.map(state).where(rated.source.eq("disjoint_archive"), rated.market_regime)
    return rated.assign(recorded_probability=rated.probability, market_regime=regime)


def guards(rows):
    lower = rows[["previous_score", "two_hours_prior_score"]].min(axis=1, skipna=False)
    return {"both_prior_at_least_45": lower.ge(.45), "both_prior_at_least_50": lower.ge(.50),
            "both_prior_at_least_55": lower.ge(TARGET), "no_jump_over_5_points": (rows.current_score - lower).le(.05 + 1e-12)}


def choose(earlier):
    choices = []
    for name, kept in guards(earlier).items():
        selected = earlier.loc[kept]
        if STUDY.frontier.robust_at_cost(selected) and STUDY.concordance(selected)["ordering_supported"]:
            proof = pressure.measure(earlier, selected)
            omitted = [test["net_delta_pct"] for test in proof["omit_each_month"].values()]
            if proof["delta_net_pct"] > 0. and min(omitted) >= 0.:
                choices.append((min(omitted), len(selected), name))
    return max(choices)[-1] if choices else None


def summary(rows):
    out = {}
    for (market, side), book in rows.groupby(GROUP):
        known = book.dropna(subset=SCORES)
        out[f"{market}/{side}"] = {"qualified_at_55": STUDY.AUDIT.quality(book),
                                  "three_score_coverage": STUDY.AUDIT.quality(known),
                                  "guards": {name: pressure.measure(known, known.loc[eligible])
                                             for name, eligible in guards(known).items()}}
    return out


def prior_only(archive, offered):
    received, choices = [], []
    for (month, market, side), group in offered.groupby(["block_start", *GROUP]):
        history = STUDY.AUDIT.recent(archive.loc[archive.market_regime.eq(market) & archive.verdict.eq(side)], month)
        rule = choose(history)
        if rule is not None:
            received.append(group.loc[guards(group)[rule]])
        choices.append({"month_kst": month.isoformat(), "market_regime": market, "side": side, "rule": rule, "prior_funded": len(history)})
    kept = pd.concat(received) if received else offered.iloc[:0]
    return {"prior_decisions": choices, "by_regime_side": {"/".join(key): STUDY.AUDIT.quality(rows)
                                                          for key, rows in kept.groupby(GROUP)}}


def run():
    raw, prior, exits = (path.read_bytes() for path in (TOP.OUT, positions.earlier.prefill.OUT, positions.earlier.OUT))
    source = json.loads(raw)
    _, base, costs_path = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    if source["revision"] != base["metadata"]["revision"] or source["baseline_sha256"] != costs_path["baseline_sha256"]:
        raise ValueError("The registered score and closed-hour quote calendar must be the published ones")
    tape, costs, refs = comparable_book(source, base, prior, json.loads(exits))
    now = kst_now()
    market = pressure.phases.market_history(now).market_state
    observations = snapshots(tape, base, market)
    top_book = observations.loc[observations.source.eq("top_sides")]
    archive = observations.loc[observations.source.eq("disjoint_archive") & observations.current_score.ge(TARGET)]
    archive = archive.assign(probability=archive.current_score)
    held = top_book.loc[top_book.cohort.eq("outside_recorded_windows")]
    scopes = {"all_top_clocks": top_book, "outside_recorded_windows": held, "disjoint_same_model_archive": archive}
    coverage = {name: {"positions": len(rows), "three_score_snapshots": len(rows.dropna(subset=SCORES)),
                       "published_55": int(rows.recorded_probability.ge(TARGET).sum()),
                       "replayed_55": int(rows.current_score.ge(TARGET).sum())}
                for name, rows in observations.groupby("source")}
    fields = ["signal_at", "contract", "verdict", "source", "cohort", "market_regime", "net_pct", "recorded_probability", *SCORES]
    write_json(OUT, {**costs, "observed_at_kst": now.isoformat(), "revision": source["revision"],
                     "top_sides_sha256": sha256(raw).hexdigest(), "funded_archive_sources": refs,
                     "coverage": coverage, "results": {name: summary(book) for name, book in scopes.items()},
                     "rules_selected_from_earlier_2026_archive": prior_only(archive.dropna(subset=SCORES), held.dropna(subset=SCORES)),
                     "score_receipts": STUDY.settlement.records(pd.concat([top_book, archive]), fields),
                     "protocol": ("Keep contract, side and paid four-hour outcome. Replay the frozen current-score model at the "
                                  "signal and two preceding fully closed hours using each hour's market classification. Compare "
                                  "fixed persistence and jump guards with the same counts by original score. Recompute the older "
                                  "disjoint archive's 55 floor with the identical model. A regime guard may learn only from earlier "
                                  "settled clocks in that archive and cannot fit on the offered top-side calendar.")})
    print("Closed three-score coverage", observations[SCORES].notna().all(axis=1).sum(), "of", len(observations), flush=True)


if __name__ == "__main__":
    run()
