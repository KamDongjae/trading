"""Separate cost-sized market movement from direction for 4h entry validation."""
import argparse
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from score_entry_context import entry_returns, five_regimes, snapshot_regimes
from score_entry_net_policy_audit import (BLOCK, EXCHANGES, HORIZON, MIN_CALIBRATION, QUOTE_TOLERANCE,
                                         ROOT, STATES, TARGET, criterion_table, kst_now,
                                         performance, score_bands)
from score_entry_signals import read_market, replay_entries
from score_entry_signal_model_audit import FIELD_NAMES, feature_rows, fit as fit_expected_return
from simulation_review import write_json
from upbit_entry_exit_quotes import recover_cached_exits

MAGNITUDES = ("chg_abs", "market_abs", "relative_abs", "rsi_abs", "bb_abs", "ema_abs",
              "atr_pct", "vol_z", "market_atr") + tuple(
    name for name in FIELD_NAMES if name.startswith(("regime_", "venue_"))
)
ABSOLUTE = {
    "chg_abs": "signed_change", "market_abs": "signed_market_change", "relative_abs": "momentum_excess",
    "rsi_abs": "rsi_directional", "bb_abs": "bb_directional", "ema_abs": "ema_gap_directional",
}
STRATEGIES = (
    ("incumbent", "logged_net"),
    ("fixed_logged_side", "logged_net"),
    ("adaptive_logged_side", "logged_net"),
    ("fixed_model_side", "model_net"),
    ("adaptive_model_side", "model_net"),
)
BITHUMB_BUNDLE = ROOT / "results/.cache/score_entry_opportunity_bithumb.joblib"


def prepare(venue, now, *, use_official_upbit_exits=False, market=None):
    if market is None:
        market = read_market(venue, now)
    official = five_regimes(market)
    inferred = snapshot_regimes(market)
    comparisons = pd.DataFrame({"timestamp": market.timestamp, "official": official, "inferred": inferred}).drop_duplicates("timestamp")
    matched = comparisons.loc[comparisons.official.ne("unknown") & comparisons.inferred.ne("unknown")]
    audit = {
        "observed_snapshots": len(comparisons), "comparable_snapshots": len(matched),
        "same_as_confirmed_pct": float(100 * matched.official.eq(matched.inferred).mean()) if len(matched) else None,
        "restorable_unknown_snapshots": int((comparisons.official.eq("unknown") & comparisons.inferred.ne("unknown")).sum()),
    }
    _, matched_quotes = replay_entries(market, now)
    mature_by = now - HORIZON - QUOTE_TOLERANCE - pd.Timedelta(minutes=15)
    mature = matched_quotes.loc[matched_quotes.timestamp.le(mature_by)]
    if venue == "upbit" and use_official_upbit_exits:
        mature, recovery = recover_cached_exits(mature, now, ROOT / "results")
        audit["official_upbit_exit_recovery"] = recovery
    raw = mature.dropna(subset=["net_pct"]).copy()
    states = pd.DataFrame({"official": official, "inferred": inferred}, index=market.index)
    states["timestamp"] = market.timestamp
    states = states.drop_duplicates("timestamp").set_index("timestamp")
    raw = raw.join(states, on="timestamp")
    logged_state = raw.market_regime
    raw["market_regime"] = logged_state.where(logged_state.ne("unknown"), raw.inferred.fillna("unknown"))
    audit["reconstructed_signal_states"] = raw.loc[logged_state.ne(raw.market_regime), "market_regime"].value_counts().to_dict()
    audit["reconstructed_signals"] = [
        {"signal_at": row.timestamp.isoformat(), "ticker": row.ticker, "state": row.market_regime}
        for row in raw.loc[logged_state.ne(raw.market_regime)].itertuples()
    ]
    return feature_outcomes(venue, market, raw), audit


def feature_outcomes(venue, market, raw):
    raw = raw.assign(complete_at=raw.target + QUOTE_TOLERANCE, logged_net=raw.net_pct)
    opposite = raw.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    _, alternate = entry_returns(opposite, raw.fill_price, raw.exit_price)
    opportunities = feature_rows(venue, market, raw)
    opportunities["opposite_net"] = alternate
    assert not (opportunities.logged_net.gt(0) & opportunities.opposite_net.gt(0)).any()
    opportunities["cost_sized_move"] = opportunities[["logged_net", "opposite_net"]].max(axis=1).gt(0)
    opportunities["logged_winner"] = opportunities.logged_net.gt(0)
    return magnitude_features(opportunities)


def magnitude_features(rows):
    return rows.assign(**{name: rows[original].abs() for name, original in ABSOLUTE.items()})


def fit_classifier(data, columns, outcome):
    label = data[outcome]
    if len(label) < MIN_CALIBRATION or label.nunique() < 2:
        return None
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=.12, max_iter=300))
    return model.fit(data[list(columns)], label)


def fit(data):
    magnitude = fit_classifier(data, MAGNITUDES, "cost_sized_move")
    direction = fit_classifier(data.loc[data.cost_sized_move], FIELD_NAMES, "logged_winner")
    return (magnitude, direction) if magnitude is not None and direction is not None else None


def apply(models, block):
    magnitude, direction = models
    move = magnitude.predict_proba(block[list(MAGNITUDES)])[:, 1]
    side = direction.predict_proba(block[list(FIELD_NAMES)])[:, 1]
    return np.column_stack((move, side))


def blend_movement(common, local, local_count, group):
    score = apply(common, group)
    if local is not None:
        weight = local_count / (local_count + 48)
        score = (1 - weight) * score + weight * apply(local, group)
    return score


def precomputed_cuts(history, column, outcome):
    source = history[["market_regime", column, outcome]].rename(columns={column: "probability", outcome: "logged_net"})
    return criterion_table(source, require_expected_profit=False)


def policy_stats(rows, actual, pnl):
    total = performance(rows[pnl])
    same_count = []
    for block, sample in rows.groupby("block"):
        existing = actual.loc[actual.block.eq(block)]
        same_count.append(existing.sort_values(["incumbent_score", "timestamp", "ticker"], ascending=[False, True, True]).head(len(sample)))
    control = performance(pd.concat(same_count).logged_net if same_count else pd.Series(dtype=float))
    return {
        "total": total, "coverage_pct": 100 * len(rows) / len(actual),
        "direction_changes": int(rows.reversed_side.sum()) if pnl == "model_net" else 0,
        "by_regime": {state: performance(group[pnl]) for state, group in rows.groupby("market_regime")},
        "by_block": {key.isoformat(): performance(group[pnl]) for key, group in rows.groupby("block")},
        "equal_count_current_ranking_by_block": control,
    }


def evaluate(data, start, now):
    history, rules = [], []
    for boundary in pd.date_range(start, now, freq=BLOCK):
        samples = data.loc[data.timestamp.between(boundary, boundary + BLOCK, inclusive="left")]
        if samples.empty:
            continue
        training = data.loc[data.complete_at.lt(boundary)]
        common = fit(training)
        if common is None:
            continue
        previous = pd.concat(history) if history else pd.DataFrame(columns=(
            "market_regime", "venue", "complete_at", "p_logged", "p_model", "logged_net", "model_net",
        ))
        previous = previous.loc[previous.complete_at.lt(boundary)]
        for venue, small in samples.groupby("venue"):
            group = small.copy()
            own = training.loc[training.venue.eq(venue)]
            score = blend_movement(common, fit(own), len(own), group)
            group["p_logged"] = score[:, 0] * score[:, 1]
            other = score[:, 0] * (1 - score[:, 1])
            group["reversed_side"] = other > group.p_logged
            group["p_model"] = np.maximum(group.p_logged, other)
            group["model_net"] = group.logged_net.mask(group.reversed_side, group.opposite_net)
            local = previous.loc[previous.venue.eq(venue)]
            direct = precomputed_cuts(local, "p_logged", "logged_net")
            adjusted = precomputed_cuts(local, "p_model", "model_net")
            group["incumbent"] = True
            group["fixed_logged_side"] = group.p_logged.ge(TARGET)
            group["fixed_model_side"] = group.p_model.ge(TARGET)
            group["adaptive_logged_side"] = group.p_logged.ge(group.market_regime.map({k: v["cut"] for k, v in direct.items()}))
            group["adaptive_model_side"] = group.p_model.ge(group.market_regime.map({k: v["cut"] for k, v in adjusted.items()}))
            group["block"] = boundary
            history.append(group)
            rules.append({"venue": venue, "start_kst": boundary.isoformat(), "logged_side": direct, "chosen_side": adjusted})
    if not history:
        return {}, rules, pd.DataFrame()
    pooled = pd.concat(history, ignore_index=True)
    return {
        venue: {
            "available": int((data.venue.eq(venue) & data.timestamp.ge(start)).sum()),
            "evaluated": len(rows),
            "movement_diagnostics": {
                "cost_sized_move_count": int(rows.cost_sized_move.sum()),
                "neither_side_net_profitable": int((~rows.cost_sized_move).sum()),
                "profitable_only_after_switch": int(rows.opposite_net.gt(0).sum()),
            },
            "same_direction_score_bands": score_bands(rows.assign(probability=rows.p_logged)),
            "policies": {name: policy_stats(rows.loc[rows[name]], rows, outcome) for name, outcome in STRATEGIES},
        }
        for venue, rows in pooled.groupby("venue")
    }, rules, pooled


def freeze_bithumb(data, scored, start, now):
    boundary = start + ((now - start) // BLOCK) * BLOCK
    training = data.loc[data.complete_at.lt(boundary)]
    own = training.loc[training.venue.eq("bithumb")]
    pooled = fit(training)
    mean = fit_expected_return(training)
    if pooled is None or mean is None:
        raise ValueError("No usable movement and logged-direction models")
    evidence = scored.loc[scored.venue.eq("bithumb") & scored.complete_at.lt(boundary)]
    criteria = precomputed_cuts(evidence, "p_logged", "logged_net")
    provenance = pd.util.hash_pandas_object(
        training[["timestamp", "venue", "complete_at", "logged_net", "opposite_net", *FIELD_NAMES]], index=False
    ).to_numpy().tobytes()
    revision = hashlib.sha256(
        Path(__file__).read_bytes() + provenance + repr((boundary, criteria)).encode("utf-8")
    ).hexdigest()
    bundle = {
        "venue": "bithumb", "kind": "movement_then_logged_side", "revision": revision,
        "block_start": boundary, "expires_at": boundary + BLOCK, "frozen_at": kst_now(),
        "last_known_outcome": training.complete_at.max(), "features": FIELD_NAMES,
        "pooled": pooled, "own": fit(own), "own_count": len(own), "mean": mean[1], "criteria": criteria,
    }
    BITHUMB_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    temporary = BITHUMB_BUNDLE.with_name(f"{BITHUMB_BUNDLE.name}.{os.getpid()}.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(BITHUMB_BUNDLE)
    return {"revision": revision, "frozen_at_kst": bundle["frozen_at"].isoformat(),
            "expires_at_kst": bundle["expires_at"].isoformat(), "criteria": criteria}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-10-23"))
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--output", type=lambda p: ROOT / p, default=ROOT / "results/score_entry_opportunity_audit.json")
    parser.add_argument("--freeze-bithumb", action="store_true")
    parser.add_argument("--upbit-official-recovery", action="store_true")
    args = parser.parse_args()
    if args.freeze_bithumb and args.as_of is not None:
        parser.error("--freeze-bithumb needs the current KST clock; omit --as-of")
    if args.freeze_bithumb and args.upbit_official_recovery:
        parser.error("Keep Upbit official-quote recovery separate from the frozen Bithumb candidate")
    now = args.as_of if args.as_of is not None else kst_now()
    venues, regimes = [], {}
    with threadpool_limits(limits=4):
        for venue in EXCHANGES:
            tape, audit = prepare(venue, now, use_official_upbit_exits=args.upbit_official_recovery)
            venues.append(tape)
            regimes[venue] = audit
            print("Observed", venue, len(tape), audit, flush=True)
        data = pd.concat(venues, ignore_index=True)
        results, criteria, scored = evaluate(data, args.start, now)
        bundle = freeze_bithumb(data, scored, args.start, now) if args.freeze_bithumb else None
    report = {
        "start_kst": args.start.isoformat(), "observed_at_kst": now.isoformat(),
        "target_win_rate": TARGET,
        "method": "Chronological 3-day logged signals only. Predict cost-sized move, then direction conditional on movement. Compare observed same-time 4h net return in both directions. Alternative direction is research only.",
        "regime_snapshot_audit": regimes, "venues": results, "criteria": criteria,
        "bithumb_shadow_bundle": bundle, "upbit_official_exit_recovery": args.upbit_official_recovery,
    }
    write_json(args.output, report)
    for venue, item in results.items():
        print(venue, item["movement_diagnostics"], [(name, x["total"]["n"], x["total"]["win_pct"],
              x["total"]["mean_net_pct"]) for name, x in item["policies"].items()], flush=True)


if __name__ == "__main__":
    main()
