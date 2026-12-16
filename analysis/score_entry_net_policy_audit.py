"""Walk-forward research on 4h cost-aware entry scores and regime cuts."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from score_entry_context import FEE, SLIP, entry_returns, five_regimes, new_entry_signals
from score_entry_signals import BLOCK, EXCHANGES, HORIZON, QUOTE_TOLERANCE, ROOT, read_market
from score_entry_policy_shadow import save_and_settle, start_recording
from simulation_review import write_json

TARGET = .55
STATES = ("up", "down", "range", "surge", "crash", "unknown")
CUTS = (.15, .20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70)
MIN_CALIBRATION = 12
MIN_CONFIRMATION_MONTHS = 3
FEATURES = (
    "long_score", "short_score", "atr_pct", "rsi", "rsi_delta", "bb_percent",
    "vol_z", "oi_change_pct", "funding", "chg_30m_pct", "ls_ratio", "exp4",
    "ema_gap", "ema_trend", "market_change", "market_atr", "momentum_excess",
    "atr_rank", "momentum_rank", "market_breadth", "ema_rank",
) + tuple(f"state_{state}" for state in STATES)


def make_dataset(market, observed):
    market = market.reset_index(drop=True)
    signal = new_entry_signals(market)
    stamps = market.timestamp.drop_duplicates()
    anchors = stamps.loc[~stamps.dt.floor("h").duplicated()]
    hourly = market.timestamp.isin(anchors)
    panel = market.loc[market.timestamp.isin(market.loc[signal | hourly, "timestamp"])].copy()
    panel["market_regime"] = five_regimes(panel)
    panel["ema_gap"] = 100 * (panel.price / panel.ema20 - 1)
    panel["ema_trend"] = 100 * (panel.ema20 / panel.ema60 - 1)
    groups = panel.groupby("timestamp")
    panel["market_change"] = groups.chg_30m_pct.transform("median")
    panel["market_atr"] = groups.atr_pct.transform("median")
    panel["market_breadth"] = panel.chg_30m_pct.gt(0).where(panel.chg_30m_pct.notna()).groupby(panel.timestamp).transform("mean")
    panel["momentum_excess"] = panel.chg_30m_pct - panel.market_change
    panel["atr_rank"] = groups.atr_pct.rank(pct=True)
    panel["momentum_rank"] = groups.chg_30m_pct.rank(pct=True)
    panel["ema_rank"] = groups.ema_gap.rank(pct=True)
    panel["logged_signal"] = signal.reindex(panel.index)
    panel["hourly_sample"] = hourly.reindex(panel.index)
    for state in STATES:
        panel[f"state_{state}"] = panel.market_regime.eq(state).astype("int8")

    panel = panel.loc[panel.logged_signal | panel.hourly_sample]
    for column in FEATURES:
        if column not in panel:
            panel[column] = np.nan
    quotes = market[["timestamp", "ticker", "price"]].rename(columns={"timestamp": "fill_time", "price": "fill_price"})
    data = pd.merge_asof(panel, quotes, left_on="timestamp", right_on="fill_time",
                         by="ticker", direction="forward", allow_exact_matches=False,
                         tolerance=pd.Timedelta(minutes=15))
    data["target"] = data.fill_time + HORIZON
    data["complete_at"] = data.target + QUOTE_TOLERANCE
    fills = data.loc[data.complete_at.le(observed)].sort_values("target")
    exits = quotes.rename(columns={"fill_time": "exit_time", "fill_price": "exit_price"})
    settled = pd.merge_asof(fills, exits, left_on="target", right_on="exit_time",
                            by="ticker", direction="nearest", tolerance=QUOTE_TOLERANCE)
    settled = settled.dropna(subset=["exit_price"]).sort_values("timestamp").reset_index(drop=True)
    for name, direction in (("long", "LONG"), ("short", "SHORT")):
        encoded = pd.Series(direction, index=settled.index)
        _, settled[f"{name}_net"] = entry_returns(encoded, settled.fill_price, settled.exit_price)
    settled["gross_move"] = 100 * (settled.exit_price / settled.fill_price - 1)
    settled["win_class"] = np.select([settled.long_net.gt(0), settled.short_net.gt(0)], [2, 0], default=1)
    settled["incumbent_score"] = settled.long_score.where(settled.verdict.eq("LONG"), settled.short_score)
    settled["logged_net"] = settled.long_net.where(settled.verdict.eq("LONG"), settled.short_net)
    settled[list(FEATURES)] = settled[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    matured_signals = data.loc[data.logged_signal & data.timestamp.le(observed - HORIZON - QUOTE_TOLERANCE - pd.Timedelta(minutes=15))]
    observed_signals = data.loc[data.logged_signal].copy()
    observed_signals["incumbent_score"] = observed_signals.long_score.where(
        observed_signals.verdict.eq("LONG"), observed_signals.short_score,
    )
    observed_signals[list(FEATURES)] = observed_signals[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    return settled, matured_signals, observed_signals


def predict(train, test):
    features = list(FEATURES)
    args = {"max_iter": 70, "max_leaf_nodes": 15, "min_samples_leaf": 80,
            "l2_regularization": 1.0, "random_state": 27, "early_stopping": False}
    classifier = HistGradientBoostingClassifier(**args).fit(train[features], train.win_class)
    regressor = HistGradientBoostingRegressor(**args).fit(train[features], train.gross_move.clip(-15, 15))
    probabilities = pd.DataFrame(classifier.predict_proba(test[features]), columns=classifier.classes_, index=test.index)
    test = test.copy()
    test["p_long"] = probabilities[2]
    test["p_short"] = probabilities[0]
    predicted_ratio = pd.Series(1 + regressor.predict(test[features]) / 100, index=test.index)
    unit = pd.Series(1.0, index=test.index)
    for side in ("long", "short"):
        _, test[f"expected_{side}_net"] = entry_returns(pd.Series(side.upper(), index=test.index), unit, predicted_ratio)
    is_long = test.verdict.eq("LONG")
    best_long = test.p_long.ge(test.p_short)
    test["model_direction"] = np.where(best_long, "LONG", "SHORT")
    test["direction_agrees"] = test.model_direction.eq(test.verdict)
    test["probability"] = test.p_long.where(is_long, test.p_short)
    test["expected_net"] = test.expected_long_net.where(is_long, test.expected_short_net)
    test["model_probability"] = test.p_long.where(best_long, test.p_short)
    test["model_expected_net"] = test.expected_long_net.where(best_long, test.expected_short_net)
    test["model_net"] = test.long_net.where(best_long, test.short_net)
    return test


def learn_cut(calibration, *, require_expected_profit=True):
    admissible = []
    eligible = calibration.loc[calibration.expected_net.gt(0)] if require_expected_profit else calibration
    for cut in CUTS:
        picked = eligible.loc[eligible.probability.ge(cut)]
        if len(picked) >= MIN_CALIBRATION and picked.logged_net.gt(0).mean() >= TARGET and picked.logged_net.mean() > 0:
            admissible.append((len(picked), float(picked.logged_net.mean()), cut))
    return max(admissible)[2] if admissible else None


def performance(values):
    n = len(values)
    wins = int(values.gt(0).sum())
    if not n:
        return {"n": 0, "wins": 0, "win_pct": None, "mean_net_pct": None, "sum_net_pct": 0.0}
    return {"n": n, "wins": wins, "win_pct": 100 * wins / n, "mean_net_pct": float(values.mean()),
            "sum_net_pct": float(values.sum())}


def score_bands(rows):
    results = {}
    for measure, series in (("incumbent", rows.incumbent_score), ("cost_aware", 100 * rows.probability)):
        valid = series.dropna().clip(0, 99.999).floordiv(10).mul(10).astype(int)
        groups = {str(band): performance(group.logged_net) for band, group in rows.loc[valid.index].groupby(valid)}
        means = pd.Series({int(band): value["mean_net_pct"] for band, value in groups.items() if value["n"] >= 5}, dtype=float)
        rho = float(means.index.to_series().corr(means, method="spearman")) if len(means) >= 3 and means.nunique() > 1 else None
        results[measure] = {"bands": groups, "spearman_at_least_five_per_band": rho}
    return results


def policy_report(frame):
    policy = {"incumbent": ("logged_net", frame), "same_side_fixed": ("logged_net", frame.loc[frame.fixed]),
              "same_side_regime": ("logged_net", frame.loc[frame.dynamic]),
              "same_side_empirical_regime": ("logged_net", frame.loc[frame.empirical]),
              "model_direction_fixed": ("model_net", frame.loc[frame.switch])}
    return {name: {"all": performance(rows[column]),
                   "by_regime": {state: performance(group[column]) for state, group in rows.groupby("market_regime")},
                   "by_logged_side": {side: performance(group[column]) for side, group in rows.groupby("verdict")}}
            for name, (column, rows) in policy.items()}


def criterion_table(calibration, *, require_expected_profit):
    overall = learn_cut(calibration, require_expected_profit=require_expected_profit)
    result = {}
    for state in STATES:
        sample = calibration.loc[calibration.market_regime.eq(state)]
        local = learn_cut(sample, require_expected_profit=require_expected_profit) if state != "unknown" else None
        threshold = local if local is not None else overall
        result[state] = {"cut": float(threshold) if threshold is not None else TARGET,
                         "calibration": "regime" if local is not None else ("pooled" if overall is not None else "fixed_reference"),
                         "local_outcomes": len(sample)}
    return result


def walk(data, matured, start, as_of, pending=None):
    history, blocks, publications = [], [], []
    latest_criteria = None
    for boundary in pd.date_range(start, as_of, freq=BLOCK):
        train = data.loc[data.hourly_sample & data.complete_at.lt(boundary)]
        batch = data.loc[data.logged_signal & data.timestamp.between(boundary, boundary + BLOCK, inclusive="left")]
        open_batch = pending.loc[pending.timestamp.between(boundary, boundary + BLOCK, inclusive="left")] \
            if pending is not None else pd.DataFrame()
        if (batch.empty and open_batch.empty) or train.win_class.nunique() < 3 or len(train) < 500:
            continue
        available = batch.assign(settled_for_replay=True)
        if not open_batch.empty:
            unclosed = open_batch.assign(settled_for_replay=False, long_net=np.nan, short_net=np.nan)
            available = pd.concat([available, unclosed], ignore_index=True)
        test = predict(train, available)
        calibration = pd.concat(history) if history else pd.DataFrame(columns=test.columns)
        calibration = calibration.loc[calibration.complete_at.lt(boundary)]
        by_projection = criterion_table(calibration, require_expected_profit=True)
        by_outcome = criterion_table(calibration, require_expected_profit=False)
        latest_criteria = {"block_start_kst": boundary.isoformat(), "calibration_signals": len(calibration),
                           "projected_profit": by_projection, "empirical_profit": by_outcome}
        test["required_probability"] = test.market_regime.map({state: settings["cut"] for state, settings in by_projection.items()})
        test["empirical_required_probability"] = test.market_regime.map({state: settings["cut"] for state, settings in by_outcome.items()})
        test["fixed"] = test.probability.ge(TARGET) & test.expected_net.gt(0)
        test["dynamic"] = test.probability.ge(test.required_probability) & test.expected_net.gt(0)
        test["empirical"] = test.probability.ge(test.empirical_required_probability)
        test["switch"] = test.model_probability.ge(TARGET) & test.model_expected_net.gt(0)
        publications.append(test.loc[~test.settled_for_replay])
        test = test.loc[test.settled_for_replay]
        if test.empty:
            continue
        history.append(test)
        blocks.append({"start": boundary.isoformat(), "training_rows": len(train),
                       "calibration_signals": len(calibration),
                       "projected_profit_criteria": by_projection, "empirical_profit_criteria": by_outcome,
                       "complete_block": bool(boundary + BLOCK + HORIZON + QUOTE_TOLERANCE
                                              + pd.Timedelta(minutes=15) <= as_of),
                       "performance": policy_report(test)})
    if not history:
        return {"evaluated_signals": 0, "blocks": blocks, "latest_criteria": latest_criteria}, publications
    joined = pd.concat(history)
    competing = joined.loc[~joined.direction_agrees]
    performance_by_policy = policy_report(joined)
    return {
        "logged_signals_eligible_for_settlement": int(matured.timestamp.ge(start).sum()),
        "evaluated_signals": len(joined),
        "direction_disagreement": {"rows": len(competing), "current": performance(competing.logged_net),
                                   "proposed": performance(competing.model_net)},
        "score_bands_all": score_bands(joined),
        "score_bands_by_logged_side": {side: score_bands(group) for side, group in joined.groupby("verdict")},
        "performance": performance_by_policy, "blocks": blocks, "latest_criteria": latest_criteria,
    }, publications


def kst_now():
    return pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)


def observed_target(values):
    item = performance(values)
    n, wins = item["n"], item["wins"]
    # Wilson interval records sample precision. It is not a deployment rule.
    if n:
        probability = wins / n
        z = 1.96
        denominator = 1 + z * z / n
        center = (probability + z * z / (2 * n)) / denominator
        half = z * math.sqrt(probability * (1 - probability) / n + z * z / (4 * n * n)) / denominator
        bounds = [100 * max(0, center - half), 100 * min(1, center + half)]
    else:
        bounds = None
    return {
        **item,
        "wilson_95_pct_unadjusted_for_time_dependence": bounds,
        "meets_55_and_positive_net_in_this_sample": (
            bool(wins / n >= TARGET and item["mean_net_pct"] > 0) if n else None
        ),
    }


def score_win_order(rows, score, context=()):
    """Measure how often a winning signal outranks a losing signal in the same context."""
    known = rows.dropna(subset=[score, "net_pct"])
    groups = (known.groupby(list(context), sort=False, dropna=False, observed=True)
              if context else [(None, known)])
    comparable = signals = pairs = 0
    correct = 0.0
    for _, group in groups:
        wins = group.net_pct.gt(0)
        nwin, nloss = int(wins.sum()), int((~wins).sum())
        if not nwin or not nloss:
            continue
        ranks = group[score].rank(method="average")
        correct += float(ranks[wins].sum()) - nwin * (nwin + 1) / 2
        pairs += nwin * nloss
        signals += len(group)
        comparable += 1
    return {"comparable_contexts": comparable, "comparable_signals": signals,
            "win_loss_pairs": pairs, "winning_score_higher_pct": 100 * correct / pairs if pairs else None}


def prospective_score_readback(rows):
    report = {}
    context = tuple(key for key in ("decision_period", "model_revision", "regime", "verdict") if key in rows)
    for name, key, scale in (("incumbent", "incumbent_score", 1), ("candidate", "cost_win_probability", 100)):
        values = rows[[key, "net_pct"]].dropna().copy()
        values[key] = values[key].astype(float) * scale
        rank = None
        if len(values) >= 3 and values[key].nunique() > 1 and values.net_pct.nunique() > 1:
            rank = float(values[key].corr(values.net_pct, method="spearman"))
        buckets = values[key].clip(0, 99.999).floordiv(10).mul(10).astype(int)
        report[name] = {"matched_score_outcomes": len(values), "spearman_score_to_net": rank,
                        "winning_score_order_within_context": score_win_order(rows, key, context),
                        "bands": {str(band): observed_target(group.net_pct)
                                  for band, group in values.groupby(buckets)}}
    return report


def pre_entry_mask(records):
    published = pd.to_datetime(records.published_at, format="ISO8601")
    fill = pd.to_datetime(records.fill_at, format="ISO8601")
    return records.net_pct.notna() & published.lt(fill)


def shadow_performance(records):
    published = pd.to_datetime(records.published_at, format="ISO8601")
    fill = pd.to_datetime(records.fill_at, format="ISO8601")
    settled = records.net_pct.notna()
    signal = pd.to_datetime(records.signal_at, format="ISO8601")
    pre_entry = records.assign(decision_period=signal.dt.floor("3D")).loc[pre_entry_mask(records)]
    result = {
        "published": len(records), "settled": int(settled.sum()), "pre_entry_settled": len(pre_entry),
        "after_entry_settled": int((settled & published.ge(fill)).sum()),
        "unverified_fill_timing_settled": int((settled & fill.isna()).sum()),
        "primary_sample": "Publication strictly precedes the first assumed fill quote.",
        "score_to_outcome": prospective_score_readback(pre_entry),
        "score_to_outcome_by_side": {
            side: prospective_score_readback(pre_entry.loc[pre_entry.verdict.eq(side)])
            for side in ("LONG", "SHORT")
        },
    }
    for name, sample in (("logged", pre_entry),
                         ("empirical_regime", pre_entry.loc[pre_entry.empirical_accepted.eq(1)]),
                         ("projected_regime", pre_entry.loc[pre_entry.projected_accepted.eq(1)])):
        result[name] = {
            "all": observed_target(sample.net_pct),
            "by_regime": {state: observed_target(sample.loc[sample.regime.eq(state), "net_pct"]) for state in STATES},
        }
    return result


def shadow_revision_history(records, revision):
    current = records.loc[records.model_revision.eq(revision)]
    cumulative = shadow_performance(records)
    pre_entry = records.loc[pre_entry_mask(records)]
    by_revision = {}
    for model, rows in records.groupby("model_revision", sort=False):
        sample = pre_entry.loc[pre_entry.model_revision.eq(model)]
        by_revision[model] = {
            "published": len(rows), "settled": int(rows.net_pct.notna().sum()),
            "logged_4h": performance(sample.net_pct),
            "empirical_4h": performance(sample.loc[sample.empirical_accepted.eq(1), "net_pct"]),
            "projected_4h": performance(sample.loc[sample.projected_accepted.eq(1), "net_pct"]),
        }
    cumulative["by_model_revision"] = by_revision
    return shadow_performance(current), cumulative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--exchange", choices=EXCHANGES, nargs="+", default=EXCHANGES)
    parser.add_argument("--output", type=lambda s: ROOT / s, default=ROOT / "results/score_entry_net_policy_audit.json")
    parser.add_argument("--shadow", action="store_true", help="Record new, unresolved scores with the actual publication timestamp.")
    args = parser.parse_args()
    if args.shadow and args.as_of is not None:
        parser.error("--shadow needs the current KST clock; omit --as-of")
    observed = args.as_of if args.as_of is not None else kst_now()
    path = args.output.with_suffix(".sqlite")
    started_at = start_recording(path, observed) if args.shadow else None
    source = Path(__file__).parent
    revision = hashlib.sha256(b"".join((source / name).read_bytes() for name in (
        Path(__file__).name, "score_entry_policy_shadow.py", "score_entry_context.py",
    ))).hexdigest()
    report = {"start_kst": args.start.isoformat(), "as_of_kst": observed.isoformat(),
              "win_rate_target": TARGET, "fee_per_side": FEE, "slippage_per_side": SLIP,
              "terms": "4h close after first later quote, exchange tape, net after slippage and fees. 3-day walk-forward, only fully matured training and calibration outcomes.",
              "stage": "research_only", "model_revision": revision,
              "shadow_started_at_kst": started_at.isoformat() if started_at is not None else None,
              "exchanges": {}}
    with threadpool_limits(limits=4):
        for venue in args.exchange:
            print("Loading", venue, flush=True)
            market = read_market(venue, observed)
            dataset, matured_signals, all_signals = make_dataset(market, observed)
            pending = all_signals.loc[all_signals.timestamp.ge(started_at) & all_signals.timestamp.gt(observed - HORIZON)] \
                if started_at is not None else None
            result, publications = walk(dataset, matured_signals, args.start, observed, pending)
            if args.shadow:
                rows = save_and_settle(path, venue, publications, dataset, kst_now(), revision, HORIZON)
                result["prospective"], result["prospective_history"] = shadow_revision_history(rows, revision)
            report["exchanges"][venue] = result
            write_json(args.output, report)
            print(venue, result["evaluated_signals"],
                  {name: item["all"] for name, item in result.get("performance", {}).items()}, flush=True)


if __name__ == "__main__":
    main()
