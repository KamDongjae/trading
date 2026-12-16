"""Train an independent four-hour directional model and verify it on funded Binance clocks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_regime_transition_direction as funded
import score_entry_binance_candle_funded_vwap_direction as direction
import score_entry_binance_candle_rotation_frozen_clock_audit as windows
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = direction.AUDIT
OUT = direction.OUT.with_stem("score_entry_binance_candle_funded_dense_direction")
HOUR = pd.Timedelta(hours=1)
HOLD = 4 * HOUR
FIRST = pd.Timestamp("2024-01-01")
FOLDS = tuple(pd.Timestamp(date) for date in ("2025-01-01", "2025-07-01", "2026-01-01"))
CLASS_NAMES = ("neither", "LONG", "SHORT")
SOURCE_COLUMNS = ("r1", "r4", "r12", "r24", "range24", "location24", "sd24", "log_turnover", "flow4")
BTC_COLUMNS = ("btc_r4", "btc_r24")
FEATURES = (*SOURCE_COLUMNS, *BTC_COLUMNS, "relative4", "relative24")
LIMITS = (.0, .40, .50, TARGET)
REVERSAL_MARGINS = (0., .05, .10, .15)


def asset_features(bars, *, include_flow=True):
    log_close = np.log(bars.close)
    changes = {f"r{h}": 100. * log_close.diff(h).where(bars.close.rolling(h + 1).count().eq(h + 1))
               for h in (1, 4, 12, 24)}
    upper, lower = bars.high.rolling(24).max(), bars.low.rolling(24).min()
    volume = bars.value.where(bars.value.gt(0.))
    if include_flow:
        volume = volume.where(bars.taker_buy_value.between(0., bars.value))
    typical = volume.rolling(24).median().shift()
    result = pd.DataFrame({**changes, "range24": 100. * np.log(upper / lower),
                           "location24": (bars.close - lower) / (upper - lower).replace(0., np.nan),
                           "sd24": changes["r1"].rolling(24).std(),
                           "log_turnover": np.log(volume.rolling(4).mean() / typical)}, index=bars.index)
    if include_flow:
        result["flow4"] = 2. * bars.taker_buy_value.where(volume.notna()).rolling(4).sum() / volume.rolling(4).sum() - 1.
    return result.assign(typical=typical)


def market_inputs(rows, btc):
    joined = rows.join(btc, on="signal_at", validate="many_to_one")
    return joined.assign(relative4=joined.r4 - joined.btc_r4, relative24=joined.r24 - joined.btc_r24)


def closed_features(book, *, label_from=FIRST, label_before=FOLDS[-1], history=None, supplemental=None, include_price_ratio=False,
                    intermediate_hours=()):
    if any(hour not in (1, 2, 3) for hour in intermediate_hours):
        raise ValueError("Intermediate price labels must end inside the same four-hour training window")
    source = history if history is not None else market.ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((source / "_symbols.json").read_text(encoding="utf-8-sig"))
    subtype_path = source / "_subtypes.json"
    subs = json.loads(subtype_path.read_text(encoding="utf-8-sig")) if subtype_path.is_file() else {}
    members = {name: info["coin"] for name, info in symbols.items() if name.endswith("USDT")
               and (subs.get(info["coin"]) or ["COIN"])[-1] == "COIN"}
    # Keep a warm-up period and match the prior hour's closed candle to each funded signal.
    past_from = label_from - pd.Timedelta(days=12)
    btc = asset_features(market.bars(source / "binance_BTC_1h.csv"))[["r4", "r24"]]
    btc = btc.rename(columns={"r4": "btc_r4", "r24": "btc_r24"}).shift(freq=HOUR)
    scopes = dict(tuple(book.groupby("contract")))

    # Candidate admission history cannot train the independent directional score on those same holding windows.
    blocked = book[["timestamp", "complete_at"]].sort_values("timestamp")

    def scan(item):
        contract, ticker = item
        path = source / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return None, None
        bars = market.bars(path).loc[past_from:]
        if bars.empty:
            return None, None
        measurements = asset_features(bars)
        if supplemental is not None:
            measurements = measurements.join(supplemental(bars), validate="one_to_one")
        measurements = measurements.shift(freq=HOUR)
        labels = []
        # This is a regular four-hour grid. No two training positions reuse their hour ranges.
        start = measurements.index
        sampled = (start >= label_from) & (start + HOLD < label_before) & (start.hour % 4 == 0)
        valid = bars.close.rolling(4).count().shift(-4).eq(4).set_axis(start)
        paid = measurements.loc[sampled & valid & measurements.typical.ge(market.MIN_QUOTE)].dropna(subset=SOURCE_COLUMNS)
        if not paid.empty:
            stamps = paid.index - HOUR
            entry = bars.open.shift(-1).reindex(stamps).to_numpy()
            exit_price = bars.close.shift(-4).reindex(stamps).to_numpy()
            side = pd.Series("LONG", index=paid.index)
            _, long = entry_returns(side, entry, exit_price)
            _, short = entry_returns(side.replace("LONG", "SHORT"), entry, exit_price)
            if (long.gt(0.) & short.gt(0.)).any():
                raise ValueError("Symmetric trading costs must allow at most one profitable direction")
            sealed = paid.assign(signal_at=paid.index, timestamp=paid.index, complete_at=paid.index + HOLD,
                                 contract=contract,
                                 label=np.select([long.gt(0.), short.gt(0.)], [1, 2], default=0),
                                 proxy_long_net=long, proxy_short_net=short)
            if include_price_ratio:
                sealed["proxy_price_ratio"] = exit_price / entry
            for hour in intermediate_hours:
                sealed[f"proxy_price_ratio_{hour}h"] = bars.close.shift(-hour).reindex(stamps).to_numpy() / entry
            labels = windows.separate_from(sealed, blocked)
        tests = None
        if contract in scopes:
            offers = scopes[contract]
            observed = measurements.reindex(offers.signal_at).set_axis(offers.index)
            tests = offers.assign(**observed.drop(columns="typical"))
        return labels, tests

    training, held = [], []
    print("Scanning", len(members), "USD-M histories for closed-hour four-hour training labels", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (past, test) in enumerate(pool.map(scan, sorted(members.items())), 1):
            if past is not None and len(past):
                training.append(past)
            if test is not None:
                held.append(test)
            if i % 100 == 0:
                print("Training histories checked", i, "of", len(members), flush=True)
    train = market_inputs(pd.concat(training, ignore_index=True), btc).dropna(subset=FEATURES)
    tests = market_inputs(pd.concat(held).sort_index(), btc).dropna(subset=FEATURES)
    return train, tests


def train_forecast(earlier, held):
    out, receipts = [], []
    edges = (*FOLDS[1:], pd.Timestamp("2027-01-01"))
    with threadpool_limits(limits=2):
        for boundary, end in zip(FOLDS, edges, strict=True):
            train = earlier.loc[earlier.signal_at.ge(boundary - pd.DateOffset(months=12)) & earlier.complete_at.lt(boundary)]
            test = held.loc[held.signal_at.ge(boundary) & held.signal_at.lt(end)]
            if train.label.nunique() != len(CLASS_NAMES) or train.empty or test.empty:
                raise ValueError("Every independent forecast fold requires three prior outcome classes and future positions")
            inputs = train[list(FEATURES)].astype(np.float32)
            regressor = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=15, min_samples_leaf=45,
                                                        l2_regularization=3., early_stopping=False, random_state=24)
            regressor.fit(inputs, train.label)
            probabilities = regressor.predict_proba(test[list(FEATURES)].astype(np.float32))
            scored = test.assign(p_neither=probabilities[:, 0], p_long=probabilities[:, 1], p_short=probabilities[:, 2])
            is_long = scored.verdict.eq("LONG")
            out.append(scored.assign(confirmation=scored.p_long.where(is_long, scored.p_short),
                                     opposite_confidence=scored.p_short.where(is_long, scored.p_long)))
            receipts.append({"before_kst": boundary.isoformat(), "through_kst_exclusive": end.isoformat(),
                             "training_rows": len(train), "independent_clock_count": train.signal_at.nunique(),
                             "latest_training_exit_kst": train.complete_at.max().isoformat(),
                             "training_classes": {CLASS_NAMES[int(key)]: int(n) for key, n in train.label.value_counts().items()},
                             "scored_funded_positions": len(scored)})
            print("Fitted through", boundary.date(), "on", len(train), "hourly outcomes, scored", len(scored), "funded trades", flush=True)
    return pd.concat(out).sort_index(), receipts


def confirm(rows, cutoff):
    return rows.loc[rows.confirmation.ge(cutoff) & rows.confirmation.gt(rows.opposite_confidence)]


def reverse_if_confident(rows, margin):
    reverse = (rows.opposite_confidence - rows.confirmation).gt(margin)
    side = rows.verdict.where(~reverse, rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"}))
    long = side.eq("LONG")
    return rows.assign(original_net=rows.net_pct, original_side=rows.verdict, verdict=side,
                       net_pct=rows.long_net.where(long, rows.short_net), confidence=rows.p_long.where(long, rows.p_short))


def qualified_reversal(earlier):
    if len(earlier) < MIN_CALIBRATION or earlier.block_start.nunique() < 3:
        return None
    candidates = []
    for margin in REVERSAL_MARGINS:
        trial = reverse_if_confident(earlier, margin)
        if (trial.verdict.ne(trial.original_side).sum() < 4 or trial.net_pct.gt(0.).mean() < TARGET
                or trial.net_pct.sum() <= max(0., trial.original_net.sum())):
            continue
        proof = direction.compare(trial)
        if proof["new_direction"]["passed_55_and_profit"] and all(x > 0. for x in proof["net_delta_omit_each_month_pct"].values()):
            candidates.append((min(proof["net_delta_omit_each_month_pct"].values()), proof["net_delta_pct"], margin))
    return max(candidates)[-1] if candidates else None


def walk_reversals(scored, test):
    earlier_raw = scored.loc[scored.cohort.isin((downside.NATIVE_TRAIN, downside.NATIVE_TEST)) & scored.probability.ge(TARGET)]
    parts, receipts = [], []
    for month, due in test.groupby("block_start"):
        history = AUDIT.recent(earlier_raw, month)
        for (state, side), group in due.groupby(["market_regime", "verdict"]):
            side_history = history.loc[history.verdict.eq(side)]
            local = side_history.loc[side_history.market_regime.eq(state)]
            exact_context = len(local) >= MIN_CALIBRATION and local.block_start.nunique() >= 3
            evidence = local if exact_context else side_history
            margin = qualified_reversal(evidence)
            parts.append(reverse_if_confident(group, margin if margin is not None else 1.))
            receipts.append({"month_kst": month.isoformat(), "regime": state, "original_side": side,
                             "scope": "regime_and_side" if exact_context else "side",
                             "prior_settled": len(evidence), "certified_probability_margin": margin,
                             "latest_prior_exit_kst": evidence.complete_at.max().isoformat() if len(evidence) else None})
    return pd.concat(parts).sort_index(), receipts


def reversal_report(all_scored, groups):
    older = all_scored.loc[all_scored.cohort.eq(downside.NATIVE_TRAIN)]
    native = {"earlier_out_of_time_high_scores": {str(m): direction.compare(reverse_if_confident(older, m))
                                                 for m in REVERSAL_MARGINS}}
    for name in (downside.NATIVE_TEST, "independent_scores_55_or_higher"):
        if name not in groups:
            continue
        test = groups[name]
        active, history = walk_reversals(all_scored, test)
        native[name] = {"fixed_probability_margins": {str(m): direction.compare(reverse_if_confident(test, m))
                                                      for m in REVERSAL_MARGINS},
                        "margins_certified_from_earlier_outcomes": direction.compare(active),
                        "prior_policy_choices": history}
    return native


def choose(previous):
    if len(previous) < MIN_CALIBRATION or previous.block_start.nunique() < 3:
        return None
    for cutoff in LIMITS:
        retained = confirm(previous, cutoff)
        if len(retained) < MIN_CALIBRATION or retained.net_pct.sum() <= 0. or retained.net_pct.gt(0.).mean() < TARGET:
            continue
        proof = downside.same_count_report(previous, retained)
        if (proof["filtered"]["passed_55_and_profit"] and proof["net_delta_pct"] > 0.
                and all(omission["net_delta_pct"] > 0. for omission in proof["omit_each_month"].values())):
            return cutoff
    return None


def walk(scored, test, cache):
    training = scored.loc[scored.cohort.isin(direction.TRAIN_COHORTS)]
    parts, notes = [], []
    for month, window in test.groupby("block_start"):
        prior = AUDIT.recent(training, month)
        for (state, side), orders in window.groupby(["market_regime", "verdict"]):
            key = (month, state, side)
            local = prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)]
            if key not in cache:
                cache[key] = choose(local)
            cutoff = cache[key]
            take = confirm(orders, cutoff) if cutoff is not None else orders.iloc[:0]
            parts.append(take)
            notes.append({"month": month.isoformat(), "market_regime": state, "side": side, "earlier_settled": len(local),
                          "latest_exit_kst": local.complete_at.max().isoformat() if len(local) else None,
                          "certified_min_probability": cutoff, "selected": len(take)})
    return pd.concat(parts), notes


def measure(scored, rows, cached):
    adaptive, decisions = walk(scored, rows, cached)
    long = rows.p_long.ge(rows.p_short)
    standalone = rows.assign(original_net=rows.net_pct, original_side=rows.verdict,
                             verdict=np.where(long, "LONG", "SHORT"), net_pct=rows.long_net.where(long, rows.short_net),
                             confidence=rows.p_long.where(long, rows.p_short))
    both = np.select([rows.long_net.gt(0.), rows.short_net.gt(0.)], [1, 2], default=0)
    pred = rows[["p_neither", "p_long", "p_short"]].to_numpy()
    tri_brier = float(np.square(pred - np.eye(len(CLASS_NAMES))[both]).sum(axis=1).mean())
    return {"settled": len(rows), "underlying_direction_model": direction.compare(standalone), "funded_three_way_brier": tri_brier,
            "original_score_order": score_win_order(rows, "probability", ("block_start", "market_regime", "verdict")),
            "confirmation_score_order": score_win_order(rows, "confirmation", ("block_start", "market_regime", "verdict")),
            "fixed_confirmation": {str(cut): downside.same_count_report(rows, confirm(rows, cut)) for cut in LIMITS},
            "prior_context_approved": downside.same_count_report(rows, adaptive), "prior_rule_history": decisions}


def run(args):
    book, refs, digest = direction.load_book(args)
    exact = funded.verify_book(book, refs, digest)
    train, held = closed_features(exact)
    all_scored, fits = train_forecast(train, held)
    scored = all_scored.loc[all_scored.signal_at.ge(direction.BOUNDARY)]
    groups = {name: rows for name, rows in scored.groupby("cohort")}
    strength = scored.loc[~scored.cohort.isin(direction.TRAIN_COHORTS) & scored.probability.ge(TARGET)]
    if not strength.empty:
        groups["independent_scores_55_or_higher"] = strength
    cache = {}
    results = {name: measure(all_scored, rows, cache) for name, rows in groups.items()}
    reversals = reversal_report(all_scored, groups)
    fields = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
              "long_net", "short_net", "p_long", "p_short", "p_neither"]
    details = all_scored[fields].assign(signal_at=all_scored.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
    write_json(OUT, {"observed_at_kst": kst_now().isoformat(), "references": refs, "admission_report_sha256": digest,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "score_hold_minutes": 240,
                     "actual_entry_delay_minutes": 5, "realized_win_floor": TARGET, "offered": book.cohort.value_counts().to_dict(),
                     "matched": all_scored.cohort.value_counts().to_dict(), "training_folds": fits, "results": results,
                     "high_score_reversal_validation": reversals,
                     "funded_predictions": details,
                     "protocol": ("Train on earlier non-overlapping USD-M hourly windows using absolute four-hour returns and "
                                  "the original fees and slippage. Exclude hours that overlap any verified funded decision. "
                                  "Hourly proxy training does not model funding or the five-minute delay; evaluation uses the "
                                  "original five-minute entries, exact four-hour prices and paid funding. Freeze the 2026 model "
                                  "before the year starts and learn confirmation cuts only from previous funded predictions. "
                                  "Check retaining the original side unless the independent model favors its opposite by a "
                                  "margin, with separate validation on other clocks with the same original score floor.")})
    print("Verified an independent four-hour classifier on", len(scored), "funded 2026 positions", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
