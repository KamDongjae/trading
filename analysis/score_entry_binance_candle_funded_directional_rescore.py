"""Learn new four-hour win scores from the exact directional-leader labels."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_directional_calibration as prior
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


SCORE, STUDY = prior.SCORE, prior.STUDY
OUT = prior.OUT.with_stem("score_entry_binance_candle_funded_directional_rescore")
METHODS = {"linear": ("linear", False), "tree": ("tree", False), "linear_and_payoff": ("linear", True), "tree_and_payoff": ("tree", True)}
CUTS = (TARGET, .575, .60, .625)
PAYOFF_CAP = 20.
LOOKBACK = pd.DateOffset(months=12)
FIELDS = [*SCORE.expansion.FEATURES, "trend_efficiency4", "trend_efficiency24", "atr_pct", *liquidity.ADD_FIELDS, *liquidity.SIDE_FIELDS,
          "log_quote_volume", "prior_log_odds", *(f"regime_{state}" for state in SCORE.STATES)]


def measurements(bars):
    close = np.log(bars.close)
    changes = close.diff().abs()
    true_range = pd.concat([bars.high - bars.low, (bars.high - bars.close.shift()).abs(),
                            (bars.low - bars.close.shift()).abs()], axis=1).max(axis=1)
    return liquidity.liquidity(bars).assign(
        trend_efficiency4=close.diff(4).abs() / changes.rolling(4).sum().replace(0., np.nan),
        trend_efficiency24=close.diff(24).abs() / changes.rolling(24).sum().replace(0., np.nan),
        atr_pct=true_range.rolling(24).mean() / bars.close * 100.)


def sealed_prices(source):
    plans, paid = source["sealed_choices"], source["settled_choices"]
    if (source["status"] != "settled" or STUDY.proof_hash(plans) != source["seal_sha256"]
            or source["score_floor"] != TARGET or set(plans) != set(paid)):
        raise ValueError("Reuse the dated and fully funded contracts at their original score floor")
    parts = []
    for key, records in paid.items():
        calendar, side = key.split("/")
        rows = prior.PARSE(pd.DataFrame(records))
        if ([{field: row[field] for field in prior.FIELDS} for row in records] != plans[key]
                or not np.isfinite(rows[[*prior.PAYMENTS, "net_pct"]]).all(axis=None) or not rows.verdict.eq(side).all()
                or not rows.probability.eq(rows[prior.paper.SIDE_HEADS[side]]).all()
                or not rows.net_pct.eq(rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct)).all()):
            raise ValueError("Closed feature replay must preserve the originally sealed candidates and exact settlements")
        parts.append(rows.assign(calendar=calendar))
    return pd.concat(parts, ignore_index=True)


def inputs(rows, *, extra_measurements=None, extra_fields=()):
    keys = ["signal_at", "contract"]
    features = rows[[*prior.TOP.CLOCK, "contract", "ticker"]].drop_duplicates(keys)

    def supplemental(bars):
        base = measurements(bars)
        return base if extra_measurements is None else base.join(extra_measurements(bars), validate="one_to_one")

    features = STUDY.FRESH.score_features(features, features.iloc[:0][prior.TOP.CLOCK], since=SCORE.REPLAY.BEFORE_2025,
                                        supplemental=supplemental, include_turnover=True)
    closed = rows.join(features.set_index(keys)[[*SCORE.expansion.FEATURES, "typical", "trend_efficiency4", "trend_efficiency24", "atr_pct",
                                                 *liquidity.ADD_FIELDS, *(f"{side.lower()}_{field}" for side in prior.SIDES for field in liquidity.SIDE_FIELDS),
                                                 *extra_fields]],
                       on=keys, validate="many_to_one")
    if closed[list(SCORE.expansion.FEATURES)].isna().any(axis=None) or features.duplicated(keys).any():
        raise ValueError("Every funded leader needs its own closed feature vector")
    long = closed.verdict.eq("LONG")
    return closed.assign(log_quote_volume=np.log(closed.typical), prior_log_odds=offsets(closed.probability),
                         **{field: closed[f"long_{field}"].where(long, closed[f"short_{field}"]) for field in liquidity.SIDE_FIELDS},
                         **{f"regime_{state}": closed.market_regime.eq(state).astype(float) for state in SCORE.STATES})


def train(past, offered):
    weight = weighted_windows(past)
    raw = past[FIELDS].replace([np.inf, -np.inf], np.nan)
    lower, upper = raw.quantile(.01), raw.quantile(.99)
    median = raw.median().fillna(0.)
    train_x, next_x = (frame[FIELDS].replace([np.inf, -np.inf], np.nan).clip(lower, upper, axis=1).fillna(median) for frame in (past, offered))
    y = past.net_pct.gt(0.)
    with threadpool_limits(limits=1):
        scale = StandardScaler().fit(train_x, sample_weight=weight)
        training, future = scale.transform(train_x), scale.transform(next_x)
        linear = LogisticRegression(C=.08, max_iter=400).fit(training, y, sample_weight=weight)
        tree = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=8, min_samples_leaf=36, l2_regularization=8.,
                                              early_stopping=False, random_state=24).fit(training, y, sample_weight=weight)
        payoff = Ridge(alpha=30.).fit(training, past.net_pct.clip(-PAYOFF_CAP, PAYOFF_CAP), sample_weight=weight)
        return offered.assign(linear=linear.predict_proba(future)[:, 1], tree=tree.predict_proba(future)[:, 1],
                              expected_capped_net_pct=payoff.predict(future))


def walk_training(past):
    forecasts = []
    for month, offered in past.groupby("block_start", sort=True):
        if month < pd.Timestamp("2025-05-01"):
            continue
        known = past.loc[(past.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        SCORE.fit_receipt(known, month)
        forecasts.append(train(known, offered))
    return pd.concat(forecasts).sort_values("signal_at")


def pick(rows, method, cut):
    score, check_payoff = METHODS[method]
    eligible = rows[score].ge(cut)
    if check_payoff:
        eligible &= rows.expected_capped_net_pct.gt(0.)
    return rows.loc[eligible].assign(entry_score=rows.loc[eligible, score])


def measured(rows, score, chosen):
    ordering = SCORE.REPLAY.concordance(rows.assign(probability=rows[score]), ("market_regime",))
    base = liquidity.original_at_selected_counts(rows, chosen)
    contrast = liquidity.contrast(chosen, base)
    robust = STUDY.frontier.robust_at_cost(chosen)
    improvement = contrast["passes_profit_win_floor_and_month_omissions"]
    return {"clocks": len(rows), "paid": contrast["selected"]["verified"], "same_count_original": contrast["same_count_original"]["verified"],
            "net_delta_at_same_count_pct": contrast["delta_net_pct"], "losses_avoided": contrast["losing_trades_avoided"],
            "net_delta_by_month_omission": {key: month["net_delta_pct"] for key, month in contrast["omit_each_month"].items()},
            "brier": float((rows[score] - rows.net_pct.gt(0.)).pow(2).mean()) if len(rows) else None,
            "score_order": ordering, "robust_win_and_net": bool(robust), "same_count_improvement": bool(improvement),
            "passed": bool(ordering["ordering_supported"] and robust and improvement)}


def select(prior_walk):
    rules, diagnostics = {}, {}
    for state in SCORE.STATES:
        local = prior_walk.loc[prior_walk.market_regime.eq(state)]
        ordered = {score: SCORE.REPLAY.concordance(local.assign(probability=local[score]), ("market_regime",))["ordering_supported"]
                   for score in {value[0] for value in METHODS.values()}}
        counts, robust_rules, improvement_rules, passing = [], 0, 0, []
        for method, (score, _) in METHODS.items():
            for cut in CUTS:
                chosen = pick(local, method, cut)
                counts.append(len(chosen))
                if not STUDY.frontier.robust_at_cost(chosen):
                    continue
                robust_rules += 1
                metrics = measured(local, score, chosen)
                improvement_rules += int(metrics["same_count_improvement"])
                if metrics["passed"]:
                    passing.append({"method": method, "cut": cut, "metrics": metrics})
        if passing:
            best = max(passing, key=lambda item: (min(item["metrics"]["net_delta_by_month_omission"].values()),
                                                  item["metrics"]["paid"]["n"], -item["cut"], item["method"]))
            rules[state] = {"method": best["method"], "cut": best["cut"], "earlier_evidence": best["metrics"]}
        diagnostics[state] = {"clocks": len(local), "months": int(local.block_start.nunique()),
                              "maximum_positions": max(counts), "tested_rules_with_minimum_positions": sum(count >= MIN_CALIBRATION for count in counts),
                              "methods_with_score_ordering": sorted(method for method, (score, _) in METHODS.items() if ordered[score]),
                              "rules_with_robust_win_and_net": robust_rules, "robust_rules_with_same_count_improvement": improvement_rules}
    return rules, diagnostics


def assess(rows, rules):
    result, selected = {}, []
    for state in SCORE.STATES:
        local = rows.loc[rows.market_regime.eq(state)]
        tested = {name: measured(local, score, pick(local, name, TARGET)) for name, (score, _) in METHODS.items()}
        if state in rules:
            rule = rules[state]
            chosen = pick(local, rule["method"], rule["cut"])
            tested["earlier_rule"] = measured(local, METHODS[rule["method"]][0], chosen)
            selected.append(chosen)
        result[state] = {"raw_55": measured(local, "probability", local.loc[local.probability.ge(TARGET)]), **tested}
    total = {"raw_55": measured(rows, "probability", rows.loc[rows.probability.ge(TARGET)]),
             **{name: measured(rows, score, pick(rows, name, TARGET)) for name, (score, _) in METHODS.items()}}
    return {"all": total, "regimes": result}, selected


def combined_positions(parts, empty):
    admitted = pd.concat(parts) if parts else empty
    if admitted.empty:
        return admitted
    chosen = (admitted.sort_values(["signal_at", "entry_score", "expected_capped_net_pct", "verdict"], ascending=[True, False, False, True])
              .drop_duplicates("signal_at").sort_values("timestamp"))
    if chosen.timestamp.shift(-1).lt(chosen.complete_at).any():
        raise ValueError("One combined position at a time must preserve the sealed four-hour clocks")
    return chosen


def monthly_replay(book, earlier_forecasts):
    active, entered, decisions = [], [], {}
    lag = STUDY.AUDIT.SETTLEMENT_LAG
    for side in prior.SIDES:
        history = book.loc[book.verdict.eq(side)]
        held = history.loc[~history.calendar.eq("prior_2025")]
        prequential = [earlier_forecasts[side]]
        decisions[side] = []
        for month, offered in held.groupby("block_start", sort=True):
            start = month - LOOKBACK
            past = history.loc[(history.complete_at + lag).lt(month) & history.signal_at.ge(start)]
            trace = pd.concat(prequential)
            validation = trace.loc[(trace.complete_at + lag).lt(month) & trace.signal_at.ge(start)]
            receipt = SCORE.fit_receipt(past, month)
            proof = SCORE.fit_receipt(validation, month)
            rules, diagnostics = select(validation)
            forecast = train(past, offered)
            decisions[side].append({"month_kst": month.isoformat(), "fit": receipt, "rule_evidence": proof,
                                    "rules": {state: {key: rule[key] for key in ("method", "cut")} for state, rule in rules.items()},
                                    "earlier_clocks_by_regime": {state: value["clocks"] for state, value in diagnostics.items()}})
            for state, rule in rules.items():
                local = forecast.loc[forecast.market_regime.eq(state)]
                model = METHODS[rule["method"]][0]
                active.append(local.assign(policy_score=local[model]))
                entered.append(pick(local, rule["method"], rule["cut"]))
            prequential.append(forecast)
    offered = pd.concat(active) if active else book.iloc[:0].assign(policy_score=np.nan)
    chosen = pd.concat(entered) if entered else book.iloc[:0]
    results = {}
    for calendar in prior.CALENDARS[1:]:
        sample, admissions = (rows.loc[rows.calendar.eq(calendar)] for rows in (offered, chosen))
        sides = {}
        for side in prior.SIDES:
            local = sample.loc[sample.verdict.eq(side)]
            selection = admissions.loc[admissions.verdict.eq(side)]
            sides[side] = {"all": measured(local, "policy_score", selection),
                           "regimes": {state: measured(local.loc[local.market_regime.eq(state)], "policy_score",
                                                       selection.loc[selection.market_regime.eq(state)]) for state in SCORE.STATES}}
        combined = combined_positions([admissions], book.iloc[:0])
        results[calendar] = {"sides": sides, "portfolio": STUDY.AUDIT.quality(combined)["verified"]}
    passed = {side: [state for state in SCORE.STATES if all(rows["sides"][side]["regimes"][state]["passed"] for rows in results.values())]
              for side in prior.SIDES}
    return {"lookback_months": LOOKBACK.months, "from_settled_prior_months": decisions, "heldout_results": results,
            "passes_both_calendars_by_side_and_regime": passed}


def run():
    raw = prior.OUT.read_bytes()
    source = json.loads(raw)
    book = inputs(sealed_prices(source))
    scores, recipes, receipts, histories, earlier_forecasts = {}, {}, {}, {}, {}
    for side in prior.SIDES:
        local = book.loc[book.verdict.eq(side)]
        earlier = local.loc[local.calendar.eq("prior_2025")]
        held = local.loc[~local.calendar.eq("prior_2025")]
        receipts[side] = SCORE.fit_receipt(earlier, SCORE.REPLAY.BEFORE_2026)
        if held.signal_at.lt(SCORE.REPLAY.BEFORE_2026).any():
            raise ValueError("The two held calendars must follow the training cutoff")
        walk = walk_training(earlier)
        earlier_forecasts[side] = walk
        recipes[side], diagnostics = select(walk)
        histories[side] = {"clocks": len(walk), "months": int(walk.block_start.nunique()), "by_regime": diagnostics}
        scores[side] = train(earlier, held)
        print(side, len(earlier), len(held), "rule states from the 2025 walk-forward", list(recipes[side]), flush=True)
    tested, portfolio = {}, {}
    for calendar in prior.CALENDARS[1:]:
        tested[calendar], selected = {}, []
        for side, rows in scores.items():
            tested[calendar][side], chosen = assess(rows.loc[rows.calendar.eq(calendar)], recipes[side])
            selected.extend(chosen)
        admitted = combined_positions(selected, book.iloc[:0])
        portfolio[calendar] = STUDY.AUDIT.quality(admitted)["verified"]
    accepted = {side: [state for state in recipes[side] if all(groups[side]["regimes"][state]["earlier_rule"]["passed"] for groups in tested.values())]
                for side in prior.SIDES}
    monthly = monthly_replay(book, earlier_forecasts)
    result = {**{key: source[key] for key in ("revision", "expanded_revision", *prior.paper.COSTS)}, "status": "settled",
              "observed_at_kst": kst_now().isoformat(), "directional_source_sha256": sha256(raw).hexdigest(), "seal_sha256": source["seal_sha256"],
              "inputs": FIELDS, "training": receipts, "earlier_walk": histories, "rules_from_2025": recipes, "heldout_results": tested,
              "combined_earlier_rules": portfolio, "passes_both_calendars_by_side_and_regime": accepted, "monthly_replay": monthly, "protocol": (
                  "Keep the sealed directional contracts and exact 4-hour costs. Reread features from closed candles only. Learn separate "
                  "linear and tree win scores and a capped net-return forecast on prior 2025 outcomes. Use monthly out-of-time 2025 predictions "
                  "to choose a method and score floor of at least 55 by side and state. Require ordered scores, profitable wins, and the same-count "
                  "net improvement after month omissions. Apply earlier rules and frozen 55-point comparisons to both reused 2026 calendars. "
                  "Refit a second replay each month on the previous 12 months of already settled labels and use only predictions made "
                  "for earlier months to select thresholds. At most one position per clock enters either combined portfolio."),
              "scores": {side: STUDY.settlement.records(rows, [*prior.FIELDS, "calendar", "net_pct", "linear", "tree", "expected_capped_net_pct"])
                         for side, rows in scores.items()}}
    write_json(OUT, result)
    print("Both calendars by side and regime", accepted, flush=True)
    print("Monthly rules passing both calendars", monthly["passes_both_calendars_by_side_and_regime"], flush=True)


if __name__ == "__main__":
    run()
