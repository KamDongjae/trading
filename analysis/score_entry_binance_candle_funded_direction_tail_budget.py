"""Test exact four-hour loss vetoes on the unchanged joint-direction entries."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_pair_stops as stop_study
import score_entry_binance_candle_funded_extreme_direction_pair_training as rare
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE, STUDY = stop_study.choice, stop_study.PRIOR, stop_study.SCORE, stop_study.STUDY
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_direction_tail_budget")
RISK_MODELS = ("linear_tail", "tree_tail")
RETENTIONS = (.50, .65, .80)
LOSS, PAYOFF_CAP = -8., 25.
ENTRY_GATE = "joint_tree"
CLOCK = CHOICE.CLOCK


def inputs(source, supplemental, stops):
    if (STUDY.proof_hash(supplemental["plan"]) != supplemental["seal_sha256"]
            or STUDY.proof_hash(stops["entries"]) != stops["seal_sha256"]):
        raise ValueError("The paid training windows and the entry comparison must preserve their original dates")
    base = CHOICE.rescore.sealed_prices(source)
    baseline = base.loc[base.calendar.eq("prior_2025")]
    retained = PRIOR.PARSE(pd.DataFrame(supplemental["plan"]["original_retained"]))
    extra = []
    for side, records in supplemental["settled_training_choices"].items():
        if [{key: row[key] for key in PRIOR.FIELDS} for row in records] != supplemental["plan"]["choices"][side]:
            raise ValueError("Keep the newly paid earlier direction and clock")
        extra.append(PRIOR.PARSE(pd.DataFrame(records)).assign(calendar="prior_2025"))
    added = pd.concat(extra, ignore_index=True)
    if (not len(added) or not np.isfinite(added.net_pct).all()
            or not added.net_pct.eq(added.long_net_pct.where(added.verdict.eq("LONG"), added.short_net_pct)).all()
            or not baseline.loc[baseline.verdict.eq("LONG") & baseline.signal_at.isin(retained.signal_at), PRIOR.TOP.CLOCK]
            .sort_values("signal_at", ignore_index=True).equals(retained[PRIOR.TOP.CLOCK].sort_values("signal_at", ignore_index=True))):
        raise ValueError("Earlier risk labels must reconcile with each preserved four-hour return")
    anchors = PRIOR.PARSE(pd.DataFrame(stops["entries"]))
    keys = [*CLOCK, "contract", "ticker", "verdict", "net_pct"]
    backed = anchors.merge(base[keys], on=keys, how="left", validate="one_to_one", indicator=True)
    if (not backed._merge.eq("both").all() or not anchors.probability.ge(TARGET).all()
            or not anchors.signal_at.is_unique or anchors.timestamp.shift(-1).lt(anchors.complete_at).any()):
        raise ValueError("Every scored entry must preserve its existing funded direction and four-hour window")
    complete = pd.concat([base, added], ignore_index=True)
    vectors = CHOICE.rescore.inputs(complete)
    features = [*CHOICE.rescore.FIELDS]
    entries = anchors.merge(vectors[[*keys, *features]], on=keys, validate="one_to_one")
    if len(entries) != len(anchors):
        raise ValueError("An entry cannot lose its closed feature snapshot")
    augmented = vectors.loc[vectors.calendar.eq("prior_2025") & vectors.signal_at.isin(pd.concat([retained.signal_at, added.signal_at]))]
    counts = augmented.groupby("verdict").signal_at.nunique()
    interval = augmented.loc[augmented.verdict.eq("LONG")].sort_values("timestamp")
    if (augmented.duplicated(["signal_at", "verdict"]).any() or len(counts) != len(PRIOR.SIDES) or counts.nunique() != 1
            or counts.iat[0] != supplemental["fit"]["clocks"] or len(augmented) != len(PRIOR.SIDES) * counts.iat[0]
            or interval.timestamp.shift(-1).lt(interval.complete_at).any()):
        raise ValueError("Each earlier risk window must retain both exact choices and no duplicate side")
    return augmented, entries


def target(rows):
    return np.select([rows.net_pct.le(LOSS), rows.net_pct.le(0.), rows.net_pct.lt(-LOSS)], [0, 1, 2], default=3)


def mean_payoffs(past):
    weighted = past.assign(bucket=target(past), weight=weighted_windows(past))
    weighted["amount"] = weighted.net_pct.clip(-PAYOFF_CAP, PAYOFF_CAP) * weighted.weight
    pooled = weighted.groupby("bucket")[["weight", "amount"]].sum()
    if set(pooled.index) != set(range(4)):
        raise ValueError("Four funded amounts need positive support in the earlier direction")
    average = (pooled.amount / pooled.weight).to_numpy()
    means = {}
    for state in SCORE.STATES:
        cells = weighted.loc[weighted.market_regime.eq(state)].groupby("bucket")[["weight", "amount"]].sum().reindex(range(4), fill_value=0.)
        means[state] = (cells.amount.to_numpy() + MIN_CALIBRATION * average) / (cells.weight.to_numpy() + MIN_CALIBRATION)
    return means


def forecasts(past, offered):
    predictions = []
    for side, future in offered.groupby("verdict"):
        earlier = past.loc[past.verdict.eq(side)]
        weight = weighted_windows(earlier)
        means = mean_payoffs(earlier)
        conditional_returns = np.stack([means[state] for state in future.market_regime])
        fields = CHOICE.rescore.FIELDS
        x = earlier[fields].replace([np.inf, -np.inf], np.nan)
        lower, upper = x.quantile(.01), x.quantile(.99)
        median = x.median().fillna(0.)
        training, test = (rows[fields].replace([np.inf, -np.inf], np.nan).clip(lower, upper, axis=1).fillna(median)
                          for rows in (earlier, future))
        with threadpool_limits(limits=1):
            scale = StandardScaler().fit(training, sample_weight=weight)
            fit, held = scale.transform(training), scale.transform(test)
            buckets = target(earlier)
            linear = LogisticRegression(C=.08, max_iter=400).fit(fit, buckets, sample_weight=weight)
            tree = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=8, min_samples_leaf=36, l2_regularization=8.,
                                                  early_stopping=False, random_state=24).fit(fit, buckets, sample_weight=weight)
            rated = future.copy()
            for name, model in zip(RISK_MODELS, (linear, tree), strict=True):
                values = model.predict_proba(held)
                if (not np.array_equal(model.classes_, np.arange(4)) or not np.isfinite(values).all()
                        or not np.allclose(values.sum(axis=1), 1., atol=1e-10, rtol=0.)):
                    raise ValueError("The risk forecast must cover the four real net-return outcomes")
                rated[name] = values[:, 0]
                rated[f"{name}_win"] = values[:, 2:].sum(axis=1)
                rated[f"{name}_expected_net"] = (values * conditional_returns).sum(axis=1)
        predictions.append(rated)
    return pd.concat(predictions).sort_values("signal_at")


def measure(book, selected, model):
    raw = CHOICE.rescore.liquidity.original_at_selected_counts(book, selected)
    test = CHOICE.rescore.liquidity.contrast(selected, raw)
    wins = selected.assign(probability=selected[f"{model}_win"])
    rank = SCORE.REPLAY.concordance(wins, ("market_regime", "verdict"))
    loss = book.net_pct.le(LOSS)
    ordering = SCORE.REPLAY.concordance(book.assign(probability=book[model], net_pct=np.where(loss, 1., -1.)), ("market_regime", "verdict"))
    passed = (STUDY.frontier.robust_at_cost(selected) and test["passes_profit_win_floor_and_month_omissions"]
              and test["severe_losses_avoided"] > 0 and rank["ordering_supported"])
    return {"clocks": len(book), "paid": test["selected"]["verified"], "matched_raw": test["same_count_original"]["verified"],
            "severe_losses_avoided": test["severe_losses_avoided"], "net_delta_at_same_count_pct": test["delta_net_pct"],
            "month_omission_net_delta_pct": {key: saved["net_delta_pct"] for key, saved in test["omit_each_month"].items()},
            "tail_brier": float((book[model] - loss).pow(2).mean()) if len(book) else None, "tail_order": ordering,
            "win_score_order": rank, "passes_profit_win_tail_and_score": bool(passed)}


def pick(rows, method, cutoff, expected_gate):
    keep = rows[method].le(cutoff)
    if expected_gate:
        keep &= rows[f"{method}_expected_net"].gt(0.)
    return rows.loc[keep]


def prior_cuts(training):
    rules, candidates, evidence = {}, {}, {}
    for state in SCORE.STATES:
        for side in PRIOR.SIDES:
            keys = f"{state}/{side}"
            sample = training.loc[training.market_regime.eq(state) & training.verdict.eq(side)]
            if len(sample) < MIN_CALIBRATION:
                continue
            trials, accepted = [], []
            for model in RISK_MODELS:
                for retention in RETENTIONS:
                    cutoff = float(sample[model].quantile(retention))
                    for expected_gate in (False, True):
                        rule = {"model": model, "cutoff": cutoff, "retention": retention, "positive_expected_net": expected_gate}
                        selected = pick(sample, model, cutoff, expected_gate)
                        trials.append(rule)
                        if not STUDY.frontier.robust_at_cost(selected):
                            continue
                        report = measure(sample, selected, model)
                        if report["passes_profit_win_tail_and_score"]:
                            accepted.append((min(report["month_omission_net_delta_pct"].values()), len(selected), rule, report))
            candidates[keys] = trials
            evidence[keys] = {"earlier_positions": len(sample), "earlier_months": int(sample.block_start.nunique()), "qualifying_rules": len(accepted)}
            if accepted:
                _, _, rule, record = max(accepted, key=lambda item: item[:2])
                rules[keys] = {**rule, "earlier_evidence": record}
    return rules, candidates, evidence


def evaluate(held, trials, rules):
    report, selected = {}, []
    for state in SCORE.STATES:
        for side in PRIOR.SIDES:
            key = f"{state}/{side}"
            sample = held.loc[held.market_regime.eq(state) & held.verdict.eq(side)]
            tests = {}
            for rule in trials.get(key, []):
                model, gate, retention = rule["model"], rule["positive_expected_net"], rule["retention"]
                label = f"{model}/{retention}" + ("/positive_net" if gate else "")
                tests[label] = measure(sample, pick(sample, model, rule["cutoff"], gate), model)
            matched = {}
            for model in RISK_MODELS:
                for retain in (.50, .75):
                    choices = CHOICE.rescore.liquidity.matched_rank(sample.assign(priority=-sample[model]), "priority", retain)
                    matched[f"{model}/{retain}"] = measure(sample, choices, model)
            item = {"all_55_entries": STUDY.AUDIT.quality(sample)["verified"], "prior_cut_comparisons": tests, "matched_risk_rank": matched}
            if key in rules:
                rule = rules[key]
                chosen = pick(sample, rule["model"], rule["cutoff"], rule["positive_expected_net"])
                item["earlier_rule"] = measure(sample, chosen, rule["model"])
                selected.append(chosen)
            report[key] = item
    admitted = pd.concat(selected) if selected else held.iloc[:0]
    return {"contexts": report, "prior_rules_pooled": STUDY.AUDIT.quality(admitted)["verified"]}


def risk_rank_diagnostics(future):
    results = {}
    for name, rows in future.groupby("calendar"):
        scopes = {"all": rows, **{f"{state}/{side}": group for (state, side), group in rows.groupby(["market_regime", "verdict"])}}
        results[name] = {}
        for scope, offered in scopes.items():
            comparisons = {}
            for model in RISK_MODELS:
                priors = {"tail": -offered[model], "win": offered[f"{model}_win"],
                          "win_minus_tail": offered[f"{model}_win"] - offered[model]}
                for rank, priority in priors.items():
                    for fraction in (.50, .75):
                        chosen = CHOICE.rescore.liquidity.matched_rank(offered.assign(priority=priority), "priority", fraction)
                        comparisons[f"{model}/{rank}/{fraction}"] = measure(offered, chosen, model)
            results[name][scope] = comparisons
    return {"status": "exploratory_matched_counts", "results": results,
            "protocol": "Rank the same pre-entry forecasts by win probability, inverse severe-loss probability or win minus severe-loss probability. "
                        "Keep the requested count within each month, market state and side. These retrospective quotas compare rankings on the same "
                        "two archived books and do not decide entries."}


def archived_forecasts(report, stops):
    keys = [*CLOCK, "contract", "verdict", "probability", "net_pct"]
    anchors = PRIOR.PARSE(pd.DataFrame(stops["entries"]))
    held = anchors.loc[~anchors.calendar.eq("prior_2025"), keys].sort_values("signal_at", ignore_index=True)
    forecasts = PRIOR.PARSE(pd.DataFrame(report["forecasts"])).sort_values("signal_at", ignore_index=True)
    if not forecasts[keys].equals(held):
        raise ValueError("Recheck only the original held-out entries and verified four-hour outcomes")
    return forecasts


def run():
    paths = {"directional": PRIOR.OUT, "rare": rare.OUT, "stops": stop_study.OUT}
    raw = {key: path.read_bytes() for key, path in paths.items()}
    fingerprints = {key: sha256(blob).hexdigest() for key, blob in raw.items()}
    source, supplement, stops = (json.loads(raw[key]) for key in paths)
    if (any(report["status"] != "settled" or any(report[key] != source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))
            for report in (supplement, stops)) or stops["sources"]["directional_sha256"] != fingerprints["directional"]
            or supplement["sources"]["directional"] != fingerprints["directional"]):
        raise ValueError("Use the same paid book with unchanged costs, training and selected joint entries")
    if OUT.is_file():
        previous = json.loads(OUT.read_bytes())
        if previous["sources"] == fingerprints and previous["status"] == "settled":
            future = archived_forecasts(previous, stops)
            write_json(OUT, {**previous, "rank_diagnostics": risk_rank_diagnostics(future)})
            print("Rechecked fixed-count win and severe-loss rankings", len(future), flush=True)
            return
    earlier, anchors = inputs(source, supplement, stops)
    prequential = []
    for month, batch in anchors.loc[anchors.calendar.eq("prior_2025")].groupby("block_start", sort=True):
        prior = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        SCORE.fit_receipt(prior, month)
        prequential.append(forecasts(prior, batch))
    calibrated = pd.concat(prequential)
    rules, trials, evidence = prior_cuts(calibrated)
    print("2025 out-of-time entries", len(calibrated), "qualifying contexts", list(rules), flush=True)
    fit = SCORE.fit_receipt(earlier, SCORE.REPLAY.BEFORE_2026)
    future = forecasts(earlier, anchors.loc[~anchors.calendar.eq("prior_2025")])
    results = {name: evaluate(rows, trials, rules) for name, rows in future.groupby("calendar")}
    passed = [key for key in rules if all(result["contexts"][key]["earlier_rule"]["passes_profit_win_tail_and_score"] for result in results.values())]
    fields = [*CLOCK, "contract", "verdict", "probability", "net_pct", *(field for name in RISK_MODELS for field in (name, f"{name}_win", f"{name}_expected_net"))]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "sources": fingerprints, "entry_gate": ENTRY_GATE,
                     "fit": fit, "exact_training_clocks": earlier.signal_at.nunique(), "prior_out_of_time_entries": len(calibrated),
                     "calibration_by_regime_side": evidence, "rules_from_2025": rules, "heldout_results": results,
                     "passes_both_calendars_by_regime_side": passed, "forecasts": STUDY.settlement.records(future, fields),
                     "rank_diagnostics": risk_rank_diagnostics(future),
                     "protocol": "Use the already sealed joint-tree 55-point entries and exact four-hour round-trip results. Fit a four-outcome "
                                 "return distribution for each side on earlier paid pairs, including extra 2025 extremes. Use monthly out-of-time "
                                 "2025 entries to choose a maximum modeled probability of losing at least 8%, optionally requiring positive capped "
                                 "expected net. Compare with the highest original scores at equal monthly regime and side counts across the two "
                                 "established 2026 calendars. Fixed-count risk rankings are diagnostics rather than portfolio rules."})
    print("Risk vetoes qualifying in both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
