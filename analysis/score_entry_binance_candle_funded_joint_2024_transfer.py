"""Transfer earlier single-contract direction evidence without fabricating matched leaders."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
import score_entry_binance_candle_funded_regime_payoff_2024 as year2024
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
CONTEXT, SHADOW = exclusive.experiment.context, exclusive.shadow
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_2024_transfer")
ARCHIVES = {"historical_liquid": year2024.OUT, "historical_crash": year2024.crash.OUT.with_stem(year2024.crash.OUT.stem + "_2024")}
WINDOW = *PRIOR.TOP.CLOCK, "contract", "ticker"
PAYOFFS = ("long_net", "short_net")
HEADS = {"earlier_25": .25, "earlier_50": .50}
CUTS = (0., .75)


def legacy(costs):
    parts, sources = [], {}
    for name, path in ARCHIVES.items():
        blob = path.read_bytes()
        report = json.loads(blob)
        seal = report["sealed_orders"]
        fields = list(seal[0])
        paid = report["settled_orders"]
        if (report["status"] != "settled" or any(report[key] != costs[key] for key in PRIOR.TOP.pairs.TIMINGS)
                or sha256(json.dumps(seal, sort_keys=True).encode()).hexdigest() != report["sealed_plan_sha256"]
                or [{key: row[key] for key in fields} for row in paid] != seal):
            raise ValueError("Older contracts must retain their exact paid cost, original seal and timing")
        rows = PRIOR.PARSE(pd.DataFrame(paid)).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
        net = rows.long_net.where(rows.verdict.eq("LONG"), rows.short_net)
        if not net.eq(rows.net_pct).all() or not np.isfinite(rows[list(PAYOFFS)].to_numpy(dtype=float)).all():
            raise ValueError("Reconcile the published 2024 chosen return with its two paid alternatives")
        parts.append(rows[[*WINDOW, *PAYOFFS]].assign(source=name))
        sources[name] = sha256(blob).hexdigest()
    joined = pd.concat(parts, ignore_index=True)
    features = STUDY.FRESH.score_features(joined, joined[PRIOR.TOP.CLOCK].iloc[:0], since=pd.Timestamp("2024-01-01"))
    if len(features) != len(joined) or features.duplicated(["signal_at", "contract"]).any():
        raise ValueError("Every additional 2024 contract needs a unique closed-hour feature row")
    return features, sources


def old_sample(parent):
    _, links, _, _, pool = SCORE.study_data()
    if links != parent["sources"]:
        raise ValueError("Use the exact training receipt archives of the existing pre-2025 score")
    boundary = SCORE.REPLAY.BEFORE_2025
    prior = pool.loc[(pool.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(boundary)].copy()
    extra, references = legacy(parent)
    terms = [*SCORE.expansion.FEATURES, *PAYOFFS]
    old = pd.concat([prior[[*WINDOW, *terms]].assign(source="original_paid_training"), extra[[*WINDOW, *terms, "source"]]], ignore_index=True)
    if (not old.signal_at.dt.year.eq(2024).all() or not np.isfinite(old[terms].to_numpy(dtype=float)).all()
            or (old.long_net.gt(0.) & old.short_net.gt(0.)).any()):
        raise ValueError("Use only finite 2024 cashflows with mutually exclusive wins on each contract")
    key = ["signal_at", "contract"]
    duplicates = old.loc[old.duplicated(key, keep=False)]
    for _, values in duplicates.groupby(key):
        if not np.allclose(values[list(PAYOFFS)], values[list(PAYOFFS)].iloc[0], rtol=0., atol=1e-10):
            raise ValueError("All earlier sources must agree on the same contract and clock")
    counts = old.groupby("source").size().to_dict()
    old = old.drop_duplicates(key).sort_values("timestamp", ignore_index=True)
    return old, {**links, **references}, counts


def fit_2024(old):
    cut = SCORE.REPLAY.BEFORE_2025
    receipt = SCORE.fit_receipt(old, cut)
    positive = old.long_net.gt(0.)
    informative = positive.ne(old.short_net.gt(0.))
    features = list(SCORE.expansion.FEATURES)
    selected = [*features, *(f"regime_{state}" for state in SCORE.STATES)]
    x = old[features].assign(**{f"regime_{state}": old.market_regime.eq(state).astype(float) for state in SCORE.STATES})
    earlier = old.loc[informative]
    y = positive.loc[informative]
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=5, min_samples_leaf=22, l2_regularization=10.,
                                               random_state=17, early_stopping=False).fit(x.loc[informative], y,
                                                                                       sample_weight=weighted_windows(old).loc[informative])
    return model, selected, {**receipt, "single_contract_decisive": len(earlier), "long_only": int(y.sum()), "short_only": int((~y).sum()),
                             "decisive_regime_counts": earlier.market_regime.value_counts().to_dict()}


def directional_prior(model, features, offered):
    shares = {}
    with threadpool_limits(limits=1):
        for side in ("long", "short"):
            columns = {f"{side}_{field}": field for field in SCORE.expansion.FEATURES if field not in ("btc_r4", "btc_r24")}
            selected = offered[[*columns, *[key for key in features if key.startswith("regime_")], "btc_r4", "btc_r24"]]
            book = selected.rename(columns=columns)[features]
            shares[side] = pd.Series(model.predict_proba(book)[:, 1], index=offered.index)
    return expit(offsets(shares["long"]) + offsets(shares["short"]))


def run():
    directional, rare = (path.read_bytes() for path in (PRIOR.OUT, CONTEXT.rare.OUT))
    current, added = map(json.loads, (directional, rare))
    joint = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if joint is None:
        raise ValueError("The existing frozen paired model and prospective forecast must match the comparison")
    meta = joint["metadata"]
    training_raw = SCORE.expansion.OUT.read_bytes()
    source = json.loads(training_raw)
    parent = {"sources": {"expanded_training_sha256": sha256(training_raw).hexdigest(),
                          "exact_labels_sha256": source["sources"]["existing_label_audit_sha256"]},
              **{key: meta[key] for key in PRIOR.TOP.pairs.TIMINGS}}
    if (meta["directional_source_sha256"] != sha256(directional).hexdigest() or meta["replay_sha256"] != sha256(rare).hexdigest()
            or current["status"] != "settled" or added["status"] != "settled" or source["status"] != "settled"
            or any(meta[key] != current[key] or meta[key] != source[key] for key in PRIOR.TOP.pairs.TIMINGS)):
        raise ValueError("Hold timing, costs and the settled archives fixed across the two calendar vintages")
    old, references, vintage_counts = old_sample(parent)
    previous, fields, older_fit = fit_2024(old)
    pairs = CHOICE.pair(CHOICE.rescore.inputs(CONTEXT.observations(current, added)))
    earlier = pairs.loc[pairs.calendar.eq("prior_2025")]
    held = pairs.loc[~pairs.calendar.eq("prior_2025")]
    before = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, before)
    if fit != meta["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Keep both 2026 sets and the unchanged 2025 fit")
    conditional_model, paired_counts = exclusive.learn(earlier, before)
    directions = exclusive.predict(conditional_model, held)
    older = directional_prior(previous, fields, held)
    combined = {**directions, **{key: (1. - weight) * directions["exclusive"] + weight * older for key, weight in HEADS.items()},
                "earlier_only": older}
    frozen = CHOICE.forecast(joint["model"], held)
    scored = exclusive.remap(frozen, combined)
    result = {}
    for calendar, sample in scored.groupby("calendar"):
        by_regime = {"all": sample, **{state: sample.loc[sample.market_regime.eq(state)] for state in SCORE.STATES}}
        result[calendar] = {key: {method: {f"{floor:.2f}": exclusive.compare(rows, method, floor) for floor in CUTS}
                                  for method in (BASE, "exclusive", "earlier_only", *HEADS)}
                            for key, rows in by_regime.items()}
    repeated = {state: [f"{method}/{floor:.2f}" for method in HEADS for floor in CUTS if all(
        sample[state][method][f"{floor:.2f}"]["passes_with_same_count_improvement"]
        and sample[state][method][f"{floor:.2f}"]["on_original_same_clocks"]["net_delta_pct"] > 0. for sample in result.values())]
                for state in SCORE.STATES}
    write_json(OUT, {**{key: current[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "sources": references,
                     "fit_2024": older_fit, "source_counts_2024": vintage_counts, "fit_2025": {**fit, **paired_counts},
                     "heldout_results": result, "passes_both_calendars_by_regime": repeated,
                     "protocol": ("Train a separate conditional direction vote on exactly priced 2024 single-contract windows. "
                                  "Map its per-contract long and short probabilities onto each later pair and blend with the 2025 "
                                  "paired conditional direction. Retain the frozen joint opportunity and both-win probabilities, "
                                  "original four-hour costs and both wholly separate 2026 evaluation calendars.")})
    print("2024 transfer", older_fit, "qualified by regime", repeated, flush=True)


if __name__ == "__main__":
    run()
