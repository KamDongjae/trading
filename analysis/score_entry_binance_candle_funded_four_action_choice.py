"""Evaluate both funded directions on each of the two frozen Binance leaders."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_market_context as context
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE, STUDY, RE = context.CHOICE, context.PRIOR, context.SCORE, context.STUDY, context.RE
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_four_action_choice")
LEADERS = tuple(PRIOR.SIDES)
CASH = [*CHOICE.PAYOFFS, "long_funding_pct"]
HEADS = list(PRIOR.paper.SIDE_HEADS.values())
ROLE = [f"{side.lower()}_leader" for side in LEADERS]
SHARED = [f"{side.lower()}_best" for side in LEADERS]
KEYS = ["signal_at", "contract"]
GROUP = [*CHOICE.GROUPS]
INPUTS = [*(name for name in RE.FIELDS if name not in (*RE.liquidity.SIDE_FIELDS, "prior_log_odds")),
          *HEADS, *ROLE, *SHARED]
PROTOCOLS = {"linear_win": ("linear", False, False), "tree_win": ("tree", False, False),
             "linear_positive_net": ("linear", True, False), "tree_positive_net": ("tree", True, False),
             "linear_net_rank": ("linear", True, True), "tree_net_rank": ("tree", True, True)}


def inputs(rows):
    paired = {side: rows.loc[rows.verdict.eq(side)].set_index("signal_at", drop=False).sort_index() for side in LEADERS}
    long, short = (paired[side] for side in LEADERS)
    if (not long.index.is_unique or not long[CHOICE.CLOCK].equals(short[CHOICE.CLOCK])
            or long.timestamp.shift(-1).lt(long.complete_at).any()):
        raise ValueError("Keep exactly two original leader records per non-overlapping funded clock")
    for field, first, second in zip(HEADS, (long, short), (short, long), strict=True):
        if not first.probability.eq(first[field]).all() or first[field].lt(second[field]).any():
            raise ValueError("The action menus must retain the original directional leaders")
    same = long.contract.eq(short.contract)
    fields = [*CASH, *HEADS, "ticker"]
    if not long.loc[same, fields].equals(short.loc[same, fields]):
        raise ValueError("A shared leader contract must have one identical pair of exact cashflows")
    one_per_contract = rows.drop_duplicates(KEYS).copy()
    amended = one_per_contract.join(pd.DataFrame({name: item.probability for name, item in zip(SHARED, (long, short), strict=True)}),
                                   on="signal_at", validate="many_to_one")
    for name, item in zip(ROLE, (long, short), strict=True):
        amended[name] = amended.contract.eq(amended.signal_at.map(item.contract)).astype(float)
    paid = amended[list(CHOICE.PAYOFFS)]
    if not np.isfinite(paid).all(axis=None) or paid.gt(0.).all(axis=1).any():
        raise ValueError("A single contract needs complete cashflows and mutually exclusive funded winning directions")
    return RE.inputs(amended).sort_values(KEYS, ignore_index=True)


def forecast(past, held):
    weights = weighted_windows(past)
    label = np.select([past.long_net_pct.gt(0.), past.short_net_pct.gt(0.)], [1, 2], default=0)
    raw = past[INPUTS].replace([np.inf, -np.inf], np.nan)
    lower, upper = raw.quantile(.01), raw.quantile(.99)
    median = raw.median().fillna(0.)
    before, after = (frame[INPUTS].replace([np.inf, -np.inf], np.nan).clip(lower, upper, axis=1).fillna(median)
                     for frame in (past, held))
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(before, sample_weight=weights)
        x, y = scaler.transform(before), scaler.transform(after)
        linear = LogisticRegression(C=.08, max_iter=400).fit(x, label, sample_weight=weights)
        tree = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=8, min_samples_leaf=36, l2_regularization=8.,
                                              early_stopping=False, random_state=24).fit(x, label, sample_weight=weights)
        value = Ridge(alpha=40.).fit(x, past[list(CHOICE.PAYOFFS)].clip(-RE.PAYOFF_CAP, RE.PAYOFF_CAP), sample_weight=weights)
        payoff = value.predict(y)
        result = held.assign(expected_long=payoff[:, 0], expected_short=payoff[:, 1])
        for name, model in (("linear", linear), ("tree", tree)):
            p = model.predict_proba(y)
            if (not np.array_equal(model.classes_, [0, 1, 2]) or not np.isfinite(p).all()
                    or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-10)):
                raise ValueError("Every contract requires all three funded outcome probabilities")
            result = result.assign(**{f"{name}_long": p[:, 1], f"{name}_short": p[:, 2]})
    return result


def actions(contracts):
    offers = []
    for side, head, role, net in zip(LEADERS, HEADS, ROLE, CHOICE.PAYOFFS, strict=True):
        label = side.lower()
        offers.append(contracts.assign(verdict=side, raw_score=contracts[head], native=contracts[role].eq(1.),
                                       net_pct=contracts[net],
                                       linear=contracts[f"linear_{label}"], tree=contracts[f"tree_{label}"],
                                       expected=contracts[f"expected_{label}"]))
    return pd.concat(offers, ignore_index=True)


def top(rows, priority):
    return rows.sort_values(["signal_at", *priority, "native", "contract", "verdict"],
                            ascending=[True, *[False for _ in priority], False, True, True]).drop_duplicates("signal_at")


def select(offered, method, cut):
    model, positive, net_rank = PROTOCOLS[method]
    ranked = offered.assign(probability=offered[model])
    available = ranked.probability.ge(cut) & (ranked.expected.gt(0.) if positive else True)
    return top(ranked.loc[available], ["expected", "probability"] if net_rank else ["probability"]), top(ranked, ["probability"])


def metric(rows):
    return STUDY.AUDIT.quality(rows)["verified"]


def compare(control, entered, ranked):
    baseline = CHOICE.raw_baseline(control, entered)
    clocks = control.set_index("signal_at").loc[entered.signal_at]
    paid, raw, matched = metric(entered), metric(baseline), metric(clocks)
    delta = (entered.groupby("block_start").net_pct.sum() - baseline.groupby("block_start").net_pct.sum())
    omit = {month.isoformat(): float(delta.drop(month).sum()) for month in delta.index}
    ordering = SCORE.REPLAY.concordance(ranked, ("market_regime", "verdict"))
    passed = STUDY.frontier.robust_at_cost(entered) and ordering["ordering_supported"]
    return {"paid": paid, "same_count_native": raw, "same_clock_native": matched,
            "net_delta_at_same_count_pct": paid["sum_net_pct"] - raw["sum_net_pct"],
            "net_delta_at_same_clocks_pct": paid["sum_net_pct"] - matched["sum_net_pct"],
            "losses_avoided_at_same_count": raw["losses"] - paid["losses"],
            "opposite_leader_positions": int((~entered.native).sum()), "net_delta_by_month_omission": omit,
            "score_order": ordering, "passes_55_net_and_score": bool(passed),
            "passes_with_same_count_improvement": bool(passed and len(omit) >= 3 and min(omit.values()) > 0.)}


def native_control(offered):
    return top(offered.loc[offered.native], ["raw_score"]).assign(probability=lambda x: x.raw_score)


def choose_rules(walk):
    rules, coverage = {}, {}
    for state in SCORE.STATES:
        rows = walk.loc[walk.market_regime.eq(state)]
        baseline = native_control(rows)
        accepted = []
        for name in PROTOCOLS:
            for cut in CHOICE.CUTS:
                chosen, ranked = select(rows, name, cut)
                if not STUDY.frontier.robust_at_cost(chosen):
                    continue
                evidence = compare(baseline, chosen, ranked)
                if evidence["passes_with_same_count_improvement"]:
                    accepted.append((min(evidence["net_delta_by_month_omission"].values()), len(chosen), -cut, name, evidence))
        coverage[state] = {"clocks": rows.signal_at.nunique(), "qualifying_rules": len(accepted)}
        if accepted:
            _, _, cutoff, method, evidence = max(accepted, key=lambda item: item[:-1])
            rules[state] = {"method": method, "cut": -cutoff, "out_of_time_2025": evidence}
    return rules, coverage


def evaluate(offered, rules, control_models):
    overall = {}
    for state in ("all", *SCORE.STATES):
        rows = offered if state == "all" else offered.loc[offered.market_regime.eq(state)]
        control = native_control(rows)
        native = rows.loc[rows.native]
        results = {}
        for method in PROTOCOLS:
            results[method] = compare(control, *select(rows, method, TARGET))
            results[f"{method}_native_only"] = compare(control, *select(native, method, TARGET))
        if state in rules:
            rule = rules[state]
            results["earlier_frozen_rule"] = compare(control, *select(rows, rule["method"], rule["cut"]))
        weaker = rows.merge(control[KEYS + ["verdict"]], on=KEYS, suffixes=("", "_native"), validate="many_to_one")
        weaker = weaker.loc[weaker.verdict.ne(weaker.verdict_native)].assign(probability=lambda x: x.raw_score)
        raw_admitted = control.loc[control.probability.ge(TARGET)]
        reversed_control = weaker.loc[weaker.signal_at.isin(raw_admitted.signal_at)]
        if len(reversed_control) != len(raw_admitted):
            raise ValueError("Reverse every admitted raw direction on its own contract and original clock")
        joint = control_models.loc[control_models.signal_at.isin(control.signal_at)]
        joint_scores = CHOICE.choose(joint, "joint_tree", TARGET, False)
        overall[state] = {"clocks": len(control), "raw_at_55": metric(raw_admitted),
                          "raw_at_55_reversed_same_contract": metric(reversed_control),
                          "previous_joint_tree_at_55": metric(joint_scores.loc[joint_scores.admitted]), "comparisons": results}
    return overall


def run():
    blobs = {key: path.read_bytes() for key, path in {"directional": PRIOR.OUT, "expanded_training": context.rare.OUT,
                                                      "previous_joint": CHOICE.OUT}.items()}
    hashes = {key: sha256(blob).hexdigest() for key, blob in blobs.items()}
    source, rare, former = map(json.loads, blobs.values())
    if (any(report["status"] != "settled" or any(report[field] != source[field]
            for field in ("revision", "expanded_revision", *PRIOR.paper.COSTS)) for report in (rare, former))
            or rare["sources"]["directional"] != hashes["directional"] or former["directional_source_sha256"] != hashes["directional"]):
        raise ValueError("All comparison arms need the original two cost-identical paid archives")
    previous = PRIOR.PARSE(pd.DataFrame(former["predictions"]))
    paid = context.observations(source, rare)
    base = inputs(paid)
    earlier = base.loc[base.calendar.eq("prior_2025")]
    future = base.loc[~base.calendar.eq("prior_2025")]
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if fit["clocks"] != rare["fit"]["clocks"] or not previous.signal_at.is_unique or set(future.signal_at) != set(previous.signal_at):
        raise ValueError("Use the enriched earlier clocks and both same-date comparison books")
    # Recover the original contract names for the joint-tree comparison.
    for side in LEADERS:
        label = side.lower()
        lookup = paid.loc[paid.verdict.eq(side)].set_index("signal_at")
        exact = lookup.loc[previous.signal_at]
        if not np.array_equal(previous[f"{label}_contract"], exact.contract) or not np.array_equal(previous[f"{label}_net_pct"], exact.net_pct):
            raise ValueError("The joint-tree comparison must preserve its original contract and funded payout")
        previous[f"{label}_ticker"] = exact.ticker.to_numpy()
    walk = []
    for month, batch in earlier.groupby("block_start", sort=True):
        if month < pd.Timestamp("2025-05-01"):
            continue
        past = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        SCORE.fit_receipt(past, month)
        walk.append(actions(forecast(past, batch)))
    rules, coverage = choose_rules(pd.concat(walk, ignore_index=True))
    held = {name: evaluate(rows, rules, previous.loc[previous.calendar.eq(name)])
            for name, rows in actions(forecast(earlier, future)).groupby("calendar")}
    passes = {state: bool(state in rules and all(
        results[state]["comparisons"]["earlier_frozen_rule"]["passes_with_same_count_improvement"] for results in held.values()))
              for state in SCORE.STATES}
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "sources": hashes, "fit": fit, "inputs": INPUTS,
                     "contracts_in_training": len(earlier), "rules_from_2025": rules, "earlier_out_of_time_coverage": coverage,
                     "heldout_results": held, "passes_both_calendars_by_regime": [state for state in passes if passes[state]],
                     "protocol": ("On each pre-existing four-hour tape, consider both sides on each of the two original leaders. "
                                  "Deduplicate contracts, fit mutually exclusive funded win labels, and compare four actions versus "
                                  "the same score models limited to the original two actions. Compare same-date and matched-count "
                                  "controls, freeze rules using only chronological 2025 forecasts, and keep each previously used 2026 "
                                  "evaluation calendar separate. Neither test calendar selects entry rules.")})
    print("Four-action rules passing both archived calendars", [state for state in passes if passes[state]], flush=True)


if __name__ == "__main__":
    run()
