"""Learn candidate switches from 2025 funded runner-ups and test the locked 2026 books."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_market_context as context
import score_entry_binance_candle_funded_four_action_choice as four
import score_entry_binance_candle_funded_rank_two_replay as replay
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY, UNIVERSE = replay.PRIOR, replay.SCORE, replay.STUDY, replay.universe
TRAINING = replay.OUT.with_stem("score_entry_binance_candle_funded_rank_two_prior_2025")
TRAINING_RECEIPTS = replay.RECEIPTS.with_stem("binance_funded_rank_two_prior_2025_receipts")
OUT = replay.OUT.with_stem("score_entry_binance_candle_funded_rank_two_switch")
IDENTITY = ["signal_at", "contract", "verdict", "native"]
SIGNED = ("r1", "r4", "r12", "r24", "relative4", "relative24", "btc_r4", "btc_r24")
NEUTRAL = ("range24", "sd24", "log_turnover")


def sources():
    raw, extra = (path.read_bytes() for path in (PRIOR.OUT, context.rare.OUT))
    old, archives = json.loads(raw), json.loads(extra)
    identifiers = {"directional_sha256": sha256(raw).hexdigest(), "additional_2025_sha256": sha256(extra).hexdigest()}
    if (any(book["status"] != "settled" for book in (old, archives)) or any(old[key] != archives[key] for key in UNIVERSE.COSTS)
            or archives["sources"]["directional"] != identifiers["directional_sha256"]):
        raise ValueError("Historical runner-ups must keep the same earlier price and cost sources")
    return old, archives, identifiers


def training_book(archive, expanded, identifiers):
    selected = context.observations(archive, expanded).loc[lambda rows: rows.calendar.eq("prior_2025")]
    if TRAINING.is_file():
        report = json.loads(TRAINING.read_bytes())
        if report["sources"] != identifiers or STUDY.proof_hash(report["plan"]) != report["plan_sha256"]:
            raise ValueError("Reuse the original immutable 2025 sample before retrieving payouts")
    else:
        _, training_sources, _, original, pool = SCORE.study_data()
        before_2025, _, _, timing = SCORE.chronological_sets(original, pool)
        calibrated_raw = PRIOR.CAL.OUT.read_bytes()
        calibrated = json.loads(calibrated_raw)
        if (timing["fit_before_2025"] != archive["prior_score_fit"]
                or sha256(calibrated_raw).hexdigest() != expanded["sources"]["calibration"]
                or any(calibrated["sources"][key] != value for key, value in training_sources.items())):
            raise ValueError("Use the same dated exact-label fit that produced the archived 2025 scores")
        model = SCORE.expansion.fit_label_model(before_2025, "funded_label")
        report = replay.prepare(archive, selected, identifiers, model, since=SCORE.REPLAY.BEFORE_2025, output=TRAINING)
    if report["status"] != "settled":
        report = replay.reconcile(report, selected, selected, receipts=TRAINING_RECEIPTS)
        write_json(TRAINING, report)
    print("Runner-up fitting tape", report["status"], report.get("funding_coverage"), flush=True)
    return report, selected


def actions(report, known):
    if report["status"] != "settled" or STUDY.proof_hash(report["plan"]) != report["plan_sha256"]:
        raise ValueError("Apply the switch only to the fully verified original rank tapes")
    clocks = PRIOR.PARSE(pd.DataFrame(report["plan"]["clocks"]))
    pair_rows = []
    for side, records in report["settled_rank_2"].items():
        manifest = report["plan"]["rank_2"][side]
        if [{key: row[key] for key in replay.FIELDS} for row in records] != manifest:
            raise ValueError("Preserve every preregistered alternative order and price clock")
        ranked = PRIOR.PARSE(pd.DataFrame(records))
        top = known.loc[known.verdict.eq(side) & known.signal_at.isin(clocks.signal_at)].copy()
        for arm in (top, ranked):
            arm["p_long"], arm["p_short"] = arm.p_calibrated_long, arm.p_calibrated_short
        paired = replay.rank.match(top, ranked, side)
        if not paired[replay.CLOCK].equals(clocks[replay.CLOCK]) or not np.isfinite(paired[["net_pct", "top_net_pct"]]).all(axis=None):
            raise ValueError("Each comparison needs both exact side payouts and their original calendar")
        keys = [*replay.FIELDS, "net_pct"]
        control = top.set_index("signal_at").loc[clocks.signal_at].reset_index()
        pair_rows.extend([control[keys].assign(native=True, rival_score=paired.probability.to_numpy()),
                          ranked[keys].assign(native=False, rival_score=control.probability.to_numpy())])
    return pd.concat(pair_rows, ignore_index=True)


def design(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    directed = {f"signed_{key}": rows[key] * sign for key in SIGNED}
    return rows[list(NEUTRAL)].assign(**directed, long_side=rows.verdict.eq("LONG").astype(float),
                                      log_odds=offsets(rows.probability), rank_gap=rows.probability - rows.rival_score,
                                      runner_up=(~rows.native).astype(float),
                                      **{f"state_{state}": rows.market_regime.eq(state).astype(float) for state in SCORE.STATES})


def forecasts(earlier, future):
    x, y = design(earlier), design(future)
    lower, upper = x.quantile(.01), x.quantile(.99)
    weight = weighted_windows(earlier)
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(x.clip(lower, upper, axis=1), sample_weight=weight)
        train, held = (scaler.transform(table.clip(lower, upper, axis=1)) for table in (x, y))
        model = LogisticRegression(C=.08, max_iter=400).fit(train, earlier.net_pct.gt(0.), sample_weight=weight)
        value = Ridge(alpha=40.).fit(train, earlier.net_pct.clip(-20., 20.), sample_weight=weight)
        return future.assign(raw_score=future.probability, probability=model.predict_proba(held)[:, 1], expected=value.predict(held))


def choose(offered):
    keys = ["signal_at", "verdict"]
    leaders = offered.loc[offered.native]
    alternate = offered.loc[~offered.native].join(leaders.set_index(keys)[["probability", "expected"]].add_prefix("top_"),
                                                 on=keys, validate="one_to_one")
    at_floor = alternate.probability.ge(TARGET)
    stronger = at_floor & alternate.probability.gt(alternate.top_probability)
    passing = stronger & alternate.expected.gt(0.) & alternate.expected.gt(alternate.top_expected)
    replacements = alternate.loc[passing, offered.columns]
    swapped = replacements.set_index(keys).index
    keep = ~pd.MultiIndex.from_frame(leaders[keys]).isin(swapped)
    evidence = {"runner_up_offers": len(alternate), "at_55": int(at_floor.sum()), "at_55_and_higher_win_score": int(stronger.sum()),
                "pass_both_score_and_profit_gates": int(passing.sum()),
                "highest_runner_up_win_pct": float(100. * alternate.probability.max()) if len(alternate) else None}
    return {"recalibrated_rank_one": four.top(leaders, ["probability"]),
            "rank_two_switch": four.top(pd.concat([leaders.loc[keep], replacements]), ["probability"])}, evidence


def evaluate(scored):
    outcomes = {}
    for state, market in {"all": scored, **{state: scored.loc[scored.market_regime.eq(state)] for state in SCORE.STATES}}.items():
        arms = {}
        for side, menu in {"all": market, **{side: market.loc[market.verdict.eq(side)] for side in UNIVERSE.SIDE_HEADS}}.items():
            control = four.native_control(menu)
            observed = {}
            candidates, evidence = choose(menu)
            for name, result in candidates.items():
                entries = result.loc[result.probability.ge(TARGET)]
                changed = entries.loc[~entries.native]
                peer = menu.loc[menu.native].set_index(["signal_at", "verdict"]).reindex(pd.MultiIndex.from_frame(changed[["signal_at", "verdict"]]))
                observed[name] = {**four.compare(control, entries, result),
                                  "replacements_in_same_direction": len(changed),
                                  "delta_on_replaced_same_direction_pct": float((changed.net_pct.to_numpy() - peer.net_pct.to_numpy()).sum())}
            arms[side] = {"raw_rank_one_at_55": four.metric(control.loc[control.probability.ge(TARGET)]),
                          "candidate_admission": evidence, "comparisons": observed}
        outcomes[state] = arms
    return outcomes


def run():
    archive, supplemental, identifiers = sources()
    prior, older = training_book(archive, supplemental, identifiers)
    raw = replay.OUT.read_bytes()
    holdout = json.loads(raw)
    if (holdout["sources"]["directional_sha256"] != identifiers["directional_sha256"]
            or any(holdout[key] != prior[key] for key in ("revision", "expanded_revision", *UNIVERSE.COSTS))):
        raise ValueError("The earlier and evaluation runners must use the same paid execution settings")
    later = replay.rescore.sealed_prices(archive).loc[lambda rows: rows.calendar.isin(PRIOR.CALENDARS[1:])]
    selected = pd.concat([actions(prior, older), actions(holdout, later)], ignore_index=True)
    featured = STUDY.FRESH.score_features(selected, selected.iloc[:0][PRIOR.TOP.CLOCK], since=SCORE.REPLAY.BEFORE_2025)
    unchanged = featured.set_index(IDENTITY)["net_pct"].sort_index()
    if not unchanged.equals(selected.set_index(IDENTITY)["net_pct"].sort_index()):
        raise ValueError("All switch actions must retain their exact original traded outcomes and timestamps")
    boundary = SCORE.REPLAY.BEFORE_2026
    earlier = featured.loc[featured.calendar.eq("prior_2025")]
    future = featured.loc[~featured.calendar.eq("prior_2025")]
    fit = SCORE.fit_receipt(earlier, boundary)
    if set(future.calendar) != set(PRIOR.CALENDARS[1:]) or future.signal_at.lt(boundary).any():
        raise ValueError("Use only the unchanged separate 2026 comparisons after training")
    scores = forecasts(earlier, future)
    results = {name: evaluate(rows) for name, rows in scores.groupby("calendar")}
    passes = {side: [state for state in SCORE.STATES if all(
        (rule := book[state][side]["comparisons"]["rank_two_switch"])["passes_with_same_count_improvement"]
        and rule["replacements_in_same_direction"] > 0 and rule["delta_on_replaced_same_direction_pct"] > 0
        for book in results.values())] for side in ("all", *UNIVERSE.SIDE_HEADS)}
    write_json(OUT, {**{key: holdout[key] for key in ("revision", "expanded_revision", *UNIVERSE.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "heldout_source_sha256": sha256(raw).hexdigest(),
                     "prior_source_sha256": sha256(TRAINING.read_bytes()).hexdigest(), "fit": fit,
                     "passes_both_calendars_by_regime": passes, "heldout_results": results,
                     "protocol": ("Fit win probabilities and capped expected payouts on the 2025 two-rank candidates only. "
                                  "On the 2026 tapes switch to the runner-up in the same direction only when its expected net "
                                  "payout is positive and beats the leader, and its win score is both higher and at least 55%. "
                                  "Compare the original and recalibrated leaders at identical clock and cost constraints.")})
    print("Runner-up switch passes", passes, flush=True)


if __name__ == "__main__":
    run()
