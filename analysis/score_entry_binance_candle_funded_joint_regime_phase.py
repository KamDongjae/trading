"""Compare transitions and established regimes on the same funded Binance direction pairs."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
import score_entry_binance_candle_funded_regime_transition_direction as transition
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
SHADOW, CONTEXT = exclusive.shadow, exclusive.experiment.context
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_regime_phase")
TIME_FIELDS = ("breadth_bias", "market_change_4h", "market_change_1h", "breadth_change_4h", "regime_changes_4h",
               "recent_change", "established", *(f"previous_{state}" for state in SCORE.STATES))
EXTRA = ("log_regime_age", "matching_regime_history", *TIME_FIELDS)
CONTEXT_FIELDS = [*EXTRA, "btc_r4", "btc_r24", "long_probability", "short_probability", "score_gap", "same_contract",
                  *(f"regime_{state}" for state in SCORE.STATES)]
METHODS = ("exclusive", "full_with_phase", "context_with_phase")
CUTS = (0., .75)


def phase_inputs(book, market):
    state = market.market_state
    contiguous = state.index.to_series().diff().eq(pd.Timedelta(hours=1)) & state.notna() & state.shift().notna()
    breaks = (~contiguous | state.ne(state.shift())).cumsum()
    log_age = np.log1p(state.groupby(breaks).cumcount() + 1)
    values = market[[*TIME_FIELDS, "regime_phase", "market_state"]].join(log_age.rename("log_regime_age"))
    rows = book.join(values, on="signal_at", validate="many_to_one")
    matches = rows.market_regime.eq(rows.market_state)
    rows[list(EXTRA)] = rows.assign(matching_regime_history=matches.astype(float))[list(EXTRA)].where(matches, 0.)
    return rows.assign(phase=rows.regime_phase.where(matches).fillna("unknown_age"))


def baseline_report(scored):
    phases = ("first_four_hours", "established", "unknown_age")
    scopes = {"all": scored, **{name: scored.loc[scored.market_regime.eq(name)] for name in SCORE.STATES},
              **{name: scored.loc[scored.phase.eq(name)] for name in phases}}
    return {key: {method: {f"{cut:.2f}": exclusive.compare(rows, method, cut) for cut in CUTS}
                  for method in (BASE, *METHODS)} for key, rows in scopes.items()}


def run():
    directional_raw, rare_raw = (path.read_bytes() for path in (PRIOR.OUT, CONTEXT.rare.OUT))
    source, extended = map(json.loads, (directional_raw, rare_raw))
    parent = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Keep exact frozen paired probabilities as the time-context control")
    meta = parent["metadata"]
    if (meta["directional_source_sha256"] != sha256(directional_raw).hexdigest() or meta["replay_sha256"] != sha256(rare_raw).hexdigest()
            or any(report["status"] != "settled" or any(meta[key] != report[key] for key in SHADOW.universe.COSTS)
                   for report in (source, extended))):
        raise ValueError("The earlier models and later quotes must have the same hours and costs")
    book = CHOICE.pair(CHOICE.rescore.inputs(CONTEXT.observations(source, extended)))
    observed = pd.Timestamp(source["observed_at_kst"])
    market = transition.market_history(observed)
    rows = phase_inputs(book, market)
    earlier, held = (rows.loc[rows.calendar.eq("prior_2025")], rows.loc[~rows.calendar.eq("prior_2025")])
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if fit != meta["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Phase evidence must keep the full original training and two independent observation tapes")
    base, label_counts = exclusive.learn(earlier, cutoff)
    full, _ = exclusive.learn(earlier, cutoff, fields=[*CHOICE.INPUTS, *EXTRA])
    context, _ = exclusive.learn(earlier, cutoff, fields=CONTEXT_FIELDS)
    variants = {**exclusive.predict(base, held), "full_with_phase": exclusive.predict(full, held)["exclusive"],
                "context_with_phase": exclusive.predict(context, held)["exclusive"]}
    fixed = CHOICE.forecast(parent["model"], held)
    scored = exclusive.remap(fixed, variants)
    results = {name: baseline_report(group) for name, group in scored.groupby("calendar")}
    repeated = {state: [f"{method}/{cut:.2f}" for method in METHODS[1:] for cut in CUTS if all(
        report[state][method][f"{cut:.2f}"]["passes_with_same_count_improvement"]
        and report[state][method][f"{cut:.2f}"]["on_original_same_clocks"]["net_delta_pct"] > 0.
        for report in results.values())] for state in SCORE.STATES}
    coverage = {name: {"clocks": len(group), "same_recorded_regime": int(group.matching_regime_history.sum()),
                       "phases": group.phase.value_counts().to_dict()} for name, group in rows.groupby("calendar")}
    inputs = {"directional_sha256": meta["directional_source_sha256"], "rare_sha256": meta["replay_sha256"]}
    timeline = market.loc[market.index.isin(rows.signal_at), ["market_state", "regime_phase", *TIME_FIELDS]].reset_index()
    inputs["closed_regime_inputs_sha256"] = sha256(timeline.to_json(date_format="iso", orient="records").encode()).hexdigest()
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "sources": inputs,
                     "fit": {**fit, **label_counts}, "phase_coverage": coverage, "phase_features": list(EXTRA),
                     "heldout_results": results, "passes_both_calendars_by_regime": repeated,
                     "protocol": ("Use only closed-hour breadth, state changes and elapsed time in the current regime. "
                                  "When the reconstructed state disagrees with the paid book, neutralize the added inputs and preserve "
                                  "the original state and outcome. Train on 2025 pairs and keep both archived 2026 quote sets separate. "
                                  "Compare the original direction model with full and context-only variations while preserving identical "
                                  "any-win and both-win probabilities, candidate menus, fill times and four-hour costs.")})
    print("Joint phase coverage", coverage, "passes by regime", repeated, flush=True)


if __name__ == "__main__":
    run()
