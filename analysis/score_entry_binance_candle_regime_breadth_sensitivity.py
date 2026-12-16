"""Test how sensitive Binance market states are to the choice of breadth contracts."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd

import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_funded_breadth_recovery as breadth
from score_entry_binance_candle_major_market_direction import validate_veto
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, STUDY, REF = confidence.BASE, confidence.STUDY, confidence.REF
REPLAY, ARCHIVE = confidence.replay, confidence.ARCHIVE
OUTPUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_regime_breadth_sensitivity")
STATES = confidence.REGIMES
VOTES = tuple(f"regime_vote_{state}" for state in STATES)
MINIMUM_VOTES = tuple(f"minimum_vote_{state}" for state in STATES)
UNIVERSE = tuple(breadth.UNIVERSE)
REMOVED = 2
MIN_PEERS = 18
MINIMUM_PANELS = 96
LOCK_LEVELS = (.60, .80, 1.)
METHODS = ("reported_regime", "breadth_votes", "breadth_votes_and_strength", "minimum_breadth_votes")
BASELINE = METHODS[0]
BOUNDARY_ONLY = "breadth_votes_only_when_state_changes"
MINIMUM_BOUNDARY = "minimum_breadth_votes_only_when_state_changes"
REGISTERED_BOUNDARY = "registered_with_breadth_boundary"
REGISTERED_MINIMUM_BOUNDARY = "registered_with_minimum_breadth_boundary"
HOUR = pd.Timedelta(hours=1)
INPUT_FIELDS = ("bull", "bear", "atr_pct", "move1", "r4")
LEVELS = ("breadth_bias", "atr", "median1", "market_r4")


def breadth_tape(signals, history, *, reader=breadth.hourly):
    # A candle opens one hour before its full value can enter a decision.
    closed = pd.DatetimeIndex(signals - HOUR).sort_values()
    tables = []
    for ticker in UNIVERSE:
        bars = reader(ticker, history).reindex(closed).rename_axis("ts")
        valid = bars.close.notna() & bars.atr_pct.notna()
        tables.append(bars.loc[:, INPUT_FIELDS].assign(price_matches=valid, ticker=ticker).reset_index())
    return pd.concat(tables, ignore_index=True)


def vote_counts(samples, times):
    classify = breadth.rotation.ARCHIVE.market_states
    votes = pd.DataFrame(0, index=times, columns=STATES, dtype=int)
    unsettled = pd.Series(0, index=times, dtype=int)
    for sample in samples:
        supported = sample.groupby("ts").size().reindex(times, fill_value=0).ge(MIN_PEERS)
        labels = classify(sample).market_regime.reindex(times).where(supported)
        counted = pd.get_dummies(labels).reindex(columns=STATES, fill_value=False)
        votes = votes.add(counted.astype(int))
        unsettled += (supported & ~labels.isin(STATES)).astype(int)
    count = votes.sum(axis=1)
    percentages = votes.div(count.replace(0, np.nan), axis=0)
    if not np.allclose(percentages.loc[count.gt(0)].sum(axis=1), 1., rtol=0., atol=1.e-10):
        raise ValueError("Known overlapping baskets must form a unit-weight sensitivity profile")
    return percentages, count, unsettled


def minimum_panels(quoted):
    generator = np.random.default_rng(5273)
    for _ in range(MINIMUM_PANELS):
        priority = {ticker: rank for rank, ticker in enumerate(generator.permutation(UNIVERSE))}
        ordered = quoted.assign(order=quoted.ticker.map(priority)).sort_values(["ts", "order"])
        yield ordered.groupby("ts", sort=False).head(MIN_PEERS)


def subset_votes(tape):
    classify = breadth.rotation.ARCHIVE.market_states
    if tape.duplicated(["ts", "ticker"]).any() or not set(tape.ticker).issubset(UNIVERSE):
        raise ValueError("Breadth needs at most one complete candle per original market contract and hour")
    ts = pd.DatetimeIndex(tape.ts.unique()).sort_values()
    quoted = tape.loc[tape.price_matches]
    quotes = quoted.groupby("ts").size().reindex(ts, fill_value=0)
    full = classify(quoted).reindex(ts).where(quotes.ge(MIN_PEERS))
    deleted = (quoted.loc[~quoted.ticker.isin(omitted)] for omitted in combinations(UNIVERSE, REMOVED))
    percentages, count, unsettled = vote_counts(deleted, ts)
    thin, thin_count, thin_unsettled = vote_counts(minimum_panels(quoted), ts)
    bias = (full.bull - full.bear) / (full.bull + full.bear).replace(0., np.nan)
    return full.assign(breadth_bias=bias.fillna(0.).where(full.market_regime.notna()),
        classified_subsets=count, unresolved_subsets=unsettled, minimum_classified_subsets=thin_count,
        minimum_unresolved_subsets=thin_unsettled, valid_market_peers=quotes).join(
        percentages.set_axis(VOTES, axis=1)).join(thin.set_axis(MINIMUM_VOTES, axis=1)).shift(freq=HOUR)


def with_context(rows, market):
    result = rows.join(market.rename(columns={"market_regime": "reconstructed_regime"}), on="signal_at", validate="many_to_one")
    reconstructed = result.market_regime.eq(result.reconstructed_regime)
    supported = reconstructed & result.classified_subsets.gt(0)
    reference = pd.get_dummies(result.market_regime).reindex(columns=STATES, fill_value=False).set_axis(VOTES, axis=1).astype(float)
    shares = result[list(VOTES)].where(supported, reference)
    stability = shares.mul(reference).sum(axis=1).where(supported)
    thin_supported = reconstructed & result.minimum_classified_subsets.gt(0)
    thin_reference = reference.set_axis(MINIMUM_VOTES, axis=1)
    thin = result[list(MINIMUM_VOTES)].where(thin_supported, thin_reference)
    return result.assign(**shares, subset_support=supported, recorded_state_vote=stability,
                         **thin, minimum_recorded_state_vote=thin.mul(thin_reference).sum(axis=1).where(thin_supported),
                         **result[list(LEVELS)].where(reconstructed, 0.).fillna(0.))


def design(rows, method):
    levels = np.tanh(rows[list(LEVELS)].to_numpy() / [.35, 2., 1.5, 5.])
    known = confidence.direction_design(rows, "learned_slope")
    if method == BASELINE:
        return np.column_stack([known, levels])
    vote_columns = MINIMUM_VOTES if method == METHODS[3] else VOTES
    weighted = np.column_stack([known[:, :1], rows[list(vote_columns)], known[:, -1], levels])
    if method != METHODS[2]:
        return weighted
    uncertainty = 1. - rows.recorded_state_vote.fillna(1.)
    return np.column_stack([weighted, uncertainty, uncertainty * known[:, -1]])


def predict(known, held):
    usable = known.loc[known.price_sign.ne(0.)]
    direction = {name: BASE.regularized_adjustment(usable, usable.price_sign.gt(0.), "original_up_nonflat", True,
                 design_matrix=lambda rows, _: design(rows, name)) for name in METHODS}
    scored = confidence.rate(held, (direction, confidence.fit_costs(usable)), price_design=design)
    boundary = held.recorded_state_vote.lt(1.)
    scored[BOUNDARY_ONLY] = scored[BASELINE].where(~boundary, scored[METHODS[1]])
    scored[REGISTERED_BOUNDARY] = scored["registered"].where(~boundary, scored[METHODS[1]])
    thin_boundary = held.minimum_recorded_state_vote.lt(1.)
    scored[MINIMUM_BOUNDARY] = scored[BASELINE].where(~thin_boundary, scored[METHODS[3]])
    scored[REGISTERED_MINIMUM_BOUNDARY] = scored["registered"].where(~thin_boundary, scored[METHODS[3]])
    for rows in scored.values():
        strength = rows.price_up_probability - rows.price_down_probability
        if not rows.verdict.eq(np.where(strength.ge(0.), "LONG", "SHORT")).all():
            raise ValueError("The directional forecast and published signal must have the same sign")
    return scored


def stability_gates(views):
    fixed = views["registered"]
    gates = {}
    for field in ("recorded_state_vote", "minimum_recorded_state_vote"):
        for level in LOCK_LEVELS:
            veto = fixed[field].lt(level)
            gates[f"{field}/{level:.2f}"] = fixed.assign(probability=fixed.probability.where(~veto, 0.), veto=veto)
    return gates


def compare(rows, forecasts):
    output = {}
    fixed = forecasts[BASELINE].loc[rows.index]
    for name, panel in forecasts.items():
        evidence = confidence.summarize(panel.loc[rows.index], fixed, rows, baseline_name="reported_regime")
        matched = evidence["matched_at_55_vs_reported_regime"]
        matched["passes"] = bool(matched["passes"] and matched["price_hit_difference"] >= 0)
        if name in (REGISTERED_BOUNDARY, REGISTERED_MINIMUM_BOUNDARY):
            control, trial = REPLAY.matched_entries(rows, panel.loc[rows.index], strata=REPLAY.GROUPS)
            raw_comparison = REPLAY.robust_comparison(control, trial)
            price_gain = int(trial.direction_hit.sum() - control.direction_hit.sum())
            evidence["matched_at_55_vs_registered"] = {**raw_comparison, "price_hit_difference": price_gain,
                                                       "passes": bool(raw_comparison["passes"] and price_gain >= 0)}
        output[name] = evidence
    return output


def main():
    from score_entry_binance_candle_major_market_direction import validate_veto

    early, sources = confidence.training_book()
    later, terms, _ = REPLAY.source_rows()
    later = later.loc[later.signal_at.ge(REF.START)].copy()
    if set(later.signal_at.dt.year) != {2026} or early.duplicated(REF.KEYS).any() or later.duplicated(REF.KEYS).any():
        raise ValueError("Keep the distinct earlier fit and the original 2026 priced contract clocks")
    offered = pd.concat([early, later], ignore_index=True)
    history = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    tape = breadth_tape(pd.DatetimeIndex(offered.signal_at.unique()), history)
    market = subset_votes(tape)
    measured = with_context(offered, market)
    earlier = measured.loc[measured.signal_at.lt(REF.START)]
    held = measured.loc[measured.signal_at.ge(REF.START)]
    forecasts, chronological, fits = confidence.walk_2025_fit(earlier, held, predict)
    scopes = {"all": held, **dict(tuple(held.groupby("cohort"))),
              **{f"regime/{state}": held.loc[held.market_regime.eq(state)] for state in STATES},
              "stable_state": held.loc[held.recorded_state_vote.eq(1.)],
              "sensitive_state": held.loc[held.recorded_state_vote.lt(1.)],
              "sensitive_at_minimum_breadth": held.loc[held.minimum_recorded_state_vote.lt(1.)],
              "missing_or_mismatch": held.loc[~held.subset_support]}
    coverage = {name: {"candidate_signals": len(rows), "reconstructed_matches": int(rows.market_regime.eq(rows.reconstructed_regime).sum()),
                       "assessed": int(rows.subset_support.sum()), "sensitive": int(rows.recorded_state_vote.lt(1.).sum()),
                       "changing_majority": int(rows.recorded_state_vote.lt(.5).sum()),
                       "sensitive_at_minimum_breadth": int(rows.minimum_recorded_state_vote.lt(1.).sum()),
                       "changing_majority_at_minimum_breadth": int(rows.minimum_recorded_state_vote.lt(.5).sum())}
                for name, rows in measured.assign(calendar=measured.cohort.where(measured.signal_at.ge(REF.START), "training_2025")).groupby("calendar")}
    outcomes = {name: compare(rows, forecasts) for name, rows in scopes.items()}
    by_calendar_regime = {state: {calendar: compare(rows, forecasts) for calendar, rows in group.groupby("cohort")}
                          for state, group in held.groupby("market_regime")}
    recurring = {}
    for name in (*METHODS[1:], BOUNDARY_ONLY, MINIMUM_BOUNDARY, REGISTERED_BOUNDARY, REGISTERED_MINIMUM_BOUNDARY):
        evidence_key = "matched_at_55_vs_registered" if name in (REGISTERED_BOUNDARY, REGISTERED_MINIMUM_BOUNDARY) else "matched_at_55_vs_reported_regime"
        recurring[name] = [state for state, tables in by_calendar_regime.items() if len(tables) >= 2
                           and all(table[name][evidence_key]["passes"] for table in tables.values())]
    gates = validate_veto(forecasts, chronological, build_vetoes=stability_gates)
    fixed = chronological[BASELINE]
    adaptive = ARCHIVE.observe({name: REPLAY.admission_frames(fixed if name in (*METHODS, BOUNDARY_ONLY, MINIMUM_BOUNDARY) else chronological["registered"],
        rows.assign(cohort=np.where(rows.signal_at.lt(REF.START), "prior_2025_walk", "held_2026")))
        for name, rows in {**chronological, **stability_gates(chronological)}.items() if name != "registered"}, "held_2026", cross_calendar=False)
    input_material = market.reset_index(names="signal_at").to_json(orient="records", date_format="iso", double_precision=15)
    evidence = {"coverage": coverage, "fit_timing": fits, "market_input_sha256": sha256(input_material.encode()).hexdigest(),
                "independent": outcomes, "by_calendar_and_regime": by_calendar_regime, "passes_across_2026_calendars": recurring,
                "registered_direction_veto": gates, "adaptive_six_hours": adaptive}
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in refs}},
        "universe": list(UNIVERSE), "removed_per_subset": REMOVED, "minimum_breadth_contracts": MIN_PEERS, "minimum_breadth_panels": MINIMUM_PANELS,
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Use the original Binance breadth classifier on the same closed-hour candles and on every set obtained by leaving two "
            "market contracts out, then on 96 deterministic panels of the operational minimum 18 contracts. Treat the five vote fractions "
            "as classification sensitivity, not as forecasts of future market states. "
            "Keep the recorded regime for trading and neutralize the added context if a full-basket reconstruction disagrees or no subset "
            "is classifiable. Refit direction only, preserve the original contract and four-hour cost heads, and test independent exact 2026 "
            "settlements. Also test applying the weighted direction only when some subsets would change the recorded state, retaining either "
            "the registered or recalibrated endpoints everywhere else. A separate veto "
            "can qualify from only earlier out-of-time receipts and retains the recorded score and direction.")})
    print("Coverage", coverage, flush=True)
    for name, result in outcomes["all"].items():
        a = result["admitted_at_55"]
        print(name, result["actual_direction_hits"], result["nominees"], a["n"], a["wins"], round(a["sum_net_pct"], 3), flush=True)
    print("Prior stability rules", gates["cuts_frozen_before_2026"], "six-hour entries", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
