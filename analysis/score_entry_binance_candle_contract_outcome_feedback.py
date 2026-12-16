"""Test whether an asset's earlier price and cost errors persist in later Binance signals."""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_cost_headroom as cash
import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_vintage_rank_transfer as vintage
from score_entry_binance_candle_major_market_direction import validate_veto
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, observed_target
from simulation_review import write_json


BASE, STUDY, REF = confidence.BASE, confidence.STUDY, confidence.REF
REPLAY, ARCHIVE = confidence.replay, confidence.ARCHIVE
OUTPUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_contract_outcome_feedback")
CONTEXT = ["contract", "market_regime"]
SIDES = ("LONG", "SHORT")
STAGES = ("price_up", *SIDES)
LOOKBACK, HALF = pd.Timedelta(days=180), pd.Timedelta(days=90)
SHRINKAGE = 24.
BASELINE = "pooled_calibration"
MODELS = (BASELINE, "contract_price", "contract_cost", "contract_price_and_cost", "repeated_contract_effect")


def source_bank(offered):
    archives, sources = vintage.source_books()
    history = vintage.historical_rows(archives)
    exact = cash.cash_breakdown(history.loc[history.exact])
    fields = ["complete_at", "market_regime", "price_sign", "long_net_pct", "short_net_pct", "long_funding_pct"]
    if exact.groupby(REF.KEYS)[fields].nunique().gt(1).any(axis=None):
        raise ValueError("A repeated contract and clock must have the same direction and two exact cash outcomes")
    source = exact.drop_duplicates(REF.KEYS)
    reserved = offered[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    external = vintage.REF.TOP.balanced.without_overlap(source, reserved).sort_values("available_at")
    stages = [external.loc[external.price_sign.ne(0.)].assign(stage="price_up", hit=lambda rows: rows.price_sign.gt(0.))]
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        rows = external.loc[external.price_sign.eq(sign)]
        stages.append(rows.assign(stage=side, hit=rows[f"{side.lower()}_net_pct"].gt(0.)))
    excluded = len(source) - len(external)
    return pd.concat(stages).sort_values("available_at"), sources, {
        "distinct_exact_contract_clocks": len(source), "removed_overlapping_contract_clocks": excluded,
        "remaining_contract_clocks": len(external), "remaining_contracts": int(external.contract.nunique())}


def cumulative_counts(rows):
    return rows.available_at.to_numpy(), np.r_[0, rows.hit.to_numpy(dtype=int).cumsum()]


def count_in_window(series, first, last):
    if series is None:
        return 0, 0
    dates, total = series
    left, right = dates.searchsorted([first, last], side="left")
    return int(right - left), int(total[right] - total[left])


def peer_adjustment(totals, contract, state, first, last):
    global_counts, by_contract, by_state, cells = totals
    global_n, global_hits = count_in_window(global_counts, first, last)
    contract_n, contract_hits = count_in_window(by_contract.get(contract), first, last)
    state_n, state_hits = count_in_window(by_state.get(state), first, last)
    own_n, own_hits = count_in_window(cells.get((contract, state)), first, last)
    all_other = (global_hits - contract_hits + 1.) / (global_n - contract_n + 2.)
    regime_other = (state_hits - own_hits + SHRINKAGE * all_other) / (state_n - own_n + SHRINKAGE)
    same_contract = (own_hits + SHRINKAGE * regime_other) / (own_n + SHRINKAGE)
    return float(logit(same_contract) - logit(regime_other)), own_n


def feedback(offers, bank):
    features, chronology = [], []
    available = bank.available_at.to_numpy()
    indexes = {}
    for stage, observations in bank.groupby("stage"):
        indexes[stage] = (cumulative_counts(observations),
            *({key: cumulative_counts(rows) for key, rows in observations.groupby(fields)}
              for fields in ("contract", "market_regime", CONTEXT)))
    for block, rows in offers.groupby(offers.signal_at.dt.floor("6h"), sort=True):
        start, middle, end = ((block - span).to_datetime64() for span in (LOOKBACK, HALF, pd.Timedelta(0)))
        first_idx, last_idx = available.searchsorted([start, end], side="left")
        marks = {}
        for stage in STAGES:
            totals = indexes.get(stage, (None, {}, {}, {}))
            adjustments, support, repeated = [], [], []
            for contract, state in rows[CONTEXT].itertuples(index=False, name=None):
                adjustment, count = peer_adjustment(totals, contract, state, start, end)
                left, _ = peer_adjustment(totals, contract, state, start, middle)
                right, _ = peer_adjustment(totals, contract, state, middle, end)
                adjustments.append(adjustment)
                support.append(count)
                repeated.append(adjustment if left * right > 0. and adjustment * left > 0. else 0.)
            marks.update({f"{stage}_offset": adjustments, f"{stage}_count": support, f"{stage}_repeated": repeated})
        features.append(rows.assign(**marks))
        if first_idx < last_idx:
            chronology.append({"review_at_kst": block.isoformat(), "latest_receipt_kst": bank.available_at.iat[last_idx - 1].isoformat()})
    return pd.concat(features).sort_index(), chronology


def predictions(known, held):
    fitted = confidence.fit(known)
    baseline = confidence.rate(held, fitted)["fixed_slope"]
    costs = confidence.conditional_costs(held, fitted[1])
    versions = {"registered": held, BASELINE: baseline}
    for method, direction, cost, suffix in ((MODELS[1], True, False, "offset"), (MODELS[2], False, True, "offset"),
                                            (MODELS[3], True, True, "offset"), (MODELS[4], True, True, "repeated")):
        p = expit(logit(baseline.original_up_nonflat) + direction * held[f"price_up_{suffix}"])
        up = (1. - held.original_flat) * p
        down = (1. - held.original_flat) * (1. - p)
        long = up.ge(down)
        clear_long = expit(logit(costs["LONG"]) + cost * held[f"LONG_{suffix}"])
        clear_short = expit(logit(costs["SHORT"]) + cost * held[f"SHORT_{suffix}"])
        versions[method] = held.assign(original_up_nonflat=p, price_up_probability=up, price_down_probability=down,
            verdict=np.where(long, "LONG", "SHORT"), probability=(up * clear_long).where(long, down * clear_short),
            net_pct=held.long_net_pct.where(long, held.short_net_pct), direction_hit=held.price_sign.eq(np.where(long, 1, -1)))
    for rows in versions.values():
        strength = rows.price_up_probability - rows.price_down_probability
        if (not rows.verdict.eq(np.where(strength.ge(0.), "LONG", "SHORT")).all()
                or not rows.probability.le(rows[["price_up_probability", "price_down_probability"]].max(axis=1) + 1.e-10).all()):
            raise ValueError("Revised entry scores must retain the corresponding physical direction")
    return versions


def veto_frames(forecasts):
    fixed = forecasts["registered"]
    long = fixed.verdict.eq("LONG")
    direction = fixed.price_up_repeated.where(long, -fixed.price_up_repeated)
    cost = fixed.LONG_repeated.where(long, fixed.SHORT_repeated)
    vetoes = {"earlier_direction_losses": direction.lt(-.10), "earlier_cost_losses": cost.lt(-.10),
              "earlier_direction_and_cost_losses": direction.lt(-.10) & cost.lt(-.10)}
    return {name: fixed.assign(probability=fixed.probability.where(~veto, 0.), veto=veto) for name, veto in vetoes.items()}


def compare(rows, forecasts):
    baseline = forecasts[BASELINE].loc[rows.index]
    results = {name: confidence.summarize(scored.loc[rows.index], baseline, rows, baseline_name=BASELINE)
               for name, scored in forecasts.items()}
    for item in results.values():
        matched = item[f"matched_at_55_vs_{BASELINE}"]
        matched["passes"] = bool(matched["passes"] and matched["price_hit_difference"] >= 0)
    return results


def contract_confirmation(known, held):
    earlier = REPLAY.entries(known)
    future = REPLAY.entries(held)
    calendars = tuple(sorted(held.cohort.unique()))
    sufficient, nominated, confirmed = 0, [], []
    counts = earlier.groupby(["contract", "verdict"]).size()
    for (contract, side), rows in earlier.groupby(["contract", "verdict"]):
        if len(rows) < MIN_CALIBRATION:
            continue
        sufficient += 1
        if not cash.frontier.robust_at_cost(rows):
            continue
        later = future.loc[future.contract.eq(contract) & future.verdict.eq(side)]
        tests = {calendar: later.loc[later.cohort.eq(calendar)] for calendar in calendars}
        result = {"contract": contract, "verdict": side, "prior_at_55": observed_target(rows.net_pct),
                  "independent": {name: observed_target(test.net_pct) for name, test in tests.items()},
                  "passes_all_calendars": all(cash.frontier.robust_at_cost(test) for test in tests.values())}
        nominated.append(result)
        if result["passes_all_calendars"]:
            confirmed.append({"contract": contract, "verdict": side})
    return {"prior_contract_directions_at_55": len(counts), "max_prior_positions_per_contract_direction": int(counts.max()) if len(counts) else 0,
            "with_minimum_positions": sufficient, "nominated_from_prior": nominated, "confirmed": confirmed}


def main():
    known, sources = confidence.training_book()
    held, terms, _ = REPLAY.source_rows()
    held = held.loc[held.signal_at.ge(REF.START)].copy()
    if any(terms[key] != value for key, value in vintage.TERMS.items()) or set(held.signal_at.dt.year) != {2026}:
        raise ValueError("A feedback record must use the same four-hour timed exit, entry and verified costs")
    offered = pd.concat([known, held], ignore_index=True)
    bank, external_sources, coverage = source_bank(offered)
    rows, chronology = feedback(offered, bank)
    prior, validation = (rows.loc[rows.signal_at.lt(REF.START)], rows.loc[rows.signal_at.ge(REF.START)])
    models, historical, fits = confidence.walk_2025_fit(prior, validation, predictions)
    scopes = {"all": validation, **dict(tuple(validation.groupby("cohort"))),
              **{f"regime/{state}": validation.loc[validation.market_regime.eq(state)] for state in confidence.REGIMES},
              "with_price_history": validation.loc[validation.price_up_count.gt(0)],
              "without_price_history": validation.loc[validation.price_up_count.eq(0)]}
    outcomes = {name: compare(group, models) for name, group in scopes.items()}
    state_books = {state: {calendar: compare(group, models) for calendar, group in rows.groupby("cohort")}
                   for state, rows in validation.groupby("market_regime")}
    repeated = {name: [state for state, books in state_books.items() if len(books) >= 2
                       and all(result[name][f"matched_at_55_vs_{BASELINE}"]["passes"] for result in books.values())]
                for name in MODELS[1:]}
    frames = {name: REPLAY.admission_frames(historical[BASELINE] if name in MODELS else historical["registered"], scored.assign(
                  cohort=np.where(scored.signal_at.lt(REF.START), "prior_2025_walk", "held_2026")))
              for name, scored in {**historical, **veto_frames(historical)}.items() if name != "registered"}
    evidence = {"coverage": {**coverage, "trained_candidates": len(prior), "tested_candidates": len(validation),
                             "held_with_price_history": int(validation.price_up_count.gt(0).sum()),
                             "held_with_repeated_price_offset": int(validation.price_up_repeated.ne(0.).sum())},
        "fit_timing": fits, "contract_feedback_chronology": chronology,
        "independent": outcomes, "by_calendar_and_regime": state_books, "passes_across_2026_calendars": repeated,
        "contract_confirmation": contract_confirmation(prior, validation),
        "registered_direction_veto": validate_veto(models, historical, build_vetoes=veto_frames),
        "adaptive_six_hours": ARCHIVE.observe(frames, "held_2026", cross_calendar=False)}
    official = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "lookback_days": LOOKBACK.days, "half_window_days": HALF.days, "prior_weight": SHRINKAGE,
        "sources": {**external_sources, **sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in official}},
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Use verified earlier funded contract clocks outside every input study holding interval. In each six-hour block, compare the same "
            "contract with other contracts in the recorded market state, separately for price direction and covering actual execution costs "
            "given the right direction. Shrink each update toward the other-contract rate. One variant requires the relative effect to agree "
            "in both preceding 90-day periods. Freeze the base fit before 2026 and allow only chronologically settled external feedback. The "
            "comparison retains identical contracts, entry prices, timed exits and fees. Preserve the registered score and side for veto tests. "
            "A separate short list freezes the contract, direction and registered 55-point floor before 2026 and checks every archived 2026 calendar.")})
    print(evidence["coverage"], flush=True)
    for name, result in outcomes["all"].items():
        a = result["admitted_at_55"]
        print(name, result["actual_direction_hits"], result["nominees"], a["n"], a["wins"], round(a["sum_net_pct"], 3), flush=True)
    print("Six-hour positions", evidence["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
