"""Test both funded directions on up to four pre-priced Binance candidates."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_four_action_calibration as calibration
import score_entry_binance_candle_funded_rank_two_switch as source
from score_entry_binance_candle_funded_direction_pair_choice import CUTS
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


REPLAY, PRIOR, STUDY, SCORE = source.replay, source.PRIOR, source.STUDY, source.SCORE
OUTPUT = REPLAY.OUT.with_stem("score_entry_binance_candle_funded_rank_depth")
MODES = ("pooled", "regime_and_rank")


def known_contracts(report, original):
    plan = report["plan"]
    if report["status"] != "settled" or STUDY.proof_hash(plan) != report["plan_sha256"]:
        raise ValueError("Use only the funded and sealed rank-two contracts")
    clocks = PRIOR.PARSE(pd.DataFrame(plan["clocks"]))
    if not clocks.signal_at.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("Ranking changes must retain the separate four-hour execution windows")
    parts = []
    for side in PRIOR.SIDES:
        second_paid = report["settled_rank_2"][side]
        if [{key: row[key] for key in REPLAY.FIELDS} for row in second_paid] != plan["rank_2"][side]:
            raise ValueError("The funded runner-up differs from its pre-pricing selection")
        second = PRIOR.PARSE(pd.DataFrame(second_paid)).set_index("signal_at", drop=False)
        first = original.loc[original.verdict.eq(side)].set_index("signal_at", drop=False).loc[clocks.signal_at]
        first, second = (arm.reset_index(drop=True) for arm in (first, second.loc[clocks.signal_at]))
        if (not first[REPLAY.CLOCK].equals(clocks[REPLAY.CLOCK]) or not second[REPLAY.CLOCK].equals(clocks[REPLAY.CLOCK])
                or first.contract.eq(second.contract).any() or not first.probability.ge(second.probability).all()
                or not second.verdict.eq(side).all()):
            raise ValueError("Rank one and rank two must refer to ordered contracts on the same sealed clock")
        parts.extend((first.assign(rank=1), second.assign(rank=2)))
    nominated = pd.concat(parts, ignore_index=True)
    fields = [*calibration.HEADS, *calibration.PAYOFFS, "long_funding_pct"]
    canonical = nominated.drop_duplicates(["signal_at", "contract"])
    matched = nominated.join(canonical.set_index(["signal_at", "contract"])[fields], on=["signal_at", "contract"], rsuffix="_same")
    if (not np.isfinite(matched[fields].to_numpy(dtype=float)).all()
            or not np.allclose(matched[fields], matched[[key + "_same" for key in fields]], rtol=0., atol=1e-10)
            or not np.allclose(nominated.net_pct, nominated.long_net_pct.where(nominated.verdict.eq("LONG"), nominated.short_net_pct),
                               rtol=0., atol=1e-10)
            or nominated[list(calibration.PAYOFFS)].gt(0.).all(axis=1).any()):
        raise ValueError("Repeated contract nominations must have identical frozen scores and exact payouts")
    for side in PRIOR.SIDES:
        ranks = nominated.loc[nominated.verdict.eq(side)].set_index(["signal_at", "contract"])["rank"]
        aligned = ranks.reindex(pd.MultiIndex.from_frame(canonical[["signal_at", "contract"]])).set_axis(canonical.index)
        canonical = canonical.assign(**{side.lower() + "_leader": aligned.eq(1), side.lower() + "_runner": aligned.eq(2)})
    return canonical.assign(primary=canonical.long_leader | canonical.short_leader).reset_index(drop=True)


def design(rows, mode):
    base = calibration.design(rows, "regime_and_leader" if mode == "regime_and_rank" else mode)
    if mode == "regime_and_rank":
        return np.column_stack([base, rows.long_runner, rows.short_runner])
    return base


def top(offers, score):
    return calibration.paid_four.top(offers, [score])


def evaluate(offers, floor):
    raw = calibration.paid_four.native_control(offers)
    leaders = offers.loc[offers.primary]
    ranked = top(offers, "probability")
    primary = top(leaders, "probability")
    booked = top(offers.loc[offers.probability.ge(floor)], "probability")
    restricted = top(leaders.loc[leaders.probability.ge(floor)], "probability")
    wider = calibration.paid_four.compare(raw, booked, ranked)
    narrow = calibration.paid_four.compare(raw, restricted, primary)
    matched = calibration.paid_four.compare(primary, booked, ranked)
    new_contracts = int((~booked.primary).sum())
    return {"rank_one_contracts": narrow, "rank_one_and_two_contracts": wider, "same_count_primary": matched["same_count_native"],
            "net_delta_vs_primary_same_count_pct": matched["net_delta_at_same_count_pct"],
            "runner_only_positions": new_contracts,
            "beats_both_controls": bool(new_contracts and wider["passes_with_same_count_improvement"]
                                         and matched["passes_with_same_count_improvement"])}


def walk(earlier):
    pieces = {mode: [] for mode in MODES}
    for start, offered in earlier.groupby("block_start", sort=True):
        eligible = STUDY.AUDIT.recent(earlier, start)
        if eligible.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(eligible, start)
        for mode in MODES:
            pieces[mode].append(calibration.actions(calibration.forecast(eligible, offered, mode, design_matrix=design)))
    return {mode: pd.concat(frames, ignore_index=True) for mode, frames in pieces.items()}


def learn(past):
    rules = {}
    for state in SCORE.STATES:
        usable = []
        for mode, offered in past.items():
            sample = offered.loc[offered.market_regime.eq(state)]
            for floor in CUTS:
                proof = evaluate(sample, floor)
                if proof["beats_both_controls"]:
                    wide = proof["rank_one_and_two_contracts"]
                    usable.append((min(wide["net_delta_by_month_omission"].values()), wide["paid"]["n"], -floor, mode))
        if usable:
            _, _, negative_floor, mode = max(usable)
            rules[state] = {"mode": mode, "floor": -negative_floor}
    return rules


def opportunity(offers):
    native = calibration.paid_four.native_control(offers)
    raw = native.loc[native.probability.ge(TARGET)].set_index("signal_at")
    primary = offers.loc[offers.primary].groupby("signal_at").net_pct.max().reindex(raw.index)
    expanded = offers.groupby("signal_at").net_pct.max().reindex(raw.index)
    if primary.isna().any() or expanded.isna().any() or expanded.lt(primary).any():
        raise ValueError("Every original trade needs its complete narrow and expanded action sets")
    return {"original_55_positions": len(raw), "original_55_wins": int(raw.net_pct.gt(0.).sum()),
            "rank_one_menu_could_win": int(primary.gt(0.).sum()), "rank_one_and_two_menu_could_win": int(expanded.gt(0.).sum()),
            "only_runner_contract_could_win": int((primary.le(0.) & expanded.gt(0.)).sum())}


def run():
    original, extra, ids = source.sources()
    raw_prior, raw_held = (path.read_bytes() for path in (source.TRAINING, REPLAY.OUT))
    prior_report, held_report = map(json.loads, (raw_prior, raw_held))
    costs = ("revision", "expanded_revision", *source.UNIVERSE.COSTS)
    if (prior_report["sources"] != ids or held_report["sources"]["directional_sha256"] != ids["directional_sha256"]
            or any(original[key] != book[key] for book in (prior_report, held_report) for key in costs)):
        raise ValueError("All ranking tapes must share the same archived scores and exact execution costs")
    earlier = known_contracts(prior_report, source.context.observations(original, extra).loc[lambda t: t.calendar.eq("prior_2025")])
    later = known_contracts(held_report, REPLAY.rescore.sealed_prices(original).loc[lambda t: t.calendar.isin(PRIOR.CALENDARS[1:])])
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if set(later.calendar) != set(PRIOR.CALENDARS[1:]) or later.signal_at.lt(cutoff).any():
        raise ValueError("Both evaluation calendars must follow the frozen rank calibration")
    rules = learn(walk(earlier))
    book = {}
    for calendar, offers in later.groupby("calendar"):
        panels = {mode: calibration.actions(calibration.forecast(earlier, offers, mode, design_matrix=design)) for mode in MODES}
        book[calendar] = {}
        for state in ("all", *SCORE.STATES):
            scopes = {mode: rows if state == "all" else rows.loc[rows.market_regime.eq(state)] for mode, rows in panels.items()}
            evidence = {"same_clock_opportunity_hindsight": opportunity(scopes[MODES[0]]),
                        "fixed_55": {mode: evaluate(rows, TARGET) for mode, rows in scopes.items()}}
            if state in rules:
                rule = rules[state]
                evidence["earlier_rule"] = evaluate(scopes[rule["mode"]], rule["floor"])
            book[calendar][state] = evidence
    passed = [state for state in rules if all(rows[state]["earlier_rule"]["beats_both_controls"] for rows in book.values())]
    write_json(OUTPUT, {**{key: original[key] for key in costs}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                        "sources": {"prior_ranks_sha256": sha256(raw_prior).hexdigest(), "held_ranks_sha256": sha256(raw_held).hexdigest(), **ids},
                        "fit": fit, "rules_from_2025": rules, "by_calendar": book, "passes_both_calendars_by_regime": passed})
    print("Rank depth", "prior rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    run()
