"""Test alternative Binance contracts on frozen surge and crash entry clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_cross_section_extreme_2026 as extreme
import score_entry_binance_candle_direction_confidence as confidence
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


ARCHIVE, REPLAY, BASE = confidence.ARCHIVE, confidence.replay, confidence.BASE
REF, STUDY, cross = registration.REF, registration.STUDY, registration.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_extreme_candidate_depth")
CACHE = OUT.parent / ".cache/binance_extreme_candidate_depth_receipts.json"
STATES = extreme.STATES
MODES = ("registered", "second_at_55", "price_first_at_55", "price_first_at_52_5")
FIELDS = [*cross.FIELDS, "side_rank", "chosen_price_probability"]


def sources():
    archived, model, _, terms = ARCHIVE.rank.source_reports()
    held, _, direct_terms, _ = ARCHIVE.sources()
    tail_file, direct_file = extreme.OUT.read_bytes(), REF.OUT.read_bytes()
    tail, direct = map(json.loads, (tail_file, direct_file))
    if (terms != direct_terms or tail["status"] != "settled"
            or STUDY.proof_hash({key: tail[key] for key in ("clocks", "plan")}) != tail["seal_sha256"]
            or STUDY.proof_hash(direct["plan"]) != direct["seal_sha256"]
            or model["metadata"]["parent_revision"] != terms["revision"]
            or pd.Timestamp(model["metadata"]["training"]["latest_fit_exit_kst"]) >= pd.Timestamp("2025-01-01")):
        raise ValueError("Reproduce the original price model and 2026 market test boundaries")
    annual = archived[0]
    earlier = pd.concat(BASE.history.check_plan(annual).values(), ignore_index=True)
    tail_nominees = REF.PARSE(pd.DataFrame(tail["plan"][extreme.METHODS[0]])).assign(cohort="earlier_extreme_calendar_2026")
    windows = REF.PARSE(pd.DataFrame(tail["clocks"]))[REF.WINDOW]
    extras = REF.TOP.balanced.without_overlap(held.loc[held.market_regime.isin(STATES)], windows)
    additional = extras.assign(cohort="separate_cross_section_extreme_clocks_2026")
    candidate_book = pd.concat([earlier.loc[earlier.market_regime.isin(STATES)], tail_nominees, additional], ignore_index=True)
    expected = REPLAY.entries(candidate_book).sort_values("signal_at")
    if (not expected.signal_at.is_unique or expected.timestamp.shift(-1).lt(expected.complete_at).any()
            or not expected.market_regime.isin(STATES).all()):
        raise ValueError("Each eligible clock needs one unchanged four-hour position and a distinct market window")
    blocked = pd.concat([windows, REF.PARSE(pd.DataFrame(direct["plan"]["clocks"]))[REF.WINDOW],
                         held[REF.WINDOW]], ignore_index=True).drop_duplicates()
    files = (BASE.history.OUT, extreme.OUT, REF.OUT, ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT, registration.PLAN)
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in files}
    receipt_sources = (*archived, json.loads(ARCHIVE.rank.OUT.read_bytes()), json.loads(ARCHIVE.extension.OUT.read_bytes()))
    carried = ARCHIVE.rank.nomination.receipts.distinct_receipts(*receipt_sources)
    return model, terms, hashes, expected, blocked, carried


def availability(market, blocked, observed):
    regimes = market.loc[REF.START:, "market_state"].loc[lambda groups: groups.isin(STATES)]
    clocks = regimes.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY)
    clocks = clocks.assign(complete_at=clocks.timestamp + STUDY.ROTATION.HOLD)
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    free = REF.TOP.balanced.without_overlap(clocks, blocked)
    return {name: {state: int(rows.market_regime.eq(state).sum()) for state in STATES}
            for name, rows in (("closed_historical_hours", clocks), ("outside_all_score_family_tests", free))}


def nominate(rated, expected, *, include_second=True, include_tilt=False):
    offers = rated.merge(expected[["signal_at", "verdict"]], how="inner", on=["signal_at", "verdict"], validate="many_to_one")
    long = offers.verdict.eq("LONG")
    offers = offers.assign(chosen_price_probability=offers.price_up_probability.where(long, offers.price_down_probability))
    offers = offers.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    offers = offers.assign(side_rank=1 + offers.groupby("signal_at").cumcount())
    fixed = offers.loc[offers.side_rank.eq(1)].sort_values("signal_at")
    base = expected.sort_values("signal_at")
    identity = [*REF.KEYS, "verdict", "market_regime"]
    numeric = ["probability", "price_up_probability", "price_down_probability"]
    if (not fixed[identity].reset_index(drop=True).equals(base[identity].reset_index(drop=True))
            or not np.allclose(fixed[numeric], base[numeric], rtol=0., atol=1.e-10)):
        raise ValueError("The closed-candle reconstruction must reproduce every sealed original entry and score")
    variants = {"registered": fixed}
    if include_second:
        second = offers.loc[offers.side_rank.le(2) & offers.probability.ge(TARGET)]
        variants["second_at_55"] = second.sort_values(["signal_at", "side_rank"], ascending=[True, False]).drop_duplicates("signal_at")
    for name, floor in (("price_first_at_55", TARGET), ("price_first_at_52_5", BASE.FLOOR)):
        variants[name] = cross.strongest_price_direction(offers, floor)
    if include_tilt:
        eligible = offers.loc[offers.probability.ge(TARGET)]
        variants["price_weighted_at_55"] = (eligible.assign(rank_weight=eligible.probability * eligible.chosen_price_probability)
            .sort_values(["signal_at", "rank_weight", "probability", "contract"], ascending=[True, False, False, True])
            .drop_duplicates("signal_at"))
    return variants


def score_calendar(model, expected, market, **options):
    clocks = expected[[*REF.CLOCK, "cohort"]]
    raw = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK],
                                     since=cross.VALIDATION, supplemental=cross.measurements)
    featured = cross.design(raw, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]],
                                                                     on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        rated = cross.rate_candidates(model["raw_models"], featured)
    return nominate(rated, expected, **options)


def prepare(model, expected, blocked, terms, hashes):
    now = kst_now()
    market = STUDY.PAYOFF.funded.market_history(now, start=cross.VALIDATION)
    choices = score_calendar(model, expected, market)
    plan = {arm: cross.RECORD(frame, FIELDS) for arm, frame in choices.items()}
    document = {**terms, "status": "sealed_before_pricing", "observed_at_kst": now.isoformat(), "sources": hashes,
                "availability": availability(market, blocked, now), "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                "scope": ("Use only frozen 2024-trained price and cost models, preserve each original entry clock and side, and change "
                          "only which contract is selected. Compare the second raw-ranked contract and the highest physical-direction "
                          "probability among eligible same-side contracts, with the original 55-point floor and a separate 52.5-point "
                          "diagnostic. Each 2026 comparison is out of training time, but some market clocks were previously studied. "
                          "Price new alternate contracts independently and use each market clock at most once per policy. Lock any "
                          "selected rule using only the 2025 results before reading the 2026 policy metrics.")}
    write_json(OUT, document)
    return document


def validate(report, terms, hashes, expected):
    if (report["sources"] != hashes or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("The frozen contract selections, exact costs and held clocks must not change")
    frames = {name: REF.PARSE(pd.DataFrame(rows)).sort_values("signal_at") for name, rows in report["plan"].items()}
    identity = [*REF.CLOCK, "cohort", "verdict"]
    fixed_columns = [*identity, "contract", "probability"]
    current = frames["registered"]
    if not current[fixed_columns].reset_index(drop=True).equals(expected[fixed_columns].reset_index(drop=True)):
        raise ValueError("The verified price replay has to reprice the original candidate on each baseline clock")
    for name, candidate in frames.items():
        floor = BASE.FLOOR if name == "price_first_at_52_5" else TARGET
        if (not candidate[identity].reset_index(drop=True).equals(current[identity].reset_index(drop=True))
                or not candidate.probability.ge(floor).all()
                or not candidate.verdict.eq(np.where(candidate.price_up_probability.ge(candidate.price_down_probability),
                                                    "LONG", "SHORT")).all()):
            raise ValueError("Each alternative must keep the score, physical direction and matched holding clock coherent")
    return frames


def compare(fixed, candidate):
    changed = candidate.contract.ne(fixed.contract)
    valid = candidate.net_pct.notna() & fixed.net_pct.notna()
    fixed, trial = fixed.loc[valid], candidate.loc[valid]
    result = REPLAY.robust_comparison(fixed, trial)
    directions = int(trial.direction_hit.sum() - fixed.direction_hit.sum())
    return {**result, "positions": len(candidate), "missing_pairs": int((~valid).sum()),
            "contracts_changed": int(changed.sum()), "fixed_physical_hits": int(fixed.direction_hit.sum()),
            "trial_physical_hits": int(trial.direction_hit.sum()),
            "passes": bool(valid.all() and result["passes"] and directions >= 0)}


def price_choices(choices, receipts):
    return {name: ARCHIVE.rank.nomination.settle_choices(rows, receipts).set_index("signal_at", drop=False)
            for name, rows in choices.items()}


def learn(paid, states):
    fixed = paid["registered"]
    prior = fixed.loc[fixed.signal_at.lt(REF.START)]
    regimes = {(state, side): prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)] for state in states for side in cross.SIDES}
    earlier, selected = {}, {}
    for key, rows in regimes.items():
        ctx = "/".join(key)
        checked = {name: compare(rows, frame.loc[rows.index]) for name, frame in paid.items()}
        earlier[ctx] = checked
        passing = {name: result["net_delta_pct_points"] for name, result in checked.items() if result["passes"]}
        selected[key] = max(passing, key=passing.get, default="registered")
    return prior, earlier, selected


def assess(choices, receipts, *, states=STATES, compare_calendars=False):
    paid = price_choices(choices, receipts)
    prior, earlier, selected = learn(paid, states)
    held = paid["registered"].loc[lambda rows: rows.signal_at.ge(REF.START)]
    routed = pd.concat([paid[selected[key]].loc[group.index] for key, group in held.groupby(["market_regime", "verdict"])])
    scopes = {"all": held, **dict(tuple(held.groupby("cohort"))),
              **{f"{state}/{side}": rows for (state, side), rows in held.groupby(["market_regime", "verdict"])}}
    proof = {scope: {name: compare(rows, frame.loc[rows.index]) for name, frame in {**paid, "prior_selected": routed}.items()}
             for scope, rows in scopes.items()}
    result = {"earlier_boundaries": {"n": len(prior), "holdout_n": len(held),
                "latest_2025_receipt_kst": (prior.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat()},
            "earlier_2025": earlier, "rule_by_regime_and_side": {"/".join(key): name for key, name in selected.items()},
            "independent_2026": proof}
    if compare_calendars:
        methods = {**paid, "prior_selected": routed}
        by_context = {"/".join(key): {
            calendar: {name: compare(rows, frame.loc[rows.index]) for name, frame in methods.items()}
            for calendar, rows in part.groupby("cohort")} for key, part in held.groupby(["market_regime", "verdict"])}
        result["independent_by_calendar_and_context"] = by_context
        result["contexts_passing_each_of_multiple_calendars"] = {mode: [key for key, calendars in by_context.items()
            if len(calendars) >= 2 and all(row[mode]["passes"] for row in calendars.values())] for mode in methods}
    return result


def main():
    model, terms, hashes, expected, blocked, carried = sources()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(model, expected, blocked, terms, hashes)
    choices = validate(report, terms, hashes, expected)
    prior = {tuple(row[key] for key in REF.KEYS): row for row in [*carried, *report.get("new_exact_receipts", [])]}
    quotes, coverage, new = cross.depth.price_plans(report, choices, list(prior.values()), all_choices=True, cache=CACHE)
    proof = assess(choices, quotes)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new],
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof)})
    for name, row in proof["independent_2026"]["all"].items():
        trial = row["trial"]
        print(name, "replaced", row["contracts_changed"], "funded", trial["wins"], trial["n"],
              round(row["net_delta_pct_points"], 3), "price hits", row["trial_physical_hits"], row["passes"])


if __name__ == "__main__":
    main()
