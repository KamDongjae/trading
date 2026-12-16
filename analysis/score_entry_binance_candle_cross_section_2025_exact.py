"""Check the 2024-fit contract rankings on causal 2025 clocks with exact funded receipts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_direction as cross
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, RECORD = cross.REF, cross.STUDY, cross.RECORD
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_2025_exact")
RECEIPTS = OUT.parent / ".cache/binance_cross_section_2025_exact_receipts.json"
ANNUAL = "exact_2025"
CUTS = tuple(cut for cut in cross.FLOORS if cut >= TARGET)


def calendar(states):
    clocks = states.loc[cross.VALIDATION:REF.START, "market_state"].rename("market_regime").dropna().rename_axis("signal_at").reset_index()
    clocks = clocks.loc[clocks.signal_at.dt.hour.mod(4).eq(0)].assign(timestamp=lambda rows: rows.signal_at + STUDY.ROTATION.ENTRY,
        block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time, cohort=ANNUAL)
    clocks = clocks.assign(complete_at=clocks.timestamp + STUDY.ROTATION.HOLD)
    return clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START), [*REF.CLOCK, "cohort"]]


def reproduce(plan, choices, control):
    for side, claims in control["plan"].items():
        reference = REF.PARSE(pd.DataFrame(claims["wide"], columns=cross.FIELDS))
        prior = reference.loc[reference.signal_at.isin(plan.signal_at)].reset_index(drop=True)
        rows = choices[side].loc[choices[side].signal_at.isin(plan.signal_at)].sort_values("signal_at").reset_index(drop=True)
        amounts = ["probability", "price_up_probability", "price_down_probability"]
        ids = [*REF.CLOCK, "cohort", "contract", "ticker", "verdict"]
        if not rows[ids].equals(prior[ids]) or not np.allclose(rows[amounts], prior[amounts], atol=1.e-10, rtol=0.):
            raise ValueError("Reproduce the previously sealed 2026 candidate ranks using the same 2024 fit")


def original_fit(book, previous, states):
    _, baseline, registered = REF.registered_models()
    reserved, original = REF.verified_plan(book, registered, baseline)
    panel, _ = cross.dense.closed_features(original.iloc[[-1]], label_from=cross.START, label_before=cross.VALIDATION,
                                           supplemental=cross.measurements, include_price_ratio=True)
    early = cross.design(panel, states)
    parent = previous["training"]
    if len(early) != parent["rows_2024"] or early.complete_at.max().isoformat() != parent["latest_fit_exit_kst"]:
        raise ValueError("Use the original 2024 candidate training population and cutoff")
    print("Training the original 2024 cross-section on", len(early), "contract windows", flush=True)
    return reserved, cross.fit(early), {"rows_2024": len(early), "latest_fit_exit_kst": early.complete_at.max().isoformat()}


def prepare(book, previous, observed):
    states = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    reserved, fitted, fit_note = original_fit(book, previous, states)
    annual = calendar(states)
    check = reserved.drop_duplicates(["block_start", "market_regime"])
    joint = pd.concat([annual, check], ignore_index=True)
    print("Screening", len(annual), "2025 clocks with", len(check), "frozen later clocks for model verification", flush=True)
    features = STUDY.FRESH.score_features(joint.iloc[:0].assign(contract=""), joint[REF.CLOCK], since=cross.VALIDATION,
                                         supplemental=cross.measurements)
    tape = cross.design(features, states).drop(columns="cohort").merge(joint[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    offers = cross.offer(fitted, tape)
    reproduce(check, offers, previous)
    plans = {side: RECORD(rows.loc[rows.cohort.eq(ANNUAL)].sort_values("signal_at"), cross.FIELDS) for side, rows in offers.items()}
    return {"plan": plans, "seal_sha256": STUDY.proof_hash(plans), "reserved_clocks": RECORD(annual, [*REF.CLOCK, "cohort"]),
            "training": {**fit_note, "checked_later_2026_clocks": len(check), "available_2025_clock_count": len(annual),
                         "screened_2025_contract_clocks": int(tape.cohort.eq(ANNUAL).sum())}}


def check_plan(report):
    saved = report["plan"]
    if STUDY.proof_hash(saved) != report["seal_sha256"]:
        raise ValueError("Exact funding must use the frozen 2025 nominations")
    clocks = REF.PARSE(pd.DataFrame(report["reserved_clocks"]))
    if (not clocks.signal_at.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or not clocks.signal_at.ge(cross.VALIDATION).all() or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or not (clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all()):
        raise ValueError("The 2025 holding windows must be distinct and finish before 2026")
    symbols = {row["coin"]: contract for contract, row in json.loads(REF.CATALOG.read_bytes()).items()}
    recognized = pd.MultiIndex.from_frame(clocks[[*REF.CLOCK, "cohort"]])
    choices = {side: REF.PARSE(pd.DataFrame(rows, columns=cross.FIELDS)) for side, rows in saved.items()}
    for side, rows in choices.items():
        direction = np.where(rows.price_up_probability.ge(rows.price_down_probability), "LONG", "SHORT")
        if (not rows.signal_at.is_unique or not rows.ticker.map(symbols).eq(rows.contract).all()
                or not rows.verdict.eq(side).all() or not rows.verdict.eq(direction).all()
                or not rows.probability.between(0., 1.).all()
                or not pd.MultiIndex.from_frame(rows[[*REF.CLOCK, "cohort"]]).isin(recognized).all()):
            raise ValueError("Use one causal USD-M candidate per clock and side with aligned price and score directions")
    return choices


def evaluate(offers, side, cut):
    entries = offers.loc[offers.probability.ge(cut)]
    net = f"{side.lower()}_net_pct"
    paid = entries.dropna(subset=[net, "price_sign"])
    result, omits, stable = cross.stable_paid(paid, net)
    best = paid[net].idxmax() if len(paid) else None
    contract = paid.groupby("contract")[net].sum().idxmax() if len(paid) else None
    except_best = observed_target(paid.loc[paid.index != best, net])
    except_contract = observed_target(paid.loc[paid.contract.ne(contract), net])
    return {"offered": len(entries), "funded": result, "direction_hits": int(paid.price_sign.eq(1 if side == "LONG" else -1).sum()),
            "month_omissions": omits, "without_best_trade": except_best, "without_best_contract": except_contract,
            "passes": bool(len(paid) == len(entries) and stable and except_best["meets_55_and_positive_net_in_this_sample"]
                           and except_contract["meets_55_and_positive_net_in_this_sample"])}


def evaluate_calendars(choices, prices):
    result = {}
    for side, rows in choices.items():
        paid = rows.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
        result[side] = {state: {f"{cut:.3f}": evaluate(group, side, cut) for cut in CUTS}
                        for state in ("all", *STATES) for group in [paid if state == "all" else paid.loc[paid.market_regime.eq(state)]]}
    return result


def transfer(earlier, later):
    report = {}
    for side, groups in earlier.items():
        for state in STATES:
            candidates = [cut for cut, result in groups[state].items() if result["passes"]]
            if candidates:
                floor = max(candidates, key=lambda cut: groups[state][cut]["funded"]["n"])
                confirm = later[side][state][floor]
                report[f"{side}/{state}"] = {"cutoff": float(floor), "earlier": groups[state][floor], "later": confirm,
                                              "independent_passes": confirm["passes"]}
    return report


def settle(report, previous, referenced):
    choices = check_plan(report)
    needed = {side: rows.loc[rows.probability.ge(TARGET)] for side, rows in choices.items()}
    exact, coverage, new = cross.depth.price_plans(report, needed, [], all_choices=True, cache=RECEIPTS)
    latest = {side: REF.PARSE(pd.DataFrame(arms["wide"], columns=cross.FIELDS)) for side, arms in previous["plan"].items()}
    earlier = evaluate_calendars(choices, exact)
    later_quotes = cross.depth.leaders.receipt_rows([*(row for source in referenced for row in source["new_exact_receipts"]),
                                                     *previous["new_exact_receipts"]])
    later = evaluate_calendars({side: rows.loc[rows.cohort.eq(REF.SEPARATE)] for side, rows in latest.items()}, later_quotes)
    for side, states in later.items():
        archived = previous["by_calendar"][REF.SEPARATE][side]["all"]["at_55"]["funded"]
        replay = states["all"][f"{TARGET:.3f}"]["funded"]
        if replay["n"] != archived["n"] or replay["wins"] != archived["wins"] or not np.isclose(replay["sum_net_pct"], archived["sum_net_pct"]):
            raise ValueError("The later independent baseline must reproduce its original settled four-hour results")
        print(side, "2025", earlier[side]["all"][f"{TARGET:.3f}"]["funded"], "2026", replay, flush=True)
    return {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "settled", "funding_coverage": coverage,
            "new_exact_receipts": new, "exact_2025": earlier, "independent_2026": later, "transferred_rules": transfer(earlier, later)}


def main():
    files = {"cross_section_sha256": cross.OUT, "reference_quotes_sha256": REF.OUT, "frozen_leaders_sha256": cross.depth.leaders.OUT}
    blobs = {key: path.read_bytes() for key, path in files.items()}
    hashes = {key: sha256(blob).hexdigest() for key, blob in blobs.items()}
    prior, quotes, leaders = map(json.loads, blobs.values())
    costs = ("revision", "expanded_revision", *REF.COST)
    if (any(source.get("status") != "settled" for source in (prior, quotes, leaders))
            or any(prior["sources"].get(key) != hashes[key] for key in ("reference_quotes_sha256", "frozen_leaders_sha256"))
            or any(prior[key] != quotes[key] or prior[key] != leaders[key] for key in costs)
            or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]):
        raise ValueError("Preserve the frozen prior nominations, original exchange costs and verification receipts")
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        observed = kst_now()
        plan = prepare(quotes, prior, observed)
        report = {**{key: prior[key] for key in costs}, **plan, "status": "sealed_before_pricing", "sources": hashes,
                  "observed_at_kst": observed.isoformat(),
                  "scope": "Reproduce the 2024 fit on the full liquid 2025 universe using closed candles only for selection. Seal nominees before "
                           "checking individual four-hour minute fills and funding, with the existing costs and delay. Rank each side separately. "
                           "Require 55% net wins and positive aggregate returns even after omitting each month and the strongest trade or contract. "
                           "Use 2025 exact observations to nominate candidate floors and confirm on the earlier published 2026 replay. "
                           "The 2026 replay was already inspected in other studies and is a historical replication, not a prospective trial."}
        write_json(OUT, report)
    if report["sources"] != hashes or any(report[key] != prior[key] for key in costs):
        raise ValueError("Keep the original source digests and cost model for the 2025 settlement")
    if report["status"] != "settled":
        write_json(OUT, settle(report, prior, (quotes, leaders)))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
