"""Price both leaders on fixed four-hour clocks before evaluating historical contract selection."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_direction_candidate_selection as prior_selection
import score_entry_binance_candle_hourly_price_prior_replay as hourly_replay
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, HOURLY = hourly_replay.reference, hourly_replay.hourly
RAW, STUDY, RECORD = HOURLY.raw, REF.STUDY, REF.STUDY.settlement.records
OUT = REF.OUT.with_stem("score_entry_binance_candle_two_leader_replay")
RECEIPTS = OUT.parent / ".cache/binance_two_leader_replay_receipts.json"
FAMILIES = ("price", "hourly")
SCORES = ("verdict", "probability", "price_up_probability", "price_down_probability", "price_flat_probability", "native")
FIELDS = [*REF.CLOCK, "cohort", "contract", "ticker", "nominated", "long_leader", "short_leader",
          *(f"{label}_{key}" for label in FAMILIES for key in SCORES)]
PAID = hourly_replay.replay.RECEIPT_FIELDS


def prepare(book, training, expanded, baseline, price, clocks, fitted, sources, earlier_rule):
    offered = REF.frozen_leaders(clocks, expanded, baseline)
    ranked = pd.MultiIndex.from_frame(offered[REF.KEYS])
    nominated = pd.MultiIndex.from_frame(RAW.lag.nominate(offered)[REF.KEYS])
    estimates = offered.assign(nominated=ranked.isin(nominated))
    with threadpool_limits(limits=1):
        forecasts = {"price": RAW.forecast(price["model"], offered, HOURLY.CONTROL),
                     "hourly": HOURLY.score(fitted, offered, HOURLY.ADAPTED)}
    for label, forecast in forecasts.items():
        estimates = estimates.join(forecast[list(SCORES)].add_prefix(f"{label}_"), validate="one_to_one")
    estimates = estimates.drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    plan = RECORD(estimates.sort_values(REF.KEYS), FIELDS)
    result = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)},
              "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
              "original_calendar_sha256": book["seal_sha256"], "hourly_fit_sha256": training["frozen_model_sha256"],
              "earlier_rule": earlier_rule, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "scope": "Compare two pre-entry native leaders on the same reserved clocks. Both scores use only pre-2026 fits. "
                       "All leaders on selected clocks receive exact prices and funding. Alternative outcomes describe available "
                       "opportunities after the fact. The 55 floor reports diagnostics; only the earlier rule is a confirmation test."}
    write_json(OUT, result)
    print("Sealed two native leaders on", estimates.signal_at.nunique(), "clocks and", len(estimates), "contract windows", flush=True)
    return result


def verified_plan(report, original, sources):
    if report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("The two scored leaders and training evidence must remain sealed")
    plan = REF.PARSE(pd.DataFrame(report["plan"]))
    counts = plan.groupby("signal_at", sort=True)[["nominated", "long_leader", "short_leader"]].sum()
    fixed = plan.loc[plan.nominated].sort_values("signal_at").reset_index(drop=True)
    original = original.sort_values("signal_at").reset_index(drop=True)
    identity = [*REF.CLOCK, "cohort", "contract", "ticker"]
    if (plan.duplicated(REF.KEYS).any() or not counts.eq(1).all(axis=None) or not fixed[identity].equals(original[identity])
            or not plan[[*REF.CLOCK, "cohort"]].drop_duplicates().sort_values("signal_at").reset_index(drop=True)
                   .equals(original[[*REF.CLOCK, "cohort"]])):
        raise ValueError("Align both native candidates to the original reserved clock and the registered fixed nominee")
    components = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
    pinned = [f"price_{key}" for key in components]
    if not np.allclose(fixed[pinned], original[components], rtol=0., atol=1.e-9) or not fixed.price_verdict.eq(original.verdict).all():
        raise ValueError("Reproduce the original raw-price forecast before evaluating its new contract choice")
    symbols = {entry["coin"]: symbol for symbol, entry in json.loads(REF.CATALOG.read_bytes()).items()}
    if not plan.ticker.map(symbols).eq(plan.contract).all():
        raise ValueError("Price each archived ticker only on its original USD-M contract")
    for family in FAMILIES:
        values = plan[[f"{family}_{key}" for key in components]]
        up, down = values[f"{family}_price_up_probability"], values[f"{family}_price_down_probability"]
        if (not values.apply(lambda column: column.between(0., 1.)).all(axis=None)
                or not np.allclose(values.iloc[:, 1:].sum(axis=1), 1., rtol=0., atol=1.e-10)
                or not plan[f"{family}_verdict"].eq(np.where(up.ge(down), "LONG", "SHORT")).all()):
            raise ValueError("Both price-direction forecasts must agree with their pre-entry probability direction")
    return plan


def candidates(plan, family):
    current = plan.assign(**{key: plan[f"{family}_{key}"] for key in SCORES})
    return current.loc[current.nominated], RAW.FOUR.top(current, ["probability"])


def receipt_rows(records):
    rows = pd.DataFrame(records, columns=PAID)
    return rows.assign(signal_at=pd.to_datetime(rows.signal_at, format="ISO8601"))


def exact_receipts(plan, book, observed, fee, slip):
    existing = receipt_rows(book["new_exact_receipts"])
    watched = plan[[f"{family}_probability" for family in FAMILIES]].max(axis=1).ge(TARGET) | plan.cohort.eq(REF.STRICT)
    requested = plan.loc[plan.signal_at.isin(plan.loc[watched, "signal_at"])]
    missing = ~pd.MultiIndex.from_frame(requested[REF.KEYS]).isin(pd.MultiIndex.from_frame(existing[REF.KEYS]))
    fetch = requested.loc[missing].assign(verdict="LONG", original_side="LONG", net_pct=np.nan)
    print("Audit two contracts on", requested.signal_at.nunique(), "clocks and request", len(fetch), "new funded prices", flush=True)
    priced, coverage = STUDY.settlement.settle(fetch, observed, RECEIPTS)
    exact = priced.loc[priced.long_net_pct.notna() & priced.short_net_pct.notna()]
    exact = RAW.price_targets(RAW.lag.RETURNS.paid_labels(exact, fee, slip))
    return (plan.merge(pd.concat([existing, exact[PAID]], ignore_index=True), on=REF.KEYS, how="left", validate="one_to_one"),
            {"requested_contracts": len(requested), "reused_contracts": len(requested) - len(fetch),
             "new_verified_contracts": len(exact), "missing_contracts": len(fetch) - len(exact), **coverage}, RECORD(exact, PAID))


def direction_hits(rows, arm):
    sign = rows[f"{arm}_price_sign"]
    return (sign.gt(0.).eq(rows[f"{arm}_side"].eq("LONG")) & sign.ne(0.)).astype(int)


def compare(control, challenge, cut):
    left = control.assign(net_pct=control.long_net_pct.where(control.verdict.eq("LONG"), control.short_net_pct))
    right = challenge.assign(net_pct=challenge.long_net_pct.where(challenge.verdict.eq("LONG"), challenge.short_net_pct))
    names = {"contract": "contract", "verdict": "side", "probability": "score", "net_pct": "net", "price_sign": "price_sign"}
    fixed = left.set_index("signal_at")[list(names)].rename(columns={key: f"fixed_{value}" for key, value in names.items()})
    trial = right.set_index("signal_at")[list(names)].rename(columns={key: f"trial_{value}" for key, value in names.items()})
    paired = fixed.join(trial, how="inner", validate="one_to_one").reset_index()
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("Both choices must remain on exactly the same non-overlapping clocks")
    admitted = paired.loc[paired.trial_score.ge(cut)]
    resolved = admitted.loc[admitted[["trial_net", "fixed_net"]].notna().all(axis=1)]
    signed = resolved.loc[resolved[["trial_price_sign", "fixed_price_sign"]].notna().all(axis=1)]
    records = RECORD(paired.rename(columns={"trial_score": "probability"}),
                     ["signal_at", "fixed_score", "probability", "fixed_net", "trial_net"])
    matched = REF.paper.entry_policy.matched_trade_outcomes(records, trial_cut=cut)
    paid = observed_target(admitted.trial_net.dropna())
    best = admitted.trial_net.dropna()
    trimmed = observed_target(best.drop(best.idxmax()) if len(best) else best)
    delta = resolved.trial_net - resolved.fixed_net
    extra_hits = int((direction_hits(signed, "trial") - direction_hits(signed, "fixed")).sum())
    omits = matched["omit_each_month"]
    stable = (len(omits) >= MIN_CONFIRMATION_MONTHS and all(
        row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in omits.values()))
    return {"admitted": len(admitted), "funded": paid, "funded_without_best_trade": trimmed,
            "admitted_by_side": {side: int(admitted.trial_side.eq(side).sum()) for side in ("LONG", "SHORT")},
            "matched_trade_count_and_cost": matched, "identical_clock_pairs": len(resolved),
            "replaced_contracts_on_admitted_clocks": int(admitted.trial_contract.ne(admitted.fixed_contract).sum()),
            "same_clock_net_delta_pct_points": float(delta.sum()), "same_clock_direction_hits_added": extra_hits,
            "cases_with_exact_pair": len(signed),
            "passes": bool(len(admitted) == len(resolved) >= MIN_CALIBRATION and matched["positions_per_arm"] >= MIN_CALIBRATION
                           and not matched["missing_matched_funding_clocks_by_month"] and stable and extra_hits >= 0
                           and paid["meets_55_and_positive_net_in_this_sample"] and trimmed["meets_55_and_positive_net_in_this_sample"])}


def missed_opportunities(offered, original):
    outcomes = {key: 0 for key in ("opposite_on_same_contract", "same_side_on_other_contract", "opposite_on_other_contract",
                                   "neither_contract_profitable", "unpriced_pair")}
    overlapping = {key: 0 for key in ("opposite_on_same_contract", "same_side_on_other_contract", "opposite_on_other_contract")}
    eligible = original.loc[original.probability.ge(TARGET)]
    losses = eligible.loc[eligible.long_net_pct.where(eligible.verdict.eq("LONG"), eligible.short_net_pct).le(0.)]
    choices = dict(iter(offered.groupby("signal_at")))
    for row in losses.itertuples():
        contracts = choices[row.signal_at]
        direction = row.verdict.lower()
        opposite = "short" if direction == "long" else "long"
        alternate = contracts.loc[contracts.contract.ne(row.contract)]
        same_contract_opposite = getattr(row, f"{opposite}_net_pct") > 0.
        other_contract_same_side = alternate[f"{direction}_net_pct"].gt(0.).any()
        other_contract_opposite = alternate[f"{opposite}_net_pct"].gt(0.).any()
        overlapping["opposite_on_same_contract"] += int(same_contract_opposite)
        overlapping["same_side_on_other_contract"] += int(other_contract_same_side)
        overlapping["opposite_on_other_contract"] += int(other_contract_opposite)
        if same_contract_opposite:
            bucket = "opposite_on_same_contract"
        elif contracts[["long_net_pct", "short_net_pct"]].isna().any(axis=None):
            bucket = "unpriced_pair"
        elif other_contract_same_side:
            bucket = "same_side_on_other_contract"
        elif other_contract_opposite:
            bucket = "opposite_on_other_contract"
        else:
            bucket = "neither_contract_profitable"
        outcomes[bucket] += 1
    return {"registered_trades": len(eligible), "settled_losses": len(losses),
            "exclusive_opportunities_direction_first": outcomes, "opportunities_allowing_overlap": overlapping}


def summarize(priced, earlier_rule):
    results = {}
    for calendar, rows in priced.groupby("cohort"):
        results[calendar] = {}
        for state in ("all", *STATES):
            group = rows if state == "all" else rows.loc[rows.market_regime.eq(state)]
            original, other = candidates(group, "price")
            hourly_control, hourly_other = candidates(group, "hourly")
            stats = {"native_leader_opportunities": missed_opportunities(group, original),
                     "price_rerank_at_55": compare(original, other, TARGET),
                     "hourly_rerank_at_55": compare(hourly_control, hourly_other, TARGET),
                     "hourly_rerank_vs_registered_at_55": compare(original, hourly_other, TARGET)}
            if state in earlier_rule:
                stats["earlier_price_rule"] = compare(original, other, earlier_rule[state]["floor"])
            results[calendar][state] = stats
        print(calendar, {key: row["funded"] if "funded" in row else row for key, row in results[calendar]["all"].items()}, flush=True)
    return results


def main():
    book, training, expanded, baseline, price, clocks, original, fitted, sources = hourly_replay.load_inputs()
    earlier_bytes = prior_selection.OUT.read_bytes()
    earlier = json.loads(earlier_bytes)
    if (earlier["status"] != "historical_validation" or any(earlier[key] != book[key] for key in ("revision", "expanded_revision", *REF.COST))
            or any(rule["name"] != "rerank_original_fit" or not TARGET <= rule["floor"] <= 1. for rule in earlier["rules_from_2025"].values())):
        raise ValueError("Confirm only the previously declared two-leader protocol with the same costs")
    sources = {**sources, "earlier_candidate_selection_sha256": sha256(earlier_bytes).hexdigest()}
    report = (json.loads(OUT.read_bytes()) if OUT.is_file() else
              prepare(book, training, expanded, baseline, price, clocks, fitted, sources, earlier["rules_from_2025"]))
    if report["earlier_rule"] != earlier["rules_from_2025"]:
        raise ValueError("The independent test must retain the rule selected before these settlements")
    plan = verified_plan(report, original, sources)
    if report["status"] == "settled":
        carried = receipt_rows([*book["new_exact_receipts"], *report["new_exact_receipts"]])
        priced = plan.merge(carried, on=REF.KEYS, how="left", validate="one_to_one")
    else:
        priced, coverage, exact = exact_receipts(plan, book, pd.Timestamp(report["observed_at_kst"]),
                                                 report["fee_per_side"], report["slippage_per_side"])
        report = {**report, "status": "settled" if not coverage["missing_contracts"] else "incomplete_pricing",
                  "funding_coverage": coverage, "new_exact_receipts": exact}
    write_json(OUT, {**report, "by_calendar": summarize(priced, report["earlier_rule"])})


if __name__ == "__main__":
    main()
