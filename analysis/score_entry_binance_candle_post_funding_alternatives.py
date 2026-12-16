"""Compare alternative funding-event contracts on the same already reserved four-hour clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_post_funding_cost_clearance as costs
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, kst_now, observed_target
from simulation_review import write_json


EVENT, REF, STUDY, CROSS, SEVERITY, ARCHIVE = costs.EVENT, costs.REF, costs.STUDY, costs.CROSS, costs.SEVERITY, costs.ARCHIVE
OUT = EVENT.OUT.with_stem("score_entry_binance_candle_post_funding_alternatives")
CACHE = OUT.parent / ".cache/binance_post_funding_alternative_receipts.json"
CUT, MAX_RANK, DEEP_LOSS, MAX_SCORE_GAP = .45, 3, -8., .02
FIXED, HIGHER, LOWER_RISK = "original_contract", "higher_funded_score", "lower_earlier_contract_tail_risk"
METHODS = (HIGHER, LOWER_RISK)
CONTROL_FIELDS = [*REF.CLOCK, "cohort", "contract", "ticker", *EVENT.SCORES]
MENU_FIELDS = [*CONTROL_FIELDS, "raw_rank", "risk_estimate", "earlier_contract_quotes", "risk_adjusted_rank"]


def references():
    files = {"original_post_funding_sha256": EVENT.OUT, "confirmation_sha256": costs.confirm.OUT, "cost_clearance_sha256": costs.OUT}
    raw = {name: path.read_bytes() for name, path in files.items()}
    report, confirm, curve = (json.loads(raw[key]) for key in files)
    terms = {key: report[key] for key in ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")}
    for document in (report, confirm, curve):
        if (document["status"] != "historical_validation" or document["funding_coverage"]["missing_exact"]
                or any(document[key] != value for key, value in terms.items())
                or STUDY.proof_hash(document["evidence"]) != document["evidence_sha256"]):
            raise ValueError("Use only settled post-funding evaluations with the original cost terms")
    for document in (report, confirm):
        if STUDY.proof_hash(document["plan"]) != document["seal_sha256"]:
            raise ValueError("The previously quoted comparison clocks must have their original scores")
    if (curve["development_coverage"]["missing_exact"] or STUDY.proof_hash(curve["initial_plan"]) != curve["initial_seal_sha256"]
            or STUDY.proof_hash(curve["test_plan"]) != curve["test_seal_sha256"]):
        raise ValueError("Contract tail estimates need all the pre-2026 exact developments")
    scored = pd.concat([REF.PARSE(pd.DataFrame(data)) for data in (report["plan"]["candidates"], confirm["plan"]["candidates"], curve["test_plan"])],
                       ignore_index=True).sort_values("signal_at").reset_index(drop=True)
    if not scored.signal_at.is_unique or scored.timestamp.shift(-1).lt(scored.complete_at).any():
        raise ValueError("Existing post-funding reviews may not reuse the same four-hour clock")
    sources = {key: sha256(value).hexdigest() for key, value in raw.items()}
    earlier = REF.PARSE(pd.DataFrame(curve["initial_plan"]["development"]))
    exact_train = CROSS.depth.leaders.receipt_rows(curve["development_receipts"])
    earlier = earlier.merge(exact_train, on=REF.KEYS, how="left", validate="one_to_one")
    if (not earlier.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all()
            or earlier[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None)):
        raise ValueError("Contract risk estimates may only use pre-2026 paid trades")
    receipts = [*report["new_exact_receipts"], *confirm["new_exact_receipts"], *curve["test_receipts"]]
    return scored, earlier, receipts, terms, sources


def contract_tail(rows, earlier):
    arms = pd.concat([earlier.assign(side=side, tail=earlier[f"{side.lower()}_net_pct"].le(DEEP_LOSS)) for side in ("LONG", "SHORT")], ignore_index=True)
    market_prior = arms.groupby(["market_regime", "side"])["tail"].mean().rename("prior")
    pooled = arms.groupby("side")["tail"].mean()
    asset = arms.groupby(["contract", "side"])["tail"].agg(["sum", "size"])
    book = rows.assign(side=rows.verdict).join(market_prior, on=["market_regime", "side"], validate="many_to_one").join(
        asset, on=["contract", "side"], validate="many_to_one")
    chance = book.prior.fillna(book.side.map(pooled))
    observations = book["size"].fillna(0).astype(int)
    shrunk = (book["sum"].fillna(0) + MIN_CALIBRATION * chance) / (observations + MIN_CALIBRATION)
    return rows.assign(risk_estimate=shrunk, earlier_contract_quotes=observations, risk_adjusted_rank=rows.probability - .75 * shrunk)


def choose(menu):
    reference = menu.loc[menu.raw_rank.eq(1)].sort_values("signal_at").set_index("signal_at", drop=False)
    options = menu.join(reference[["verdict", "probability"]].add_prefix("fixed_"), on="signal_at", validate="many_to_one")
    options = options.loc[options.verdict.eq(options.fixed_verdict) & options.probability.ge(CUT)]
    highest = options.sort_values(["probability", "raw_rank", "contract"], ascending=[False, True, True]).drop_duplicates("signal_at")
    low_risk = (options.loc[options.probability.ge(options.fixed_probability - MAX_SCORE_GAP)]
                .sort_values(["risk_adjusted_rank", "raw_rank", "contract"], ascending=[False, True, True]).drop_duplicates("signal_at"))
    return {FIXED: reference.reset_index(drop=True), HIGHER: highest.set_index("signal_at", drop=False).loc[reference.index].reset_index(drop=True),
            LOWER_RISK: low_risk.set_index("signal_at", drop=False).loc[reference.index].reset_index(drop=True)}


def freeze(previous, earlier, terms, sources):
    observed = kst_now()
    all_events = EVENT.candidates(observed, all_nominees=True)
    ranking = all_events.assign(raw_rank=all_events.groupby("signal_at").cumcount() + 1)
    proxy = EVENT.earlier_proxies(ranking.loc[ranking.raw_rank.eq(1)])
    with threadpool_limits(limits=2):
        repeated = EVENT.score(proxy, previous)
        eligible = previous.loc[previous.probability.ge(CUT)]
        contracts = ranking.loc[ranking.signal_at.isin(eligible.signal_at) & ranking.raw_rank.le(MAX_RANK)]
        original_contracts = contracts.loc[contracts.raw_rank.eq(1)].sort_values("signal_at")
        if not original_contracts[REF.KEYS].reset_index(drop=True).equals(eligible[REF.KEYS].reset_index(drop=True)):
            raise ValueError("The full event menu must reproduce the originally selected contracts")
        candidates = EVENT.score(proxy, contracts.merge(eligible[["signal_at", "cohort"]], on="signal_at", validate="many_to_one"))
    numeric = [key for key in EVENT.SCORES if key != "verdict"]
    reranked = candidates.loc[candidates.raw_rank.eq(1)].sort_values("signal_at")
    if (not repeated.verdict.equals(previous.verdict) or not np.allclose(repeated[numeric], previous[numeric], rtol=0., atol=1.e-10)
            or not np.array_equal(reranked.verdict, eligible.verdict) or not np.allclose(reranked[numeric], eligible[numeric], rtol=0., atol=1.e-10)):
        raise ValueError("Reproduce original choices and directions before pricing alternatives")
    # Use the published float at the baseline boundary rather than a refit rounding difference.
    for key in EVENT.SCORES:
        candidates.loc[reranked.index, key] = eligible[key].to_numpy()
    menu = contract_tail(candidates, earlier)
    choices = choose(menu)
    plan = {"original_score_reproduced": len(previous), "earlier_exact_contracts": len(earlier),
            "latest_earlier_settlement_kst": (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).max().isoformat(),
            "admission_cut": CUT, "max_candidate_rank": MAX_RANK, "maximum_tail_score_gap": MAX_SCORE_GAP,
            "menu": CROSS.RECORD(menu, MENU_FIELDS), "choices": {key: CROSS.RECORD(value, MENU_FIELDS) for key, value in choices.items()}}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def confirmed_choices(report, previous):
    plan = report["plan"]
    menu = REF.PARSE(pd.DataFrame(plan["menu"]))
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or menu.duplicated(REF.KEYS).any()
            or not menu.raw_rank.between(1, MAX_RANK).all() or plan["latest_earlier_settlement_kst"] >= REF.START.isoformat()
            or not menu.verdict.eq(np.where(menu.signed_strength.ge(0.), "LONG", "SHORT")).all()):
        raise ValueError("The shortlist must preserve the original direction and only earlier exact contract risk")
    choices = choose(menu)
    fixed = choices[FIXED]
    expected = previous.loc[previous.probability.ge(CUT), CONTROL_FIELDS].reset_index(drop=True)
    if (not expected.equals(fixed[CONTROL_FIELDS]) or any(not book[["signal_at", "verdict"]].equals(fixed[["signal_at", "verdict"]])
            for book in choices.values()) or {key: CROSS.RECORD(value, MENU_FIELDS) for key, value in choices.items()} != plan["choices"]):
        raise ValueError("A replacement must have the original clock, side, and probability at or above 45")
    return choices


def paid_rows(rows, receipt):
    result = rows.merge(receipt, on=REF.KEYS, how="left", validate="one_to_one")
    long = result.verdict.eq("LONG")
    return result.assign(net_pct=result.long_net_pct.where(long, result.short_net_pct), direction_hit=result.price_sign.eq(np.where(long, 1., -1.)))


def compare(control, trial):
    changed = control.contract.ne(trial.contract)
    risk = trial.groupby("contract").net_pct.agg(["size", "sum"]).sort_values("size", ascending=False)
    names = sorted(set(control.contract) | set(trial.contract))
    omitted = {ticker: observed_target(trial.loc[trial.contract.ne(ticker), "net_pct"]) for ticker in names}
    matched = SEVERITY.robust_comparison(control, trial)
    return {"matched": matched, "fixed_price_hits": int(control.direction_hit.sum()), "trial_price_hits": int(trial.direction_hit.sum()),
            "switched": int(changed.sum()), "on_switched_clocks": SEVERITY.outcome(control.loc[changed], trial.loc[changed]),
            "largest_contract": {"contract": risk.index[0], "n": int(risk.iloc[0]["size"]), "sum_net_pct": float(risk.iloc[0]["sum"])} if len(risk) else {},
            "top_five_contract_share_pct": float(100. * risk["size"].head(5).sum() / len(trial)) if len(trial) else None,
            "net_losses_at_least_8_pct": int(trial.net_pct.le(DEEP_LOSS).sum()),
            "leave_contract_out_still_55_and_profit": len(omitted) >= MIN_CONFIRMATION_MONTHS and all(item["meets_55_and_positive_net_in_this_sample"] for item in omitted.values())}


def run():
    previous, earlier, receipts, terms, sources = references()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(previous, earlier, terms, sources)
    if report["sources"] != sources or any(report[key] != value for key, value in terms.items()):
        raise ValueError("Use the original clocks, fees and pre-2026 development receipts")
    choices = confirmed_choices(report, previous)
    known = [*receipts, *report.get("new_exact_receipts", [])]
    exact, coverage, new = CROSS.depth.price_plans(report, choices, known, all_choices=True, cache=CACHE)
    paid = {name: paid_rows(rows, exact) for name, rows in choices.items()}
    incomplete = {at for rows in paid.values() for at in rows.loc[rows.net_pct.isna(), "signal_at"]}
    paid = {name: rows.loc[~rows.signal_at.isin(incomplete)] for name, rows in paid.items()}
    control = paid[FIXED]
    summaries = {cohort: {name: compare(fixed, paid[name].loc[fixed.index]) for name in (FIXED, *METHODS)}
                 for cohort, fixed in control.groupby("cohort")}
    offered = {name: rows.assign(cohort="post_funding_alternatives") for name, rows in paid.items()}
    frames = {name: SEVERITY.admission_frames(offered[FIXED], offered[name]) for name in METHODS}
    # Compare the fixed 45-point hypothesis without trying a new score cut on the same outcomes.
    adaptive = ARCHIVE.observe(frames, "post_funding_alternatives", cross_calendar=False, cuts=(CUT,))
    evidence = {"independent": summaries, "all_clocks": {name: compare(control, rows) for name, rows in paid.items()},
                "by_regime_side": {f"{state}/{side}": {name: compare(control.loc[index], rows.loc[index]) for name, rows in paid.items()}
                                   for (state, side), index in control.groupby(["market_regime", "verdict"]).groups.items()},
                "adaptive_six_hours": adaptive, "incomplete_clocks": len(incomplete)}
    write_json(OUT, {**report, "status": "incomplete_pricing" if incomplete or coverage["missing_exact"] else "historical_validation",
                    "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new],
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                    "scope": "Allow alternatives within the raw top three at each original 45-point event clock and on the original side. "
                    "Compare a higher paid win score and a score tempered by earlier exact contract tail losses. Seal alternatives before "
                    "obtaining their exact five-minute entries, four-hour exits and actual funding."})
    print("Exact coverage", coverage["required_contract_clocks"] - coverage["missing_exact"], "of", coverage["required_contract_clocks"], flush=True)
    for cohort, values in summaries.items():
        print(cohort, {name: (book["switched"], book["matched"]["trial"]["wins"], book["matched"]["trial"]["n"],
                              book["matched"]["trial"]["mean_net_pct"]) for name, book in values.items()}, flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
