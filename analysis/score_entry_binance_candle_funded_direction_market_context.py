"""Measure whether closed cross-market context helps select a funded four-hour direction."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_extreme_direction_pair_training as rare
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE, STUDY = rare.choice, rare.PRIOR, rare.SCORE, rare.STUDY
RE = CHOICE.rescore
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_direction_market_context")
RANKED = ("r4", "r24", "sd24", "log_turnover", "flow4", "typical", "atr_pct")
MARKET = ("market_log_size", "breadth_1h", "breadth_4h", "breadth_24h", "median_r4", "median_r24", "r4_spread", "r24_spread", "median_flow4")
PERCENTILES = tuple(f"percentile_{key}" for key in RANKED)
INPUTS = [*CHOICE.INPUTS, *MARKET, *(f"{side}_{key}" for side in ("long", "short") for key in PERCENTILES)]


def observations(source, rare_archive):
    if STUDY.proof_hash(rare_archive["plan"]) != rare_archive["seal_sha256"]:
        raise ValueError("Use the original exact-pair calendar agreed before funding")
    paid = RE.sealed_prices(source)
    keep = PRIOR.PARSE(pd.DataFrame(rare_archive["plan"]["original_retained"]))
    paid = paid.loc[~paid.calendar.eq("prior_2025") | paid.signal_at.isin(keep.signal_at)]
    extra = []
    for side, records in rare_archive["settled_training_choices"].items():
        if [{key: row[key] for key in PRIOR.FIELDS} for row in records] != rare_archive["plan"]["choices"][side]:
            raise ValueError("Every extra training payout must refer to its selected directional leader")
        frame = PRIOR.PARSE(pd.DataFrame(records))
        raw = frame.long_net_pct.where(frame.verdict.eq("LONG"), frame.short_net_pct)
        if not frame.net_pct.eq(raw).all() or not np.isfinite(frame.net_pct).all():
            raise ValueError("Check the exact settled return for each extra earlier direction")
        extra.append(frame.assign(calendar="prior_2025"))
    return pd.concat([paid, *extra], ignore_index=True)


def context(market):
    local = market.assign(advance1=market.r1.gt(0.), advance4=market.r4.gt(0.), advance24=market.r24.gt(0.))
    grouped = local.groupby("signal_at", sort=True)
    counts = grouped.size()
    spreads = grouped[["r4", "r24"]].quantile(.75) - grouped[["r4", "r24"]].quantile(.25)
    breadth = (grouped.agg(breadth_1h=("advance1", "mean"), breadth_4h=("advance4", "mean"), breadth_24h=("advance24", "mean"),
                           median_r4=("r4", "median"), median_r24=("r24", "median"), median_flow4=("flow4", "median"))
               .assign(market_log_size=np.log(counts), r4_spread=spreads.r4, r24_spread=spreads.r24))
    percentiles = grouped[list(RANKED)].rank(pct=True).set_axis(PERCENTILES, axis=1)
    return breadth, percentiles


def design(paid):
    keys = ["signal_at", "contract"]
    clocks = paid[PRIOR.TOP.CLOCK].drop_duplicates()
    market = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks, since=SCORE.REPLAY.BEFORE_2025,
                                       supplemental=RE.measurements, include_turnover=True)
    if market.duplicated(keys).any():
        raise ValueError("Each liquid contract may appear once in the closed-hour whole-book snapshot")
    breadth, percentiles = context(market)
    sided = [f"{side.lower()}_{field}" for side in PRIOR.SIDES for field in RE.liquidity.SIDE_FIELDS]
    columns = [*SCORE.expansion.FEATURES, "typical", "trend_efficiency4", "trend_efficiency24", "atr_pct", *RE.liquidity.ADD_FIELDS, *sided]
    featured = market[[*keys, *columns]].join(percentiles, validate="one_to_one")
    matched = paid.merge(featured, on=keys, how="left", validate="many_to_one", indicator=True)
    if not matched._merge.eq("both").all():
        raise ValueError("All previously approved candidate contracts must reproduce their historical liquid market book")
    long = matched.verdict.eq("LONG")
    matched = matched.assign(log_quote_volume=np.log(matched.typical), prior_log_odds=RE.offsets(matched.probability),
                             **{key: matched[f"long_{key}"].where(long, matched[f"short_{key}"]) for key in RE.liquidity.SIDE_FIELDS},
                             **{f"regime_{state}": matched.market_regime.eq(state).astype(float) for state in SCORE.STATES})
    paired = CHOICE.pair(matched).join(breadth, on="signal_at", validate="one_to_one")
    for side in PRIOR.SIDES:
        ranks = matched.loc[matched.verdict.eq(side)].set_index("signal_at")[list(PERCENTILES)].add_prefix(f"{side.lower()}_")
        paired = paired.join(ranks, on="signal_at", validate="one_to_one")
    if not np.isfinite(paired[list(MARKET)].to_numpy(dtype=float)).all():
        raise ValueError("The market context must be fully computed on each selected clock")
    return paired, int(len(market))


def against_local(scored, local, model, cut, payoff):
    rows = CHOICE.choose(scored, model, cut, payoff)
    chosen = rows.loc[rows.admitted]
    raw_local = CHOICE.choose(local, model, 0., False)
    control = CHOICE.raw_baseline(raw_local, chosen)
    report = CHOICE.measure(scored, rows)
    baseline = STUDY.AUDIT.quality(control)["verified"]
    delta = report["paid"]["sum_net_pct"] - baseline["sum_net_pct"]
    omissions = {stamp.isoformat(): float(chosen.loc[chosen.block_start.ne(stamp), "net_pct"].sum()
                                         - control.loc[control.block_start.ne(stamp), "net_pct"].sum())
                 for stamp in sorted(chosen.block_start.unique())}
    return {**report, "same_count_without_context": baseline, "net_delta_vs_no_context": delta, "omissions_vs_no_context": omissions,
            "improves_both_controls": bool(report["passes_with_same_count_improvement"] and delta > 0. and all(value > 0. for value in omissions.values()))}


def compare(forecast, local, rules):
    if not forecast.signal_at.equals(local.signal_at):
        raise ValueError("Reproduce both model alternatives at exactly the same closed-hour clocks")
    results = {}
    for state in ("all", *SCORE.STATES):
        if state == "all":
            scored, base = forecast, local
        else:
            scored, base = forecast.loc[forecast.market_regime.eq(state)], local.loc[local.market_regime.eq(state)]
        block = {}
        for model in CHOICE.MODELS:
            block[model] = against_local(scored, base, model, TARGET, False)
            block[f"{model}_and_payoff"] = against_local(scored, base, model, TARGET, True)
        if state in rules:
            rule = rules[state]
            block["prior_chosen"] = against_local(scored, base, rule["method"], rule["cut"], True)
        results[state] = block
    return results


def agreement(context_report):
    raw = CHOICE.OUT.read_bytes()
    previous = json.loads(raw)
    if (previous["status"] != "settled" or previous["directional_source_sha256"] != context_report["sources"]["directional"]
            or any(previous[key] != context_report[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))):
        raise ValueError("Compare unchanged clocks, realized costs and candidate definitions")
    control = PRIOR.PARSE(pd.DataFrame(previous["predictions"])).set_index("signal_at", drop=False).sort_index()
    scored = PRIOR.PARSE(pd.DataFrame(context_report["forecasts"])).set_index("signal_at", drop=False).sort_index()
    fields = [*CHOICE.CLOCK, "long_contract", "short_contract", *CHOICE.PAYOFFS]
    if not scored.index.is_unique or not scored[fields].equals(control[fields]):
        raise ValueError("Agreement requires the same settled pair on each validation clock")

    def prepare(rows):
        return rows.assign(long_ticker=rows.long_contract, short_ticker=rows.short_contract,
                           long_probability=control.loc[rows.index, "long_probability"], short_probability=control.loc[rows.index, "short_probability"])

    result = {}
    for calendar, block in scored.groupby("calendar"):
        result[calendar] = {}
        samples = {"all": block, **{state: block.loc[block.market_regime.eq(state)] for state in SCORE.STATES}}
        for state, sample in samples.items():
            seen, kept = (prepare(rows).reset_index(drop=True) for rows in (sample, control.loc[sample.index]))
            summaries = {}
            for model in CHOICE.MODELS:
                for expected in (False, True):
                    market_choice = CHOICE.choose(seen, model, TARGET, expected)
                    local_choice = CHOICE.choose(kept, model, TARGET, expected)
                    accepted = market_choice.admitted & local_choice.admitted & market_choice.verdict.eq(local_choice.verdict)
                    local_score = kept[f"{model}_long"].where(market_choice.verdict.eq("LONG"), kept[f"{model}_short"])
                    selected = market_choice.assign(admitted=accepted,
                                                       probability=np.minimum(market_choice.probability, local_score))
                    summaries[model + ("_and_payoff" if expected else "")] = CHOICE.measure(seen, selected)
            result[calendar][state] = summaries
    return {"source_sha256": sha256(raw).hexdigest(), "tests": result,
            "protocol": "On the already observed 2026 sets, require the previously trained and the market-context model to both "
                        "admit the same direction at 55 points. The agreement score is the smaller probability. Evaluate with and "
                        "without positive expected net from both models, without fitting any threshold to these outcomes."}


def run():
    sources = {"directional": PRIOR.OUT.read_bytes(), "supplemental": rare.OUT.read_bytes()}
    hashes = {name: sha256(raw).hexdigest() for name, raw in sources.items()}
    previous, added = (json.loads(sources[name]) for name in sources)
    if (added["status"] != "settled" or added["sources"]["directional"] != hashes["directional"]
            or any(added[key] != previous[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))):
        raise ValueError("Use the same two frozen calendars, exact funded costs and expanded earlier training windows")
    if OUT.is_file():
        saved = json.loads(OUT.read_bytes())
        if saved["sources"] == hashes and saved["status"] == "settled":
            write_json(OUT, {**saved, "exploratory_agreement": agreement(saved)})
            print("Frozen cross-model agreement compared on both 2026 calendars", flush=True)
            return
    pairs, members = design(observations(previous, added))
    early, later = (pairs.loc[mask] for mask in (pairs.calendar.eq("prior_2025"), ~pairs.calendar.eq("prior_2025")))
    fit = SCORE.fit_receipt(early, SCORE.REPLAY.BEFORE_2026)
    if fit != added["fit"] or set(later.calendar) != set(PRIOR.CALENDARS[1:]) or later.signal_at.lt(SCORE.REPLAY.BEFORE_2026).any():
        raise ValueError("The fit needs the same 2025 paid dates and both later calendars")
    print("Market context ready", members, "contract-clocks on", len(pairs), "funded windows", flush=True)
    rules, evidence = CHOICE.learn(early, inputs=INPUTS)
    local, context_score = CHOICE.train(early, later), CHOICE.train(early, later, inputs=INPUTS)
    expected = PRIOR.PARSE(pd.DataFrame(added["predictions"])).set_index("signal_at")
    control = local.set_index("signal_at").reindex(expected.index)
    raw_fields = ["long_expected_net", "short_expected_net", *(f"{name}_{side}" for name in CHOICE.MODELS for side in ("long", "short", "both"))]
    if not np.allclose(control[raw_fields], expected[raw_fields], atol=1e-10, rtol=0.):
        raise ValueError("Rereading the whole book must reproduce the published model without market context")
    results = {name: compare(sample, local.loc[sample.index], rules) for name, sample in context_score.groupby("calendar")}
    approved = [state for state in rules if all(result[state]["prior_chosen"]["improves_both_controls"] for result in results.values())]
    fields = [*CHOICE.CLOCK, "long_contract", "short_contract", *CHOICE.PAYOFFS, *MARKET, "long_expected_net", "short_expected_net",
              *(f"{name}_{side}" for name in CHOICE.MODELS for side in ("long", "short", "both"))]
    report = {**{key: previous[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "sources": hashes, "training": fit, "contract_clocks": members,
                     "market_fields": list(MARKET), "relative_fields": list(PERCENTILES), "rules_from_2025": rules, "earlier_evidence": evidence,
                     "heldout_results": results, "passes_both_calendars_by_regime": approved,
                     "forecasts": STUDY.settlement.records(context_score, fields), "protocol": (
                         "Calculate breadth, cross-sectional spreads and candidate ranks among the archived liquid contracts using closed hours only. "
                         "Train identical models with and without market context on the same funded 2025 pairs including the enlarged extreme calendar. "
                         "Use earlier monthly out-of-time rules and fixed 55-point diagnostics on both previously observed 2026 sets. "
                         "Match the no-context comparator to the same trade counts by calendar, month and regime. All outcomes retain the fixed four-hour costs.")}
    write_json(OUT, {**report, "exploratory_agreement": agreement(report)})
    print("Market-context rules passing both calendars", approved, flush=True)


if __name__ == "__main__":
    run()
