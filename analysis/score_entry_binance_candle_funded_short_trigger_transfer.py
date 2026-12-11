"""Independently settle frozen wick entries from the separate short-trigger calendar."""
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funded_flow_divergence as flow
import score_entry_binance_candle_funding_wick_transfer as transfer
import score_entry_binance_candle_short_trigger_pairs as trigger
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, ROTATION = flow.AUDIT, flow.ROTATION
OUT = flow.OUT.with_stem("score_entry_binance_candle_funded_short_trigger_transfer")
YEARS = (2025, 2026)


def off_calendar(args, ledger, refs):
    used, sources = flow.exclusions(ledger, refs, args)
    divergence = json.loads(flow.OUT.read_bytes())
    if divergence["references"] != refs:
        raise ValueError("The later taker-flow study used a different funding archive")
    entries = pd.to_datetime(divergence["sampled_clocks_kst"]) + ROTATION.ENTRY
    away = pd.DataFrame({"timestamp": entries, "complete_at": entries + ROTATION.HOLD})
    return pd.concat([used, away], ignore_index=True).drop_duplicates(), {**sources, "taker_divergence": len(entries)}


def frozen_offers(args, year, reference, baseline):
    if year == 2025:
        source = trigger.TWO.earlier_clocks
        options = {"years": (2024, 2025), "use_cached_panel": True}
    else:
        source = trigger.TWO.modern_clocks
        options = {}
    ticker, clocks = trigger.plan.archived_panel(source, args.market_funding_cache, include_short_trigger_pairs=True, **options)
    native_long = ticker.loc["LONG", trigger.ORIGINAL].reindex(clocks.index)
    if not native_long.equals(ticker.loc["SHORT", trigger.ORIGINAL].reindex(clocks.index)):
        raise ValueError("Both origins must agree on whether a quote clock is newly eligible")
    scored, fit = trigger.forecast(ticker, clocks.assign(**{trigger.ORIGINAL: native_long}), year, reference)
    first = pd.Timestamp(year, 1, 1)
    columns = ["ticker", "verdict", "probability", "adverse_wick_to_atr"]
    pd.testing.assert_frame_equal(scored.loc[scored[trigger.ORIGINAL], columns],
                                  baseline.loc[baseline.signal_at.ge(first), columns], rtol=0., atol=1e-12)
    sample = scored.loc[~scored[trigger.ORIGINAL]].reset_index(drop=True)
    return sample.drop(columns="net_pct"), reference["frozen_wick"], fit


def outcomes(book):
    exact = book.loc[book.net_pct.notna()]
    summary = transfer.reliability(exact)
    summary["passes_55_profit_and_omissions"] &= len(exact) == len(book)
    return {"scheduled": len(book), "exact": len(exact), "missing": len(book) - len(exact),
            **summary}


def spacing_diagnostic(args, ledger, refs, reference):
    """Reconcile the overlapping long-tail source separately from the new evaluation."""
    keys = AUDIT.ACTION
    receipts = ledger.loc[:, [*keys, "net_pct"]].reset_index(drop=True)
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    phases = {}
    for year in YEARS:
        cached = flow.HOLDOUT.paired.OVERLAP.cached_proposals(args.expanded_cache, year, checksums)
        choices = trigger.BLEND.direction.action(cached["proposals"])
        fixed = trigger.plan.ranges.apply(choices, reference[str(year)]["frozen_wick"])
        focus = transfer.context_book(fixed, "down", "SHORT").reset_index(drop=True)
        restored = focus.loc[~focus[trigger.ORIGINAL]]
        arms = {"restored_only": restored, "original_plus_restored": focus}
        phases[str(year)] = {
            name: outcomes(transfer.DISJOINT(rows).drop(columns="net_pct").merge(receipts, on=keys, how="left",
                                                                                 validate="one_to_one"))
            for name, rows in arms.items()}
    return phases


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, source_counts = off_calendar(args, ledger, refs)
    reference = json.loads(trigger.BLEND.OUTPUT.read_bytes())["results"]
    baseline = joblib.load(args.baseline_cache)
    if baseline["source_sha256"] != refs["funding_sha256"]:
        raise ValueError("The walk-forward scores must reproduce the original funding reference")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    selected, counts, fits = {}, {}, {}
    for year in YEARS:
        proposals, wick, fit = frozen_offers(args, year, reference[str(year)], baseline["forecasts"][year])
        matured = proposals.loc[proposals.complete_at.lt(observed)]
        unused = flow.HOLDOUT.without_overlap(matured, used)
        raw = unused.loc[unused.probability.ge(TARGET)]
        guarded = trigger.plan.ranges.apply(raw, wick)
        focus = transfer.context_book(guarded, "down", "SHORT")
        arms = {"raw_55": raw, "fixed_wick": guarded, "down_short_fixed_wick": focus}
        selected[year] = {name: transfer.DISJOINT(rows).set_index("signal_at", drop=False) for name, rows in arms.items()}
        counts[str(year)] = {"additional_pairs": len(proposals), "not_in_previous_windows": len(unused),
                             "raw_high_scores_before_exclusion": int(matured.probability.ge(TARGET).sum()),
                             "admitted": {key: len(rows) for key, rows in selected[year].items()}}
        fits[str(year)] = fit
        print(year, counts[str(year)], flush=True)
    arms = {f"{year}/{name}": rows.rename(columns={"verdict": "chosen_side"}).assign(verdict="LONG")
            for year, cohorts in selected.items() for name, rows in cohorts.items()}
    clocks = pd.concat([rows.signal_at for rows in arms.values()]).drop_duplicates()
    arms = {name: rows.rename_axis("clock_key") for name, rows in arms.items()}
    if len(clocks):
        quoted, pricing = ROTATION.settle(arms, clocks, observed, cache=args.receipts)
        books = {name: rows.assign(net_pct=rows.net_pct.where(rows.chosen_side.eq("LONG"), rows.short_net_pct))
                 for name, rows in quoted.items()}
    else:
        pricing = {"planned_distinct_actions": 0, "minute_paths": 0, "exact_funding": 0}
        books = {name: rows.assign(net_pct=pd.Series(dtype=float)) for name, rows in arms.items()}
    results = {"annual": {name: outcomes(rows) for name, rows in books.items()},
               "combined": {name: outcomes(pd.concat([books[f"{year}/{name}"] for year in YEARS]))
                            for name in selected[YEARS[0]]}}
    write_json(OUT, {"references": refs, "excluded_windows": source_counts, "counts": counts, "score_fits": fits,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "settlement": pricing, "results": results,
                     "overlapping_long_tail_diagnostic": spacing_diagnostic(args, ledger, refs, reference),
                     "protocol": ("Use the existing separate native-short trigger calendar with the original annual model, monthly "
                                  "funding weights, probability floor and wick. Require both original candidates. Remove windows "
                                  "intersecting earlier validation calendars. Hold one position at a time within each policy. "
                                  "Read exact minute endpoints and independently settle funding after selection. Earlier short-trigger "
                                  "research used this candidate calendar for price-only outcomes.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--market-funding-cache", type=Path, default=trigger.plan.funding.CACHE)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    main(parser.parse_args())
