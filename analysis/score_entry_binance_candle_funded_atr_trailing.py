"""Replay funded fixed and volatility-adjusted exits on identical score-admitted trades."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_early_exits as early
import score_entry_binance_candle_funded_score_order_gate as ordering
from score_entry_binance_candle_funding_trailing_paper import POLICY as PAPER_TRAIL
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


AUDIT, STOP = early.AUDIT, early.stop
OUT = ordering.OUT.with_stem("score_entry_binance_candle_funded_atr_trailing")
POLICIES = {early.FIXED: {}, "stop_5": {"stop": 5.}, "stop_7": {"stop": 7.},
            "paper_trailing": {"trail": PAPER_TRAIL}, "atr_stop": {"atr_multiplier": 2.},
            "atr_stop_trailing": {"trail": PAPER_TRAIL, "atr_initial_stop": True},
            "atr_stop_and_giveback": {"trail": PAPER_TRAIL, "atr_initial_stop": True, "atr_giveback": True}}


def simulate(bars, minutes, side, atr, *, trail=None, atr_initial_stop=False, atr_giveback=False, **bracket):
    if trail is None:
        return STOP.simulate(bars, minutes, side, atr, **bracket)
    recipe = trail.copy()
    if atr_initial_stop:
        recipe["initial_stop"] = STOP.atr_stop_pct(bars[0, 0], side, atr, 2.)
    if atr_giveback:
        recipe["giveback"] = float(np.clip(atr, 1., 3.))
    return STOP.simulate_trailing(bars, minutes, side, atr, **recipe)


def compare(book, policy, baseline):
    report = early.compare(book, policy, baseline)
    original = report["fixed_4h"]["verified"]
    candidate = report["pessimistic_funding"]["verified"]
    large_losses_avoided = original["losses_at_least_8_pct"] - candidate["losses_at_least_8_pct"]
    return {**report, "large_losses_avoided": large_losses_avoided,
            "all_criteria_passed": bool(report["passed_55_profit_and_month_omissions"] and large_losses_avoided > 0)}


def annual(book, training, variants, year, expected):
    baseline = variants[early.FIXED]
    measured = AUDIT.quality(book)["verified"]
    if (measured["n"], measured["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
            measured["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10):
        raise ValueError(f"{year}: the exit study must reconcile the published fixed four-hour entries")
    adapted, history = early.adaptive(training, book, variants)
    alternatives = {**variants, "monthly_from_prior_outcomes": adapted}
    comparison = {}
    for label, outcome in alternatives.items():
        report = compare(book, outcome, baseline)
        report["by_regime_and_side"] = {f"{state}/{side}": compare(rows, outcome, baseline)
                                        for (state, side), rows in book.groupby(ordering.CONTEXT)}
        comparison[label] = report
    return {"fixed_four_hour": measured, "policies": comparison, "monthly_policy_decisions": history}


def main(args):
    archive, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    reference = json.loads(ordering.OUT.read_bytes())
    if refs != reference["references"]:
        raise ValueError("The analysis must use the settled score-order archive")
    hashes = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = early.payoff.add_features(archive, args.expanded_cache, hashes).reset_index(drop=True)
    offers = panel.loc[panel.probability.ge(TARGET)]
    rated, _ = ordering.walk_forward(archive, offers.loc[offers.signal_at.ge(ordering.FIRST)])
    if not np.isfinite(offers.log_atr).all():
        raise ValueError("Volatility-scaled exits require a finite pre-entry ATR for every trade")
    fixed = early.position_index(AUDIT.execute(offers, "probability"))
    ordered = early.position_index(AUDIT.execute(rated.loc[rated.earlier_ordering], "probability"))
    unverified_training = fixed.loc[fixed.net_pct.isna()]
    if unverified_training.signal_at.ge(ordering.FIRST).any() or ordered.net_pct.isna().any():
        raise ValueError("Every trade in both held-out books must already have an exact four-hour return")
    fixed = fixed.dropna(subset=["net_pct"])
    union = pd.concat([fixed, ordered])
    candidates = union.loc[~union.index.duplicated()].sort_index()
    paths, coverage = AUDIT.CASH.archive.BRACKETS.minute_paths(candidates)
    available = candidates.loc[candidates.index.isin(paths)]
    events, errors = early.funding_events(available, paths)
    variants, reconciled = early.funded_exits(candidates, paths, events, policies=POLICIES, simulator=simulate)
    if errors or len(reconciled) != len(candidates):
        raise ValueError(f"Reconciled {len(reconciled)} of {len(candidates)} full-hold positions. "
                         f"Missing minute paths: {len(candidates) - len(paths)}. Funding errors: {errors}")
    results = {}
    for name, book in (("fixed_55", fixed), ("prior_score_ordering", ordered)):
        earlier = fixed if name == "fixed_55" else pd.concat([fixed.loc[fixed.complete_at.lt(ordering.FIRST)], ordered])
        evaluated = book.loc[book.signal_at.ge(ordering.FIRST)]
        results[name] = {str(year): annual(rows, earlier, variants, year,
                         reference["results"]["funded_archive_annual"][str(year)]["portfolios"][name]["portfolio"])
                         for year, rows in evaluated.groupby(evaluated.signal_at.dt.year)}
        for period, result in results[name].items():
            print(name, period, {label: (r["pessimistic_funding"]["verified"]["wins"],
                                         round(r["pessimistic_funding"]["verified"]["sum_net_pct"], 2),
                                         r["large_losses_avoided"], r["all_criteria_passed"])
                                 for label, r in result["policies"].items()}, flush=True)
    write_json(OUT, {"references": refs, "funding_panel_coverage": funding, "minute_coverage": coverage,
                     "exact_positions": len(reconciled), "unverified_training_positions_excluded": len(unverified_training),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "reserved_minutes": 240, "policies": POLICIES, "results": results,
                     "protocol": ("Freeze entries and the full four-hour risk slot. Compare the registered paper trail with the same "
                                  "activation and bounded pre-entry ATR stop and giveback. Recompute funding for the actual hold, use "
                                  "the adverse fill at price gaps, and update trails only after the preceding minute has closed. "
                                  "The adaptive arm chooses among the fixed recipes only from earlier settlements. Keep the full four-hour "
                                  "win rate distinct from early-exit results, and report a deployable comparison only with positive net, "
                                  "55% wins, improvement under all monthly omissions and fewer returns at or below -8%.")})


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
