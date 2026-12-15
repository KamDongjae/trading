"""Test BTC-score risk sizing at the same known notional budget and exact costs."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_btc_payoff as payoff
import score_entry_binance_candle_funded_btc_payoff_holdout as fresh
import score_entry_binance_candle_funded_combination_causal as context
import score_entry_binance_candle_funded_online_sizing as sizing
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = payoff.OUT.with_stem("score_entry_binance_candle_funded_btc_equal_budget")
FIELDS = ("loss_risk", "gain_to_loss", "probability")
GRIDS = {"month": ["block_start"], "month_regime_side": ["block_start", "market_regime", "verdict"]}
TAPE_FIELDS = ["signal_at", "timestamp", "complete_at", "contract", "cohort", "market_regime", "verdict", "probability",
               "net_pct", "expected_gain", "expected_loss", "stake", "equal_stake", "paired", "budget_pair"]


def source():
    raw = payoff.OUT.read_bytes()
    scores = json.loads(raw)
    outside = fresh.OUT.read_bytes()
    review = json.loads(outside)
    settings = {key: scores[key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")}
    if (review["status"] != "settled" or review["prior_btc_payoff_report_sha256"] != sha256(raw).hexdigest()
            or review["score_floor"] != scores["score_floor"] or scores["score_floor"] != TARGET
            or any(review[key] != value for key, value in settings.items())):
        raise ValueError("Equal-budget sizing needs the original BTC forecasts and exact funded receipts")
    arms = scores["predictions_at_or_above_55"][payoff.BIAS_ADJUSTED]
    verified = pd.DataFrame(arms)
    main = verified.cohort.isin(payoff.btc.SELECT.frontier.INDEPENDENT) & verified.signal_at.str.startswith("2026-")
    extension = verified.cohort.str.startswith("new_quote_")
    training = verified.signal_at.str.startswith("2025-")
    base = verified.loc[main | extension]
    benchmark = scores["results"]["combined_independent_2026"][payoff.BIAS_ADJUSTED]["btc_55_baseline"]["verified"]
    if (len(base) != benchmark["n"] or int(base.net_pct.gt(0.).sum()) != benchmark["wins"]
            or not np.isclose(base.net_pct.sum(), benchmark["sum_net_pct"], rtol=0., atol=1e-10)):
        raise ValueError("Sizing may not change any original qualifying position")
    fresh_paid = pd.DataFrame(review["settled_orders"])
    fresh_paid = fresh_paid.loc[fresh_paid.probability.ge(TARGET)].copy()
    fresh_paid["cohort"] = "additional_clock_holdout"
    reports = {"past_2025": verified.loc[training], "independent_2026": verified.loc[main], "quote_extension_2026": verified.loc[extension],
               "combined_independent_2026": base, "additional_clock_holdout": fresh_paid}
    reports = {key: chronicle(rows) for key, rows in reports.items()}
    chronicle(pd.concat([reports["combined_independent_2026"], reports["additional_clock_holdout"]], ignore_index=True))
    return reports, settings, {"payoff_sha256": sha256(raw).hexdigest(), "additional_clocks_sha256": sha256(outside).hexdigest()}


def chronicle(rows):
    book = rows.copy()
    for key in ("signal_at", "timestamp", "complete_at"):
        book[key] = pd.to_datetime(book[key], format="ISO8601")
    book = book.sort_values("timestamp", ignore_index=True)
    if (not np.isfinite(book[["net_pct", "probability", "expected_gain", "expected_loss"]]).all(axis=None)
            or not book.probability.ge(TARGET).all() or (book[["expected_gain", "expected_loss"]] < 0.).any(axis=None)
            or book.timestamp.shift(-1).lt(book.complete_at).any()
            or not (book.complete_at - book.timestamp).eq(pd.Timedelta(hours=4)).all()
            or not (book.timestamp - book.signal_at).eq(pd.Timedelta(minutes=5)).all()):
        raise ValueError("Sized orders must retain their exact funded, nonoverlapping four-hour entries")
    return book.assign(block_start=book.signal_at.dt.to_period("M").dt.start_time)


def risk_fields(book):
    loss = ((1. - book.probability) * book.expected_loss).clip(lower=.25)
    gain = book.probability * book.expected_gain
    return book.assign(loss_risk=loss, gain_to_loss=(gain / loss).clip(lower=.01))


def stake_choices(rows, cutoffs):
    scoped = list(rows[["market_regime", "verdict"]].itertuples(index=False, name=None))
    reference = {field: np.array([cutoffs[field][key]["cutoff"] for key in scoped]) for field in FIELDS}
    clip = lambda raw: np.clip(sizing.BASE * np.sqrt(raw), sizing.LOWER, sizing.UPPER)
    return rows.assign(equal=sizing.BASE, probability_size=clip(rows.probability / reference["probability"]),
                       inverse_downside=clip(reference["loss_risk"] / rows.loss_risk),
                       relative_gain_to_loss=clip(rows.gain_to_loss / reference["gain_to_loss"]))


def deferred_downside_budget(rows, keys):
    """Release cash saved on an earlier trade only to a lower-risk subsequent signal."""
    ordered = rows.sort_values("timestamp").assign(stake=sizing.BASE, equal_stake=sizing.BASE, paired=False)
    ordered["budget_pair"] = ordered.index.map(str)
    for _, block in ordered.groupby(keys, sort=False):
        donor = None
        for row in block.itertuples():
            if donor is None:
                if row.inverse_downside < sizing.BASE:
                    ordered.at[row.Index, "stake"] = row.inverse_downside
                    donor = row
            elif row.loss_risk < donor.loss_risk:
                ordered.at[row.Index, "stake"] = 2 * sizing.BASE - donor.inverse_downside
                ordered.at[row.Index, "budget_pair"] = str(donor.Index)
                ordered.loc[[donor.Index, row.Index], "paired"] = True
                donor = None
        if donor is not None:
            ordered.at[donor.Index, "equal_stake"] = donor.inverse_downside
    return ordered


def condition(rows, score, keys):
    if score == "deferred_inverse_downside":
        ordered = deferred_downside_budget(rows, keys)
    else:
        ordered = sizing.budget(rows, score, keys).sort_values("timestamp").copy()
        state = ordered.groupby(keys, sort=False)
        ordered["budget_pair"] = state.ngroup().astype(str) + "/" + (state.cumcount() // 2).astype(str)
    result = sizing.evaluate(ordered)
    pnl = ordered.net_pct * ordered.stake
    difference = ordered.net_pct * (ordered.stake - ordered.equal_stake)
    by_pair = ordered.groupby("budget_pair").size()
    best_profit = pnl.groupby(ordered.budget_pair).sum().idxmax() if len(by_pair) else None
    best_gain = difference.groupby(ordered.budget_pair).sum().idxmax() if len(by_pair) else None
    omitting_profit_pair = sizing.outcome(ordered.loc[ordered.budget_pair.ne(best_profit)]) if best_profit is not None else None
    omitting_improved_pair = sizing.outcome(ordered.loc[ordered.budget_pair.ne(best_gain)]) if best_gain is not None else None
    consistent = result["passes_55_and_equal_notional_profit"] and all(
        item["candidate"]["meets_55_and_positive_net_in_this_sample"] and item["net_delta_pct"] > 0.
        for item in (omitting_profit_pair, omitting_improved_pair))
    return {**result, "without_largest_profit_pair": omitting_profit_pair, "without_largest_improvement_pair": omitting_improved_pair,
            "passes_profit_and_outlier_checks": bool(consistent)}, ordered


def run():
    samples, settings, proofs = source()
    cutoff = payoff.ORIGIN.BEFORE_2026
    before = risk_fields(samples.pop("past_2025"))
    if before.empty or not before.complete_at.lt(cutoff).all():
        raise ValueError("Notional sizes must be based on forecast distributions observed before 2026")
    cutoffs = {field: context.prior_context_quantiles(before, field, .5) for field in FIELDS}
    results, records = {}, {}
    for scope, raw in samples.items():
        book = stake_choices(risk_fields(raw), cutoffs)
        results[scope], records[scope] = {}, {}
        for calendar, keys in GRIDS.items():
            measures, trades = {}, {}
            for rule in ("equal", "probability_size", "inverse_downside", "relative_gain_to_loss", "deferred_inverse_downside"):
                measures[rule], tape = condition(book, rule, keys)
                trades[rule] = payoff.JOINT.transfer.settlement.records(tape, TAPE_FIELDS)
            results[scope][calendar], records[scope][calendar] = measures, trades
        print(scope, {grid: {rule: (entry["pairs"], round(entry["candidate"]["sum_net_pct"], 3),
                                   round(entry["net_delta_pct"], 3), entry["passes_profit_and_outlier_checks"])
                             for rule, entry in entries.items()} for grid, entries in results[scope].items()}, flush=True)
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": proofs, "score_floor": TARGET,
                     "calibration_before_kst": cutoff.isoformat(), "prior_clocks": len(before),
                     "last_prior_settlement_kst": before.complete_at.max().isoformat(), "base_notional_fraction": sizing.BASE,
                     "min_notional_fraction": sizing.LOWER, "max_notional_fraction": sizing.UPPER,
                     "prior_medians": {field: {"/".join(key): value for key, value in items.items()} for field, items in cutoffs.items()},
                     "results": results, "entry_stakes": records,
                     "protocol": ("Lock every funded BTC-score entry, direction, fee, slippage and hold. Use pre-2026 scores to "
                                  "normalize each sizing input. Allocate the first stake when the first signal arrives and the remainder "
                                  "when the next arrives in the same budget group. Treat an unmatched last stake identically in the "
                                  "benchmark. The deferred rule only releases that remainder on a lower expected-downside signal in the "
                                  "same group. Compare equal notional, preserving the original unweighted wins. Check omitted months "
                                  "and omit the full budget pair when testing dependence on a large trade or improvement.")})


if __name__ == "__main__":
    run()
