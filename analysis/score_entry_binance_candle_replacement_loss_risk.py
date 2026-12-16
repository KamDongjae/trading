"""Compare four-hour contract replacements using losses estimated before each fill."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_refitted_candidate_pool as pool
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


earlier, BASE, REF, STUDY, cross = pool.earlier, pool.BASE, pool.REF, pool.STUDY, pool.cross
REPLAY = earlier.REPLAY
OUT = pool.OUT.with_stem("score_entry_binance_candle_replacement_loss_risk")
HOUR = pd.Timedelta(hours=1)
LOOKBACK = pd.Timedelta(days=42)
MIN_WINDOWS = 42
DEEP_NET = -8.
AMOUNT_CAP = 25.
CONTROL, PAYOUT, GUARD = "registered", "expected_net_replacement", "lower_loss_replacement"
RETENTION = (.75, .50)
IDENTITY = [*REF.KEYS, "verdict"]
TAPE = ("prior_paid_win", "prior_gain", "prior_loss", "prior_deep_excess", "signed_four_hour", "history_windows")


def inputs():
    _, terms, controls, stored, hashes, _, old, _ = pool.inputs()
    raw = pool.OUT.read_bytes()
    report = json.loads(raw)
    expanded = pool.verify(report, terms, controls, hashes)
    if (report["status"] != "historical_validation" or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]
            or report["quote_coverage"]["missing_exact"]
            or (terms["fee_per_side"], terms["slippage_per_side"]) != (FEE, SLIP)
            or report["evidence"]["broader_paid_win_upper_bound"]["all"]["remaining_wins_needed_even_with_hindsight"] <= 0):
        raise ValueError("Preserve the fully settled previous choices and their known portfolio upper bound")
    earlier.merge_receipts(stored, report["new_exact_receipts"])
    priced = cross.depth.leaders.receipt_rows(list(stored.values()))
    reference = expanded[pool.RAW]
    alternatives = pd.concat([*old.values(), *expanded.values()], ignore_index=True).drop_duplicates(IDENTITY)
    side = alternatives.signal_at.map(reference.set_index("signal_at").verdict)
    same = alternatives.loc[alternatives.verdict.eq(side)]
    paid = (earlier.price_first.depth.price_choices({CONTROL: reference, "pool": same}, priced))
    if any(frame.net_pct.isna().any() for frame in paid.values()):
        raise ValueError("Only examine earlier preselected, fully verified candidate returns")
    known, prior_hashes = confidence.training_book()
    prior_losses = report["evidence"]["replacement_costs"][pool.TWO_SIDED]["largest_adverse_replacements"]
    return known, paid[CONTROL], paid["pool"], terms, {**hashes, **prior_hashes, pool.OUT.name: sha256(raw).hexdigest()}, prior_losses


def hourly_payoffs(bars, side):
    index = bars.index
    contiguous = index.to_series().diff(3).eq(3 * HOUR)
    start = bars.open.shift(3).where(contiguous & bars.close.rolling(4).count().eq(4))
    gross, paid = entry_returns(pd.Series(side, index=index), start, bars.close)
    return pd.DataFrame({"gross": gross, "paid": paid}, index=index).dropna().shift(freq=HOUR)


def recent_measurements(tape, signal):
    eligible = tape.loc[tape.index.hour % 4 == signal.hour % 4]
    recent = eligible.loc[(eligible.index >= signal - LOOKBACK) & (eligible.index <= signal), "paid"]
    current = tape["gross"].get(signal, np.nan)
    if len(recent) < MIN_WINDOWS or not np.isfinite(current):
        return (np.nan,) * len(TAPE)
    wins = recent.loc[recent.gt(0.)]
    losses = -recent.loc[recent.le(0.)]
    return ((len(wins) + .5) / (len(recent) + 1.),
            float((wins.clip(upper=AMOUNT_CAP).sum() + 2.) / (len(wins) + 1.)),
            float((losses.clip(upper=AMOUNT_CAP).sum() + 2.) / (len(losses) + 1.)),
            float((DEEP_NET - recent).clip(lower=0., upper=AMOUNT_CAP).mean()), float(current), len(recent))


def features(book):
    directory = cross.dense.market.ROTATION.ARCHIVE.ROOT / "history_binance"
    work = book.reset_index(drop=True)

    def measure(item):
        ticker, rows = item
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return []
        bars = cross.dense.market.bars(path)
        series = {side: hourly_payoffs(bars, side) for side in rows.verdict.unique()}
        return [(row.Index, *recent_measurements(series[row.verdict], row.signal_at)) for row in rows.itertuples()]

    with ThreadPoolExecutor(max_workers=4) as workers:
        records = [result for group in workers.map(measure, work.groupby("ticker")) for result in group]
    tape = pd.DataFrame(records, columns=["row", *TAPE]).set_index("row")
    return work.join(tape, validate="one_to_one")


def design(rows, _=False):
    return np.column_stack([np.ones(len(rows)), rows.verdict.eq("LONG"),
        *(rows.market_regime.eq(state) for state in confidence.REGIMES), (rows.prior_paid_win - .5) * 4.,
        np.log(rows.prior_gain / rows.prior_loss).clip(-2., 2.), np.log1p(rows.prior_deep_excess),
        np.tanh(rows.signed_four_hour / 5.)])


def fit(known):
    if not (known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Only earlier exact four-hour cashflows may calibrate the loss model")
    win = known.net_pct.gt(0.)
    if min(win.sum(), (~win).sum()) < MIN_CALIBRATION:
        raise ValueError("Both funded outcomes require verified earlier support")
    probability = BASE.regularized_adjustment(known, win, "prior_paid_win", False, design_matrix=design)
    weights = weighted_windows(known)
    amounts = {}
    for good, amount in ((True, "prior_gain"), (False, "prior_loss")):
        sample = known.loc[win.eq(good)]
        ratio = sample.net_pct.abs().clip(upper=AMOUNT_CAP).div(sample[amount]).clip(upper=6.)
        amounts[good] = Ridge(alpha=16.).fit(design(sample), ratio, sample_weight=weights.loc[sample.index])
    return probability, amounts


def forecast(rows, fitted):
    covered = rows[list(TAPE)].notna().all(axis=1)
    offers = rows.loc[covered]
    strength = offers.price_up_probability.where(offers.verdict.eq("LONG"), offers.price_down_probability)
    vectors = design(offers)
    beta, amounts = fitted
    paid = np.minimum(expit(logit(offers.prior_paid_win) + vectors @ beta), strength)
    gain = offers.prior_gain * amounts[True].predict(vectors).clip(.10, 6.)
    loss = offers.prior_loss * amounts[False].predict(vectors).clip(.10, 6.)
    risk = (1. - paid) * loss
    return offers.assign(paid_win_estimate=paid, expected_loss_contribution=risk, expected_net=paid * gain - risk)


def replacement_policies(fixed, priced):
    reference = priced.merge(fixed[IDENTITY].reset_index(drop=True), on=IDENTITY, validate="one_to_one")
    baselines = reference.set_index("signal_at")[["expected_net", "expected_loss_contribution", "paid_win_estimate"]]
    competing = priced.join(baselines.add_prefix("base_"), on="signal_at", validate="many_to_one")
    better = competing.loc[competing.expected_net.gt(competing.base_expected_net)]
    guarded = (better.expected_loss_contribution.le(better.base_expected_loss_contribution)
               & better.paid_win_estimate.ge(better.base_paid_win_estimate))
    arms = {}
    for label, rows in ((PAYOUT, better), (GUARD, better.loc[guarded])):
        ordered = (rows.sort_values(["signal_at", "expected_net", "contract"], ascending=[True, False, True])
                   .drop_duplicates("signal_at").set_index("signal_at", drop=False))
        arms[label] = pd.concat([fixed.loc[~fixed.signal_at.isin(ordered.signal_at)], ordered]).sort_index()
    return arms


def compare_selected(fixed, chosen):
    matched = BASE.take_budget(fixed.reset_index(drop=True), chosen.reset_index(drop=True), "probability")
    return {**pool.vintage.matched(matched, chosen),
            "deep_losses_avoided": int(matched.net_pct.le(DEEP_NET).sum() - chosen.net_pct.le(DEEP_NET).sum())}


def rank_retained(rows, proportion):
    ranked = (rows.loc[rows.expected_net.notna()].reset_index(drop=True)
              .sort_values(["expected_net", "signal_at", "contract"], ascending=[False, True, True]))
    context = ranked.groupby(REPLAY.GROUPS)
    quota = np.ceil(context.expected_net.transform("size") * proportion)
    return ranked.loc[context.cumcount().lt(quota)]


def report_group(fixed, trial, eligible):
    compare = earlier.compare(fixed, trial)
    avoid = int(fixed.net_pct.le(DEEP_NET).sum() - trial.net_pct.le(DEEP_NET).sum())
    chosen = trial.loc[trial.paid_win_estimate.ge(TARGET) & trial.expected_net.gt(0.)]
    return {"covered_original_clocks": len(eligible), "fixed_budget": {**compare, "deep_losses_avoided": avoid},
            "selective_55": compare_selected(fixed, chosen),
            "fixed_fraction_diagnostic": {f"{proportion:.2f}": compare_selected(fixed, rank_retained(trial, proportion))
                                          for proportion in RETENTION}}


def review_prior_losses(cases, forecasts, arms):
    rows = []
    score_keys = ("paid_win_estimate", "expected_loss_contribution", "expected_net")
    index = forecasts.set_index(IDENTITY)
    for trade in cases:
        signal = pd.Timestamp(trade["signal_at"])
        fixed = (signal, trade["original_contract"], trade["original_side"])
        alternative = (signal, trade["contract"], trade["new_side"])
        forecast = {label: {key: float(index.at[position, key]) for key in score_keys} if position in index.index else None
                    for label, position in (("original", fixed), ("previous_replacement", alternative))}
        chosen = {label: arms[label].at[signal, "contract"] for label in arms}
        rows.append({**trade, "prefill_estimates": forecast, "replayed_candidates": chosen})
    return rows


def run():
    known, fixed, candidates, terms, hashes, prior_losses = inputs()
    training = features(known).dropna(subset=list(TAPE))
    coverage = features(candidates)
    priced = forecast(coverage, fit(training))
    submitted = priced.set_index(IDENTITY)[["paid_win_estimate", "expected_net"]]
    reference = (fixed.reset_index(drop=True).join(submitted, on=IDENTITY, validate="one_to_one")
                 .set_index("signal_at", drop=False))
    actions = replacement_policies(reference, priced)
    scope = {"all": fixed, **dict(pool.vintage.refit.scopes(fixed)),
             **{f"calendar/{name}": rows for name, rows in fixed.groupby("cohort")}}
    results = {key: {mode: report_group(rows, trial.loc[rows.index], reference.loc[rows.index].dropna(subset=["paid_win_estimate"]))
                     for mode, trial in actions.items()} for key, rows in scope.items()}
    evidence = {"earlier_fit_positions": len(training), "earliest_fit_signal_kst": training.signal_at.min().isoformat(),
                "latest_fit_receipt_kst": (training.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "scored_candidate_actions": len(priced), "offered_candidate_actions": len(coverage),
                "candidate_win_estimate_max": float(priced.paid_win_estimate.max()), "results": results,
                "readback_of_previous_large_replacement_losses": review_prior_losses(prior_losses, priced, actions)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                    "scope": ("Estimate historical side-specific gains, losses and severe loss burden using only four-hour "
                               "candles already closed at each signal. Calibrate win and payoff amounts on funding-inclusive 2025 "
                               "outcomes and freeze them before 2026. Revisit the sealed candidate union at original clocks and "
                               "sides without repricing. Compare expected-payoff replacements with a guard that requires no increase "
                               "in projected loss contribution and no decrease in expected win probability. Separately test a "
                               "55-point positive-payoff admission subset and retrospective 75% and 50% expected-payoff ranks "
                               "at the same month, regime and side counts. The retrospective ranks do not define a live cutoff.")})
    for label, result in results["all"].items():
        paid = result["fixed_budget"]["trial"]
        entered = result["selective_55"]["trial"]
        print(label, paid["wins"], "/", paid["n"], "fixed-slot wins; changed",
              result["fixed_budget"]["different_actions"], "delta", round(result["fixed_budget"]["net_delta_pct_points"], 3),
              "pp; 55-point portfolio", entered["wins"], "/", entered["n"], flush=True)
if __name__ == "__main__":
    run()
