"""Test admission by the expected funded payoff of earlier four-hour price analogs."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_score_agreement_replay as agreement
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


CURVE, ARCHIVE, REF, STUDY = agreement.CURVE, agreement.ARCHIVE, agreement.REF, agreement.STUDY
SEVERITY, CROSS = agreement.SEVERITY, agreement.CROSS
OUT = agreement.OUT.with_stem("score_entry_binance_candle_analog_net_gate_replay")
METHODS = ("positive_expected_net", "positive_after_omitting_each_training_month")
HISTORY = "earlier_2025"
LATER = "held_2026"


def conditional_ratios(known, offered, sign, withheld):
    past = known.loc[known.price_sign.eq(sign)]
    if len(past) < MIN_CALIBRATION:
        raise ValueError("Each four-hour price direction needs enough earlier funded analogs")
    realized_size = past.price_magnitude.to_numpy()
    log_returns = sign * CURVE.return_scale(offered).to_numpy()[:, None] * realized_size[None, :] / 100.
    ratios = np.exp(log_returns)
    if not np.isfinite(ratios).all():
        raise ValueError("Closed-hour volatility and earlier price magnitudes must imply finite analog price ratios")
    distance = (CURVE.analog_inputs(offered)[:, None, :] - CURVE.analog_inputs(past)[None, :, :]) ** 2
    same_regime = offered.market_regime.to_numpy()[:, None] == past.market_regime.to_numpy()[None, :]
    per_clock = 1. / past.groupby("signal_at").signal_at.transform("size").to_numpy()
    local = np.exp(-distance.sum(axis=2) / (2. * .6 ** 2)) * same_regime * per_clock
    include = np.column_stack([np.ones(len(past), dtype=bool), *(past.block_start.ne(month) for month in withheld)])
    mass = per_clock @ include
    if (mass < MIN_CALIBRATION).any():
        raise ValueError("The omitted-month forecasts must retain sufficient earlier analogs")
    pooled = ((ratios * per_clock) @ include) / mass
    return ((ratios * local) @ include + CURVE.ANALOG_SHRINKAGE * pooled) / (local @ include + CURVE.ANALOG_SHRINKAGE)


def project_net(known, offered):
    # Keep a common earlier-month universe so each scenario omits the same month from both directions.
    months = sorted(known.block_start.unique())
    withheld = [month for month in months if min(known.loc[known.block_start.ne(month) & known.price_sign.eq(side), "signal_at"].nunique()
                                                 for side in (-1, 1)) >= MIN_CALIBRATION]
    up, down = (conditional_ratios(known, offered, sign, withheld) for sign in (1., -1.))
    p_up = offered.prefill_price_up.to_numpy()[:, None]
    p_down = offered.prefill_price_down.to_numpy()[:, None]
    long = offered.verdict.eq("LONG")
    side = long.map({True: 1., False: -1.})
    carry = offered.sum_median_prior_rate.where(offered.schedule_status.eq("forecast"), 0.)
    funding = -100. * side * carry / (1. + side * CURVE.SLIP)

    def net(ratios):
        # Price payoff is affine in the exit-to-entry ratio under the fixed fee and slippage schedule.
        return np.column_stack([entry_returns(offered.verdict, 1., ratio)[1] + funding for ratio in ratios.T])

    up_net, down_net = net(up), net(down)
    flat_net = net(np.ones_like(up))
    expected = p_up * up_net + p_down * down_net + (1. - p_up - p_down) * flat_net
    return offered.assign(expected_net_pct=expected[:, 0],
                          lowest_expected_net_pct=expected.min(axis=1) if withheld == months and months else np.nan)


def variants(rated):
    return {name: rated.assign(probability=rated.probability.where(rated[column].gt(0.), -1.))
            for name, column in zip(METHODS, ("expected_net_pct", "lowest_expected_net_pct"), strict=True)}


def early_forecasts(year, terms):
    ready = year.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    parts, chronology = [], []
    for month, offered in year.groupby("block_start", sort=True):
        known = year.loc[ready.lt(month)]
        original = known.loc[~known.added_low_score]
        if min(original.loc[original.price_sign.eq(side), "signal_at"].nunique() for side in (1, -1)) < MIN_CALIBRATION:
            continue
        frozen = CURVE.forecast(original, offered.assign(cohort=HISTORY), terms=terms)[CURVE.CURVES[-1]]
        parts.append(project_net(known, frozen))
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[known.index].max().isoformat(),
                           "direction_fit": len(original), "payoff_fit": len(known), "scored": len(offered)})
    return pd.concat(parts).sort_index(), chronology


def additional_inputs(rows, report):
    needed = [*REF.KEYS, "relative4", "log_turnover"]
    requests = rows[[*REF.CLOCK, "contract", "ticker"]]
    features = STUDY.FRESH.score_features(requests, requests.iloc[:0][REF.CLOCK], since=REF.START)
    carry = pd.DataFrame(report["plan"]["funding_schedule"])
    carry["signal_at"] = pd.to_datetime(carry.signal_at, format="ISO8601")
    ready = rows.merge(features[needed], on=REF.KEYS, how="left", validate="one_to_one").merge(
        carry, on=REF.KEYS, how="left", validate="one_to_one")
    if (not np.isfinite(ready[needed[2:]]).all(axis=None) or ready.schedule_status.isna().any()
            or not rows[REF.KEYS].equals(ready[REF.KEYS])):
        raise ValueError("All additional contracts need the same closed-hour inputs and their original pre-fill carry forecasts")
    return ready


def loss_types(rows):
    lost = rows.net_pct.le(0.)
    opposite = rows.price_sign.ne(0.) & ~rows.direction_hit
    return {"wrong_direction_losses": int((lost & opposite).sum()), "right_direction_losses": int((lost & rows.direction_hit).sum()),
            "large_wrong_direction_losses": int((lost & opposite & rows.large_move).sum())}


def evaluate(book):
    groups = {}
    for name, trial in variants(book).items():
        comparison = CURVE.paired.compare(book, trial)
        fixed, selected = SEVERITY.matched_entries(book, trial, strata=SEVERITY.GROUPS)
        outcomes = {"all": {"fixed": loss_types(fixed), "trial": loss_types(selected)}}
        for state, side in selected.groupby(["market_regime", "verdict"]).groups:
            outcomes[f"{state}/{side}"] = {arm: loss_types(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)])
                                         for arm, rows in (("fixed", fixed), ("trial", selected))}
        groups[name] = {"outcomes": comparison, "matched_loss_types": outcomes}
    return groups


def run():
    _, year, later, independent, terms, prior, separate, hashes = agreement.sources()
    if len(year) != prior["evidence"]["expanded_fit"] or not (year.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Freeze both payoff and direction on paid 2025 closes before evaluating later candidates")
    with threadpool_limits(limits=2):
        earlier, chronology = early_forecasts(year, terms)
        candidates = later.assign(cohort=LATER)
        fixed, expanded = (CURVE.forecast(known, candidates, terms=terms)[CURVE.CURVES[-1]]
                           for known in (year.loc[~year.added_low_score], year))
        reference = prior["evidence"]["vs_unblended_cost_curve"][agreement.TRAINING.ALTERNATIVES[1]]["direction_same_contract"]
        agreement.check_directions(reference, fixed, expanded)
        held = project_net(year, fixed)
        extra = project_net(year, additional_inputs(independent[0], separate))
    original = pd.concat([earlier, held, extra.assign(cohort=LATER)], ignore_index=True)
    frames = {name: SEVERITY.admission_frames(original, revised) for name, revised in variants(original).items()}
    adaptive = ARCHIVE.observe(frames, LATER, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(),
                "latest_prior_settlement_kst": (year.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "training": chronology, "payoff_fit": len(year),
                "comparisons": {LATER: evaluate(held), extra.cohort.iat[0]: evaluate(extra)}, "adaptive_six_hours": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Freeze the 432-label direction and probability estimates. Use the separate 823-label fit for conditional "
                       "price magnitudes by market regime and closed-hour similarity. Apply the original fees, slippage and a funding "
                       "projection based on earlier payments. Check a positive expected payoff and a positive payoff after omitting "
                       "each prior month. Both models must use the same later contracts, four-hour timing and exact settlement costs."})
    for cohort, groups in evidence["comparisons"].items():
        for name, row in groups.items():
            results = row["outcomes"]["at_55_equal_month_regime_side_count"]
            print(cohort, name, [(results["all"][arm]["n"], results["all"][arm]["wins"],
                                   round(results["all"][arm]["sum_net_pct"], 3)) for arm in ("fixed", "trial")],
                  row["matched_loss_types"]["all"], "passes", [key for key, cell in results.items() if cell["passes"]], flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
