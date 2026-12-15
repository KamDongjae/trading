"""Calibrate Binance funding probabilities against causal changes in hourly volatility."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_direct_outcomes as direct
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_refresh_timing as timing
import score_entry_binance_candle_funding_severe_risk as risk
from score_entry_context_calibration import fit_intercept, offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


PLAN = direct.PLAN
RANK = direct.rank
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_relative_volatility.json")
SHOCK = 1.25
HOUR = pd.Timedelta(hours=1)
FIELDS = ("contract_volatility", "market_volatility")
MODES = ("existing", "component_calibration", *FIELDS)


def closed_ratio(bars):
    hourly = bars.asfreq("1h")
    close = hourly.close.where(hourly.close.gt(0.) & hourly.volume.gt(0.))
    volatility = np.log(close).diff().rolling(24, min_periods=20).std()
    reference = volatility.shift(24).rolling(168, min_periods=96).median()
    return volatility.div(reference.where(reference.gt(0.)))


def band(ratio):
    return pd.Series(np.select([ratio.isna(), ratio.le(1 / SHOCK), ratio.ge(SHOCK)],
                               ["unavailable", "quiet", "turbulent"], default="normal"), index=ratio.index)


def market_ratio(latest_year):
    archive = PLAN.TWO.movement.archive
    bars = pd.concat([archive.history(year, "BTC")[["close", "volume"]] for year in (2023, latest_year)])
    return closed_ratio(bars.loc[~bars.index.duplicated(keep="last")].sort_index())


def attach_volatility(rows):
    market = market_ratio(int(rows.signal_at.dt.year.max()))

    def before_entry(bars, proposals):
        end = proposals.signal_at - HOUR
        return pd.DataFrame({"contract_volatility": closed_ratio(bars).reindex(end).to_numpy()}, index=proposals.index)

    features = risk.contract_history(rows, readback=before_entry, fields=("contract_volatility",))
    # The BTC feature can exist even when the contract's hourly archive does not.
    features["market_volatility"] = market.reindex(features.signal_at - HOUR).to_numpy()
    return features.assign(**{f"{field}_band": band(features[field]) for field in FIELDS})


def recalibrate(history, offered, field, label):
    same_month = pd.concat([history, offered])
    fitted, receipt = components.fit_component(history, field, label, same_month)
    expected = fitted.loc[offered.index]
    past = history.assign(probability=fitted.loc[history.index], logged_net=history[label].astype(int))
    scores = {"component_calibration": expected}
    evidence = {"component_fit": receipt}
    for source in FIELDS:
        group_field = f"{source}_band"
        biases = {}
        for name, group in past.loc[past[group_field].ne("unavailable")].groupby(group_field):
            weight = float(weighted_windows(group).sum())
            # Local residuals are pooled across contexts, after removing the earlier regime/origin effect.
            shift = fit_intercept(group, 0.) if weight >= MIN_CALIBRATION and group.logged_net.nunique() == 2 else 0.
            biases[name] = {"effective_windows": weight, "log_odds_adjustment": shift}
        shift = offered[group_field].map({k: v["log_odds_adjustment"] for k, v in biases.items()}).fillna(0.)
        scores[source] = pd.Series(expit(offsets(expected) + shift), index=expected.index).where(shift.ne(0.), expected)
        evidence[source] = biases
    return scores, evidence


def walk(rows):
    frames, evidence = [], []
    for month, offered in rows.groupby("block_start", sort=True):
        history = rows.loc[rows.complete_at.lt(month) & rows.signal_at.ge(month - components.LOOKBACK)]
        p_move, movement = recalibrate(history, offered, "p_cost_move", "move")
        q_long, direction = recalibrate(history.loc[history.move], offered, "long_share", "long_win")
        p_move["existing"], q_long["existing"] = offered.p_cost_move, offered.long_share
        columns = {}
        for name in MODES:
            p, q = p_move[name], q_long[name]
            if not p.between(0., 1.).all() or not q.between(0., 1.).all():
                raise ValueError("Volatility calibration must preserve valid cost and direction probabilities")
            columns.update({f"{name}_long_net_win": p * q, f"{name}_short_net_win": p * (1. - q),
                            f"{name}_neither_net_win": 1. - p})
        latest = history.complete_at.max()
        frames.append(offered.assign(**columns))
        evidence.append({"month_kst": month.isoformat(), "latest_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "cost_sized_movement": movement, "long_win_given_movement": direction})
    return pd.concat(frames), evidence


def observed_by_band(rows):
    selected = RANK.BOOK(RANK.best(direct.prospective_actions(rows, "existing"), "probability"))
    selected = selected.assign(score_band=pd.cut(selected.probability, [0, .45, .55, .65, np.nextafter(1., 2.)], right=False))
    return {field: {f"{score}/{volatility}": observed_target(group.net_pct) for (score, volatility), group in
                    selected.groupby(["score_band", f"{field}_band"], observed=True)} for field in FIELDS}


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, original, reference, counts = overlap.references(proposal_cache)
    baseline = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if baseline["source_sha256"] != hashes["funding_sha256"] or weekly["reference_sha256"] != hashes["funding_sha256"]:
        raise ValueError("Both benchmarks must reproduce the registered funding forecasts")
    sources = []
    for year, control in sorted(original.items()):
        cached = overlap.cached_proposals(expanded_cache, year, hashes)
        if cached is None:
            raise ValueError(f"Missing paired forecasts for {year}")
        overlap.verify_proposals(cached["proposals"], control, counts[str(year)], year)
        sources.append(direct.inputs(cached["proposals"]))
    ledger = pd.concat(sources)
    if not ledger.index.is_unique:
        raise ValueError("The forecast archive repeats an origin at a single clock")
    featured = attach_volatility(ledger)
    availability = featured[list(FIELDS)].notna().groupby(featured.signal_at.dt.year).agg(["sum", "size"])
    clean = {str(year): {name: {"covered": int(row[name, "sum"]), "total": int(row[name, "size"])} for name in FIELDS}
             for year, row in availability.iterrows()}
    print("Hour-volatility coverage", clean, flush=True)
    forecast, receipts = walk(featured)
    results = {}
    for year, rows in forecast.groupby(forecast.signal_at.dt.year):
        arms = direct.compare(rows, baseline["forecasts"][year], weekly["results"][str(year)], reference[str(year)], year, modes=MODES)
        results[str(year)] = {"results": arms, "unchanged_scores_by_volatility_band": observed_by_band(rows)}
        for name, evidence in arms.items():
            summary = evidence["both_sides_55_and_wick"]["portfolio"]
            print(year, name, summary["n"], summary["wins"], round(summary["sum_net_pct"], 2),
                  "4h outcome Brier", round(evidence["same_proposal_quality"]["three_class_brier"], 4), flush=True)
    original_weekly = direct.original_weekly(forecast, weekly, modes=MODES)
    write_json(OUTPUT, {"references": hashes, "hour_volatility_coverage": clean, "monthly_evidence": receipts, "results": results,
                        "original_calendar_adaptive_weekly": original_weekly, "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Calibrate the frozen movement probability and conditional direction separately using positive slopes. "
                                     "Compare additional log-odds corrections from contract or BTC volatility measured on the last 24 "
                                     "closed one-hour returns versus the median rolling volatility of the preceding seven days. "
                                     "The prior volatility windows end at least 24 hours earlier. Volatility tier corrections use only "
                                     "settlements before the month and back off when coverage or evidence is insufficient. Keep the "
                                     "same net price outcomes, 55% probability floor, costs and one-position execution. Report same-"
                                     "instrument score ordering and repeat the weekly rule fit for each model on the original calendar.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
