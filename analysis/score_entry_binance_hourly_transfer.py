"""Fit on earlier eligible hours and validate on unchanged Binance V3 entries."""
import argparse

import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
from score_entry_context_calibration import fit_intercept, offsets, weighted_windows
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_transfer.json"
SIDES = ("LONG", "SHORT")
EDGE_FLOORS = {"all_eligible_hours": {"LONG": 0., "SHORT": 0.},
               "half_edge_hours": {"LONG": .10, "SHORT": .25}}


def eligible_hours(rows, year):
    # Use one fixed 4h grid per ticker, so no two training labels reuse its future bars.
    on_grid = rows.ts.dt.hour.mod(4).eq(3)
    recent = (rows.age_d.ge(600) & rows.atr_pct.lt(3) & rows.r168.lt(50) & rows.price_matches & on_grid)
    long = rows.p_up.ge(.55) & rows.exp4.gt(0) & archive.long_filters(rows)
    short = rows.p_up.lt(.50) & rows.exp4.lt(0) & rows.mkt_r4.lt(1)
    picked = pd.concat([rows.loc[recent & long].assign(verdict="LONG"), rows.loc[recent & short].assign(verdict="SHORT")],
                       ignore_index=True)
    return archive.with_outcomes(picked, year).dropna(subset=["net_pct"])


def weight_fit(rows):
    weighted = weighted_windows(rows)
    model = archive.score_model(rows, sample_weight=weighted / weighted.mean()) if not rows.empty else None
    return model, {"outcomes": len(rows), "wins": int(rows.net_pct.gt(0).sum()), "window_weight": float(weighted.sum()),
                   "effective_sample": float(weighted.sum() ** 2 / weighted.pow(2).sum()) if len(weighted) else 0.,
                   "score_fitted": model is not None}


def transfer_calibration(calibration):
    return {side: fit_intercept(group.assign(logged_net=group.net_pct), 0.)
            for side, group in calibration.loc[calibration.probability.notna()].groupby("verdict")}


def apply_calibration(test, shift):
    known = test.probability.notna()
    result = test.copy()
    result.loc[known, "probability"] = expit(offsets(test.loc[known, "probability"]) + test.loc[known, "verdict"].map(shift).fillna(0.))
    return result


def fit_variant(training, floors, strict):
    estimates, support = {}, {}
    for side in SIDES:
        sample = training.loc[training.verdict.eq(side) & training.edge.ge(floors[side])]
        estimates[side], support[side] = weight_fit(sample)
    calibration = archive.predict(strict[2023], estimates)
    raw_criteria = archive.cuts(calibration)
    shift = transfer_calibration(calibration)
    calibrated = apply_calibration(calibration, shift)
    criteria = archive.cuts(calibrated)
    independent = {}
    for year in (2024, 2025):
        test = archive.predict(strict[year], estimates)
        independent[year] = {
            "hourly_score": archive.test_scores(test, raw_criteria),
            "entry_calibrated_score": archive.test_scores(apply_calibration(test, shift), criteria),
        }
    return {"training": support, "entry_log_odds_shift": shift, "frozen_cuts": criteria,
            "strict_calibration_2023": archive.test_scores(calibrated, criteria), "independent": independent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    strict, auxiliary, coverage = {}, [], {}
    with threadpool_limits(limits=4):
        for year in archive.FORECASTS:
            if year <= 2022:
                panel = archive.archive_panel(year)
                strict[year], coverage[year] = archive.year_events(year, panel=panel)
                auxiliary.append(eligible_hours(panel[1], year))
                print(year, "hourly training", auxiliary[-1].verdict.value_counts().to_dict(), flush=True)
                del panel
            else:
                strict[year], coverage[year] = archive.year_events(year)
                print(year, "strict candidates", coverage[year]["settled_by_direction"], flush=True)
        training = pd.concat(auxiliary, ignore_index=True)
        assert training.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        assert strict[2023].complete_at.lt(pd.Timestamp("2024-01-01")).all()
        variants = {name: fit_variant(training, floors, strict) for name, floors in EDGE_FLOORS.items()}
    write_json(OUTPUT, {
        "stage": "archive_research_only", "target_win_rate": archive.TARGET, "fee_per_side": archive.FEE,
        "slippage_per_side": archive.SLIP, "edge_floors": EDGE_FLOORS, "coverage": coverage,
        "protocol": "Apply the same archived Binance V3 entry cohort, five-state reconstruction, confirmed hourly quotes and costs as the archive audit. Train separate 4h profit classifiers using eligible 2021-2022 hourly observations on a fixed four-hour grid, preserving the other long and short criteria but using weaker edge requirements only for training. Weight each four-hour bucket equally within each direction. Fit a shrunk direction-specific calibration intercept on 2023 strict signals, with the state and direction admission thresholds also chosen only in 2023. Freeze all parameters, and compare against raw V3 ranking at matched counts on the original strict, unmodified 2024 and 2025 entries.",
        "scope": "Additional historical model inputs from completed candles, not records of trades. Does not alter collector scoring, live entry rules, or execution.",
        "variants": variants,
    })
    for variant, results in variants.items():
        for year, methods in results["independent"].items():
            for method, check in methods.items():
                print(variant, year, method, [(name, p["all"]["n"], p["all"]["wins"],
                      round(p["all"]["sum_net_pct"], 2)) for name, p in check["policies"].items()], flush=True)


if __name__ == "__main__":
    main()
