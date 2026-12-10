"""Hold the hourly transfer score fixed and test admission on archived 2026 entries."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_transfer as transfer
from score_entry_net_policy_audit import CUTS, MIN_CALIBRATION, STATES, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_2026.json"
FORECAST_DIRECTORY_FILE = archive.CACHE / "binance_forecast_cache_directory.json"


def forecast_directory():
    if not FORECAST_DIRECTORY_FILE.is_file():
        return archive.CACHE
    settings = json.loads(FORECAST_DIRECTORY_FILE.read_text(encoding="utf-8-sig"))
    directory = Path(settings["directory"])
    if not directory.is_absolute():
        raise ValueError("The archived forecast cache directory must be an absolute path")
    return directory


FORECAST_2026 = forecast_directory() / "binance_v3_preds_1-300_v2.pkl"


def disjoint(rows, *, score="probability"):
    """Select the next observable best candidate while a single 4h slot is free."""
    order = rows.sort_values(["timestamp", score, "ticker"], ascending=[True, False, True])
    free_at = None
    chosen = []
    for row in order.itertuples():
        if free_at is None or row.timestamp >= free_at:
            chosen.append(row.Index)
            free_at = row.complete_at
    return rows.loc[chosen]


def robust_cut(history):
    choices = []
    for cut in CUTS:
        kept = history.loc[history.probability.ge(cut)]
        months = kept.block_start.unique()
        if len(kept) < MIN_CALIBRATION or len(months) < 2 or not target_hit(kept.net_pct):
            continue
        spaced = disjoint(kept)
        if len(spaced) < MIN_CALIBRATION or not target_hit(spaced.net_pct):
            continue
        omissions = [kept.loc[kept.block_start.ne(month), "net_pct"] for month in months]
        if all(target_hit(net) for net in omissions):
            choices.append((len(kept), min(float(net.mean()) for net in omissions), float(cut), len(spaced)))
    if not choices:
        return None
    n, worst, cut, nonoverlap = max(choices)
    return {"cut": cut, "calibration_entries": n, "nonoverlapping_calibration_entries": nonoverlap,
            "worst_omitted_month_mean_pct": worst}


def refreshed_cuts(history):
    result = {}
    for side in transfer.SIDES:
        directional = history.loc[history.verdict.eq(side)]
        side_cut = robust_cut(directional)
        result[side] = {}
        for state in STATES:
            local = directional.loc[directional.market_regime.eq(state)]
            state_cut = robust_cut(local)
            contradiction = (side_cut is not None and len(local) >= MIN_CALIBRATION and not target_hit(
                local.loc[local.probability.ge(side_cut["cut"]), "net_pct"]))
            choice = state_cut or (None if contradiction else side_cut)
            result[side][state] = {"source": "state_and_side" if state_cut else ("side" if choice else "unsupported"),
                                   "state_samples": len(local), "side_samples": len(directional),
                                   **(choice if choice else {"cut": None})}
    return result


def allocation(rows):
    one = disjoint(rows)
    strongest_edge_at_same_time = rows.loc[rows.timestamp.isin(one.timestamp)].sort_values(
        ["timestamp", "edge", "ticker"], ascending=[True, False, True]).drop_duplicates("timestamp")
    assert strongest_edge_at_same_time.timestamp.tolist() == one.sort_values("timestamp").timestamp.tolist()
    return {"allocated": archive.summary(one), "old_edge_at_same_time": archive.summary(strongest_edge_at_same_time)}


def diagnose(rows, criteria, latest):
    thresholds = pd.Series([criteria[s][m]["cut"] for s, m in zip(rows.verdict, rows.market_regime)],
                           index=rows.index, dtype=float)
    selections = {"fixed_55": rows.loc[rows.probability.ge(TARGET)],
                  "adaptive_fixed_fallback": rows.loc[rows.probability.ge(thresholds.fillna(TARGET))],
                  "adaptive_evidence_only": rows.loc[rows.probability.ge(thresholds)]}
    report = archive.test_scores(rows, criteria)
    return {"historical_score_check": report,
            "disjoint_4h": {name: allocation(chosen) for name, chosen in selections.items()},
            "latest_available_month": {name: observed_target(chosen.loc[chosen.block_start.eq(latest), "net_pct"])
                                      for name, chosen in selections.items()},
            "concentration_by_state_side": {name: archive.regime_concentration(chosen)
                                             for name, chosen in selections.items()}}


def evaluate(training, floors, strict):
    models, support = {}, {}
    for side in transfer.SIDES:
        sample = training.loc[training.verdict.eq(side) & training.edge.ge(floors[side])]
        models[side], support[side] = transfer.weight_fit(sample)
    raw_2023 = archive.predict(strict[2023], models)
    shift = transfer.transfer_calibration(raw_2023)
    from_2023 = archive.cuts(transfer.apply_calibration(raw_2023, shift))
    history = pd.concat([strict[y] for y in (2024, 2025)], ignore_index=True)
    assert history.complete_at.lt(pd.Timestamp("2026-01-01")).all()
    history = transfer.apply_calibration(archive.predict(history, models), shift)
    refreshed = refreshed_cuts(history)
    test = transfer.apply_calibration(archive.predict(strict[2026], models), shift)
    latest = test.block_start.max()
    return {"training": support, "entry_log_odds_shift_2023": shift, "cuts_2023": from_2023,
            "calibration_2024_2025": len(history), "cuts_2024_2025": refreshed,
            "score_order_2026": {score: score_win_order(test, score, archive.CONTEXT)
                                 for score in ("edge", "probability")},
            "latest_available_month": latest.isoformat() if pd.notna(latest) else None,
            "frozen_2023": diagnose(test, from_2023, latest), "refreshed_before_2026": diagnose(test, refreshed, latest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    strict, coverage, examples = {}, {}, []
    with threadpool_limits(limits=4):
        for year in (*archive.FORECASTS, 2026):
            panel = archive.archive_panel(year, forecast_path=FORECAST_2026 if year == 2026 else None)
            strict[year], coverage[year] = archive.year_events(year, panel=panel)
            coverage[year]["first_forecast_bar_kst"] = panel[0].ts.min().isoformat()
            coverage[year]["last_forecast_bar_kst"] = panel[0].ts.max().isoformat()
            if year <= 2022:
                examples.append(transfer.eligible_hours(panel[1], year))
            del panel
            print(year, coverage[year]["settled_by_direction"], flush=True)
        train = pd.concat(examples, ignore_index=True)
        assert train.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        assert strict[2023].complete_at.lt(pd.Timestamp("2024-01-01")).all()
        assert strict[2026].timestamp.ge(pd.Timestamp("2026-01-01")).all()
        results = {method: evaluate(train, floors, strict) for method, floors in transfer.EDGE_FLOORS.items()}
    write_json(OUTPUT, {
        "stage": "archive_research_only", "target_win_rate": TARGET, "fee_per_side": archive.FEE,
        "slippage_per_side": archive.SLIP, "coverage": coverage,
        "protocol": "Reproduce the 2021-2022 hourly models and 2023 probability calibration. Compare the unchanged cuts with cuts fitted only on observed 2024-2025 strict reconstructed entries. Refresh candidates must meet 55 percent and positive net in both the full and a time-disjoint selection, with at least twelve in that disjoint selection, and must meet both performance targets after removing any one earlier month from the full selected cohort. Reuse the 2023-fitted models for both approaches, and apply all cuts without retuning to the available 2026 archive. In the single-slot comparison, reserve the slot until the previously accepted 4h trade is complete. The old edge control selects from the same admitted set at exactly the same times.",
        "scope": "Archive-derived Binance V3 signals and hourly fills. The local contract catalog is incomplete for formerly listed symbols. No leverage, funding, live orders, or between-bar price assumptions.",
        "variants": results,
    })
    for name, variant in results.items():
        for method in ("frozen_2023", "refreshed_before_2026"):
            item = variant[method]
            print(name, method, [(policy, p["all"]["n"], p["all"]["wins"], round(p["all"]["sum_net_pct"], 2))
                  for policy, p in item["historical_score_check"]["policies"].items()], flush=True)


if __name__ == "__main__":
    main()
