"""Select positioning or price scores using only earlier funded forecasts and outcomes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_positioning_score as study
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


AUDIT, MODEL = study.AUDIT, study.MODEL
OUT = study.OUT.with_stem("score_entry_binance_candle_funded_positioning_selection")
KEYS = ["signal_at", "contract"]
PROBABILITIES = ["p_long", "p_short", "p_neither"]
CONTROL = "frozen_price"


def candidate_scores(original, independent, metrics):
    archives, tests = {}, {}
    for lag in study.metrics.LAGS:
        ordinary = study.annotate(original, metrics, lag).loc[lambda rows: rows.known & rows.metrics_verified]
        alternate = study.annotate(independent, metrics, lag).loc[lambda rows: rows.known & rows.metrics_verified]
        archive, _ = study.walk(ordinary, ordinary)
        held, _ = study.walk(ordinary, alternate)
        delay = int(lag.total_seconds() / 60)
        archives[delay], tests[delay] = archive, held

    def match(banks):
        first = banks[15]
        both = study.consensus(first[study.MODES[2]], banks[30][study.MODES[2]])
        values = {CONTROL: first[study.MODES[0]], "calibrated_price": first[study.MODES[1]],
                  "positioning_15m": first[study.MODES[2]], "positioning_30m": banks[30][study.MODES[2]],
                  "both_delays": both}
        clocks = pd.MultiIndex.from_frame(both[KEYS])
        return {name: table.set_index(KEYS, drop=False).reindex(clocks).reset_index(drop=True) for name, table in values.items()}

    return match(archives), match(tests)


def trades(rows):
    possible = MODEL.actions(rows)
    return MODEL.allocate(possible.loc[possible.probability.ge(TARGET)])


def evidence(scores):
    positions = trades(scores)
    if len(positions) < MIN_CALIBRATION:
        return {"funded_entries": observed_target(positions.net_pct), "passed": False, "worst_monthly_omission_net_pct": None}
    fit = study.ordering.transfer.reliability(positions)
    return {"funded_entries": fit["portfolio"], "passed": fit["passes_55_profit_and_omissions"],
            "worst_monthly_omission_net_pct": min((k["sum_net_pct"] for k in fit["omit_month"].values()), default=None)}


def best(candidates):
    return max((name for name, row in candidates.items() if row["passed"]), default=None,
               key=lambda name: (candidates[name]["worst_monthly_omission_net_pct"], candidates[name]["funded_entries"]["n"], name))


def rules(archives, boundary):
    settled = {name: AUDIT.recent(model, boundary) for name, model in archives.items()}
    pooled = {name: evidence(points) for name, points in settled.items()}
    local = {regime: {name: evidence(points.loc[points.market_regime.eq(regime)]) for name, points in settled.items()}
             for regime in study.holdout.STATES}
    last = settled[CONTROL].complete_at.max()
    return {regime: best(models) for regime, models in local.items()}, best(pooled), local, pooled, last


def dispatch(archive, target, period, decision_cache):
    control = target[CONTROL]
    dates = control.block_start if period == "month" else control.signal_at.dt.to_period("W-SUN").dt.start_time
    outputs = {"regime_only": [], "regime_with_pooled_fallback": []}
    receipts = []
    for boundary, batch in control.groupby(dates, sort=True):
        if boundary not in decision_cache:
            decision_cache[boundary] = rules(archive, boundary)
        local, pooled, local_evidence, pooled_evidence, latest = decision_cache[boundary]
        applied = {}
        for regime, proposals in batch.groupby("market_regime", sort=True):
            model = local[regime]
            fallback = model or pooled
            applied[regime] = {"local_model": model, "local_or_pooled_model": fallback,
                               "contract_clocks": len(proposals), "past_regime_evidence": local_evidence[regime]}
            for policy_name, selected in (("regime_only", model), ("regime_with_pooled_fallback", fallback)):
                if selected is not None:
                    chosen = target[selected].loc[proposals.index]
                    if not chosen[KEYS].equals(proposals[KEYS]):
                        raise ValueError("Selecting a regime model may not replace an original contract or clock")
                    outputs[policy_name].append(chosen.assign(selected_model=selected))
        receipts.append({"boundary_kst": boundary.isoformat(), "latest_prior_exit_kst": latest.isoformat() if pd.notna(latest) else None,
                         "regime_decisions": applied, "pooled_evidence": pooled_evidence})
    return {name: pd.concat(rows) if rows else control.iloc[:0].assign(selected_model=pd.Series(dtype=str))
            for name, rows in outputs.items()}, receipts


def report(chosen):
    rows = trades(chosen)
    return {"scored_contracts": len(chosen), "selected_models": chosen.selected_model.value_counts().to_dict(),
            "funded_4h": study.ordering.transfer.reliability(rows),
            "by_regime_and_side": {f"{state}/{side}": study.ordering.transfer.reliability(group)
                                    for (state, side), group in rows.groupby(study.ordering.CONTEXT)}}


def main(args):
    source, independent, metrics, evidence = study.source_tapes(args)
    earlier = json.loads(study.OUT.read_bytes())
    if evidence["references"] != earlier["references"] or evidence["metrics_archive_sha256"] != earlier["metrics_archive_sha256"]:
        raise ValueError("The model-selection comparison must use the same funded and positioning archives")
    archives, separate = candidate_scores(source, independent, metrics)
    archive_test = {k: v.loc[v.signal_at.ge(study.ordering.FIRST)] for k, v in archives.items()}
    frozen = {name: {str(year): report(rows.assign(selected_model=name))
                     for year, rows in panel.groupby(panel.signal_at.dt.year)} for name, panel in archive_test.items()}
    old_controls = earlier["both_delay_sensitivity"]["archive_by_year"]
    for year, value in frozen["both_delays"].items():
        actual = value["funded_4h"]["portfolio"]
        expected = old_controls[year]["fixed_55"]["portfolio"]
        if (actual["n"], actual["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
                actual["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10):
            raise ValueError("The selector must reproduce the earlier fixed delay consensus before applying any selection")
    results = {}
    cache = {}
    for period in ("month", "week"):
        archived, receipts = dispatch(archives, archive_test, period, cache)
        external, separate_receipts = dispatch(archives, separate, period, cache)
        outcomes = {}
        for name, value in archived.items():
            chapters = {str(year): report(value.loc[value.signal_at.dt.year.eq(year)]) for year in (2025, 2026)}
            outcomes[name] = {"annual": chapters, "independent_2026": report(external[name])}
            print(period, name, {year: (r["funded_4h"]["portfolio"]["n"], r["funded_4h"]["portfolio"]["wins"],
                                       round(r["funded_4h"]["portfolio"]["sum_net_pct"], 2))
                                 for year, r in {**chapters, "independent_2026": outcomes[name]["independent_2026"]}.items()}, flush=True)
        results[period] = {"policies": outcomes, "archive_decisions": receipts, "independent_decisions": separate_receipts}
    write_json(OUT, {**evidence, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5,
                     "hold_minutes": 240, "win_floor": TARGET, "frozen_scores_by_year": frozen, "results": results,
                     "protocol": ("Use chronological predictions from nested score fits on the same fully observed contract clocks. "
                                  "Before the week or month begins, select a single model for both sides within each regime. "
                                  "Require prior funded evidence at 55% with positive net and month and contract omissions; select by "
                                  "worst omission net. Test a separately labeled pooled fallback and abstain when unsupported. "
                                  "Exclude independent holdout clocks from both the score fits and regime model selection. "
                                  "Use equal costs and a single four-hour position across all regimes.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--metrics-cache", type=Path, required=True)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    main(parser.parse_args())
