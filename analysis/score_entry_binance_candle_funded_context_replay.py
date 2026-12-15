"""Replay monthly Binance entry scores and thresholds on nonoverlapping funded setup studies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funded_empirical_range as empirical
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, ROTATION, BREADTH, MODEL = empirical.AUDIT, empirical.ROTATION, empirical.BREADTH, empirical.model
STATES = empirical.HOLDOUT.STATES
OUT = empirical.OUT.with_stem("score_entry_binance_candle_funded_context_replay")
ARCHIVES = {
    "crash_short": "crash_onset_short_matched", "surge_onset": "surge_onset_matched", "breadth_recovery": "breadth_recovery_matched",
    "flow_divergence": "flow_divergence_2025_2026", "compression_breakout": "compression_breakout_2025_2026",
    "empirical_range": "empirical_range_2025_2026", "range_rejection": "range_rejection_2025_2026",
}
CUTS = (.40, .45, .50, TARGET, .60, .65)
LOOKBACK = pd.DateOffset(months=12)
FIRST_TEST = pd.Timestamp("2026-01-01")
COST = 200. * (AUDIT.FEE + AUDIT.SLIP)


def read_archives(receipt_dir):
    chunks, audit = [], {}
    references = None
    for setup, receipt_name in ARCHIVES.items():
        source = OUT.with_stem(f"score_entry_binance_candle_funded_{setup}").read_bytes()
        report = json.loads(source)
        if references is None:
            references = report["references"]
        if report["references"] != references or (report["fee_per_side"], report["slippage_per_side"]) != (AUDIT.FEE, AUDIT.SLIP):
            raise ValueError(f"{setup} uses a different forecast archive or price costs")
        payload = (receipt_dir / f"{receipt_name}_receipts.json").read_bytes()
        funding = pd.DataFrame(json.loads(payload)["receipts"])
        clocks = report.get("sampled_clocks_kst") or [value for pair in report["sampled_pairs_kst"] for value in pair.values()]
        if (len(funding) != len(clocks) or set(funding.signal_at) != set(clocks) or funding.signal_at.duplicated().any()
                or not funding.verdict.eq("LONG").all() or not funding.mark_open_estimates.eq(0).all()
                or not (np.isfinite(funding[["all_in_net_pct", "funding_pct"]]).all(axis=None))):
            raise ValueError(f"{setup} does not reconcile with the complete set of exact funded quotes")
        known = pd.DataFrame(report.get("matched_quotes", []))
        if not known.empty:
            prices = known.set_index(["signal_at", "contract"]).net_pct.reindex(pd.MultiIndex.from_frame(funding[["signal_at", "contract"]]))
            if not np.allclose(prices, funding.all_in_net_pct, atol=1e-10, rtol=0):
                raise ValueError(f"{setup} has different receipts and previously published exact net outcomes")
        chunks.append(funding.assign(setup=setup))
        audit[setup] = {"positions": len(funding), "report_sha256": sha256(source).hexdigest(), "receipts_sha256": sha256(payload).hexdigest()}
    rows = pd.concat(chunks, ignore_index=True)
    rows["signal_at"] = pd.to_datetime(rows.signal_at, format="ISO8601")
    rows = rows.sort_values("signal_at").reset_index(drop=True)
    if rows.signal_at.diff().dropna().lt(ROTATION.HOLD).any():
        raise ValueError("These independent study windows overlap")
    return rows.assign(timestamp=rows.signal_at + ROTATION.ENTRY, complete_at=rows.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                       block_start=rows.signal_at.dt.to_period("M").dt.start_time), audit, references


def quote_and_annotate(rows, observed):
    archive = ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((archive / "_symbols.json").read_text(encoding="utf-8-sig"))
    rows = rows.assign(ticker=rows.contract.map({key: value["coin"] for key, value in symbols.items()}))
    paths, coverage = ROTATION.native.cash.archive.BRACKETS.minute_paths(rows, observed=observed)
    if len(paths) != len(rows):
        raise ValueError(f"Rechecked minute endpoints for {len(paths)} of {len(rows)} positions: {coverage['missing_archive_days']}")
    endpoints = pd.DataFrame.from_dict({key: (p[0, 0], p[-1, 3]) for key, (p, _) in paths.items()}, orient="index", columns=["entry", "exit"])
    endpoints = endpoints.reindex(rows.index)
    _, long = entry_returns(rows.verdict, endpoints.entry, endpoints.exit)
    _, short = entry_returns(pd.Series("SHORT", index=rows.index), endpoints.entry, endpoints.exit)
    if not np.allclose(long + rows.funding_pct, rows.all_in_net_pct, atol=1e-9, rtol=0):
        raise ValueError("Rechecked minute endpoints do not reproduce the earlier exact funded long outcomes")
    paid_on_short = -rows.funding_pct * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP)
    rows = rows.assign(long_net=rows.all_in_net_pct, short_net=short + paid_on_short)
    if (rows.long_net.gt(0) & rows.short_net.gt(0)).any():
        raise ValueError("Both sides cannot be profitable at these prices and costs")

    state = pd.concat([BREADTH.hourly(coin, archive).assign(price_matches=lambda tape: tape.close.notna() & tape.atr_pct.notna())
                       .rename_axis("ts").reset_index() for coin in BREADTH.UNIVERSE], ignore_index=True)
    state = ROTATION.ARCHIVE.market_states(state)[["market_regime", "market_r4"]]
    features = []
    for ticker, group in rows.groupby("ticker"):
        hours = empirical.bars(archive / f"binance_{ticker}_1h.csv")
        liquid = hours.value.where(hours.value.gt(0) & hours.taker_buy_value.between(0, hours.value))
        taker = (2. * hours.taker_buy_value.where(liquid.notna()) - liquid).rolling(4).sum() / liquid.rolling(4).sum()
        past = BREADTH.hourly(ticker, archive)[["atr_pct", "r4"]].assign(taker=taker).join(state)
        context = past.reindex(pd.DatetimeIndex(group.signal_at - BREADTH.HOUR)).set_axis(group.index)
        features.append(group.join(context))
    if not features:
        raise ValueError("No contracts in the historical symbol map")
    panel = pd.concat(features).sort_values("signal_at")
    if len(panel) != len(rows) or not panel.market_regime.isin(STATES).all() or not np.isfinite(panel[["atr_pct", "r4", "market_r4", "taker"]]).all(axis=None):
        raise ValueError("The earlier positions are missing the pre-entry market and contract observations")
    impulse = (panel.r4 - panel.market_r4) / panel.atr_pct.clip(lower=.25)
    return panel.assign(movement_prior=panel.atr_pct / (panel.atr_pct + COST),
                        direction_prior=expit(impulse.clip(-4, 4) + 1.5 * panel.taker),
                        moved=panel.long_net.gt(0) | panel.short_net.gt(0), long_won=panel.long_net.gt(0)), coverage


def design(rows, head, context):
    matrix = MODEL.design(rows, head, context)
    return matrix.assign(**{setup: rows.setup.eq(setup).astype(float) for setup in tuple(ARCHIVES)[1:]})


def before(rows, month):
    return rows.loc[rows.complete_at.add(AUDIT.SETTLEMENT_LAG).lt(month) & rows.signal_at.ge(month - LOOKBACK)]


def chronological_scores(panel):
    scores, records = [], []
    for month, batch in panel.groupby("block_start"):
        history = before(panel, month)
        if history.empty:
            continue
        move, first = MODEL.fit(history, "moved", False, design_fn=design)
        tilt, second = MODEL.fit(history.loc[history.moved], "long_won", False, design_fn=design)
        if "prior_no_calibration" in (first["fit"], second["fit"]):
            continue
        p_move = expit(design(batch, "moved", False).to_numpy() @ move)
        p_long = pd.Series(p_move * expit(design(batch, "long_won", False).to_numpy() @ tilt), index=batch.index)
        p_short = pd.Series(p_move, index=batch.index) - p_long
        choose_long = p_long.ge(p_short)
        scores.append(batch.assign(probability=p_long.where(choose_long, p_short), verdict=np.where(choose_long, "LONG", "SHORT"),
                                   net_pct=batch.long_net.where(choose_long, batch.short_net), p_long=p_long, p_short=p_short))
        records.append({"month_kst": month.isoformat(), "movement": first, "conditional_direction": second})
    return pd.concat(scores).sort_values("signal_at"), records


def fit_cut(prior):
    if len(prior) < MIN_CALIBRATION:
        return None
    accepted = []
    for cut in CUTS:
        subset = prior.loc[prior.probability.ge(cut)]
        if len(subset) < MIN_CALIBRATION:
            break
        audit = empirical.HOLDOUT.costs.robust(subset)
        if audit["passed_55_and_profit"]:
            accepted.append({"cut": cut, "trades": len(subset), "win_pct": audit["result"]["verified"]["win_pct"],
                             "worst_month_omission_net_pct": min(x["verified"]["sum_net_pct"] for x in audit["omit_each_month"].values())})
    return max(accepted, default=None, key=lambda rule: (rule["worst_month_omission_net_pct"], rule["trades"], -rule["cut"]))


def walk(scores):
    policies = {"regime_and_direction": [], "regime_then_direction": []}
    receipts = []
    for month, batch in scores.loc[scores.signal_at.ge(FIRST_TEST)].groupby("block_start"):
        prior = before(scores, month)
        directional = {side: fit_cut(prior.loc[prior.verdict.eq(side)]) for side in ("LONG", "SHORT")}
        rules = {}
        for (regime, side), offers in batch.groupby(["market_regime", "verdict"]):
            local = fit_cut(prior.loc[prior.market_regime.eq(regime) & prior.verdict.eq(side)])
            rules[f"{regime}/{side}"] = {"local": local, "fallback": directional[side], "offers": len(offers)}
            for name, rule in (("regime_and_direction", local), ("regime_then_direction", local or directional[side])):
                if rule is not None:
                    admitted = offers.loc[offers.probability.ge(rule["cut"])].assign(approved_cut=rule["cut"])
                    policies[name].append(admitted)
        receipts.append({"month_kst": month.isoformat(), "previous_scored_settled": len(prior),
                         "latest_prior_outcome_kst": prior.complete_at.max().isoformat() if len(prior) else None, "rules": rules})
    return {name: pd.concat(rows) if rows else scores.iloc[:0] for name, rows in policies.items()}, receipts


def summary(rows):
    return {"total": empirical.HOLDOUT.costs.robust(rows),
            "by_regime": {key: AUDIT.quality(rows.loc[rows.market_regime.eq(key)]) for key in STATES},
            "same_context_score_order": score_win_order(rows, "probability", ("block_start", "setup", "market_regime", "verdict"))}


def movement_and_direction(rows):
    capable = rows.moved
    n_turns = int(capable.sum())
    return {"clocks": len(rows), "at_least_one_profitable_side": n_turns,
            "realized_cost_covering_move_pct": 100. * n_turns / len(rows) if len(rows) else None,
            "predicted_cost_covering_move_pct": 100. * float((rows.p_long + rows.p_short).mean()) if len(rows) else None,
            "model_wins_when_a_side_won_pct": 100. * rows.net_pct.gt(0).sum() / n_turns if n_turns else None,
            "always_long_same_clocks": AUDIT.quality(rows.assign(net_pct=rows.long_net)),
            "always_short_same_clocks": AUDIT.quality(rows.assign(net_pct=rows.short_net))}


def run(receipt_dir):
    rows, sources, refs = read_archives(receipt_dir)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    tape, coverage = quote_and_annotate(rows, observed)
    ranked, score_fits = chronological_scores(tape)
    rules, rule_audit = walk(ranked)
    future = ranked.loc[ranked.signal_at.ge(FIRST_TEST)]
    results = {name: summary(selected) for name, selected in {"top_side_every_clock": future,
               "fixed_55": future.loc[future.probability.ge(TARGET)], **rules}.items()}
    fields = ["signal_at", "setup", "market_regime", "contract", "p_long", "p_short", "long_net", "short_net", "net_pct", "verdict"]
    details = future[fields].assign(signal_at=future.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUT, {"references": refs, "sources": sources, "observed_at_kst": observed.isoformat(), "positions_repriced": len(tape),
                     "minute_quote_coverage": coverage, "months_scored": score_fits, "monthly_cuts": rule_audit,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "observed_win_floor": TARGET, "candidate_probability_cuts": CUTS, "results_2026": results,
                     "cost_covering_movement_2026": {"all": movement_and_direction(future),
                         "by_regime": {name: movement_and_direction(arm) for name, arm in future.groupby("market_regime")}},
                     "earlier_year_score_order": summary(ranked.loc[ranked.signal_at.lt(FIRST_TEST)]),
                     "held_out_actions": details.to_dict("records"),
                     "protocol": ("Match the earlier independent setup calendars and recheck both directions from their original minute fills. "
                                  "Score each KST month with a cost-move component and a conditional direction component fitted only to "
                                  "earlier complete positions. Reuse the earlier out-of-fit scores to approve that month's cut. Require "
                                  "at least 55% realized wins, positive total net and consistent leave-one-month-out evidence in calibration. "
                                  "The held-out calendar uses earlier quoted setup clocks and has no prospective paper or live trades.")})
    print("Repriced positions", len(tape), "2026 out-of-fit scores", len(future), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    run(parser.parse_args().receipt_dir)
