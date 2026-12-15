"""Test whether earlier contract outcomes improve four-hour score calibration."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funded_direction_pair_choice as pair
import score_entry_binance_candle_funded_directional_rescore as archive
from score_entry_context_calibration import fit_intercept, offsets
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PRIOR, STUDY, SCORE = archive.prior, archive.STUDY, archive.SCORE
OUTPUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_contract_calibration")
SCORES = {"raw": "raw", "regime": "regime", "contract": "contract_score", "contract_regime": "contract_regime",
          "adaptive_contract": "adaptive_contract", "adaptive_contract_regime": "adaptive_contract_regime"}
CUTOFF = pd.Timestamp("2026-01-01")


def fit_side(earlier):
    regime_fit = PRIOR.fit_side(earlier, TARGET)
    if regime_fit["slope"] <= 0:
        raise ValueError("Calibration must preserve the direction of stronger scores")
    regime_base = PRIOR.project(earlier, regime_fit)["regime"].assign(logged_net=earlier.net_pct)
    contract = {name: fit_intercept(rows, 0.) for name, rows in regime_base.groupby("contract")}
    shifted = regime_base.assign(probability=expit(offsets(regime_base.probability) + regime_base.contract.map(contract)))
    contract_regime = {key: fit_intercept(rows, 0.) for key, rows in shifted.groupby(["contract", "market_regime"])}
    return regime_fit, contract, contract_regime


def forecast(rows, fits):
    parts = []
    for side, offered in rows.groupby("verdict"):
        base, contract, local = fits[side]
        regime = PRIOR.project(offered, base)["regime"].probability
        contract_log_odds = offsets(regime) + offered.contract.map(contract).fillna(0.)
        cells = list(offered[["contract", "market_regime"]].itertuples(index=False, name=None))
        local_log_odds = [local.get(key, 0.) for key in cells]
        parts.append(offered.assign(raw=offered.probability, regime=regime, contract_score=expit(contract_log_odds),
                                    contract_regime=expit(contract_log_odds + local_log_odds),
                                    contract_known=offered.contract.isin(contract),
                                    cell_known=[key in local for key in cells]))
    return pd.concat(parts, ignore_index=True)


def adaptive_forecast(earlier, scored, fits):
    historical = forecast(earlier, fits)
    forecasts, receipts = [], {}
    for calendar, future in scored.groupby("calendar"):
        book = pd.concat([historical, future], ignore_index=True)
        book = book.assign(probability=book.regime, logged_net=book.net_pct)
        calendar_forecasts, latest = [], None
        for block, offered in future.groupby(future.signal_at.dt.floor("6h"), sort=True):
            known = STUDY.AUDIT.recent(book, block)
            if not (known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(block).all():
                raise ValueError("Adaptive scores can only learn from verified four-hour outcomes before the block")
            if len(known):
                latest = known.complete_at.max()
            for key, candidates in offered.groupby(["verdict", "contract", "market_regime"]):
                side, contract, regime = key
                past = known.loc[known.verdict.eq(side) & known.contract.eq(contract)]
                shift = fit_intercept(past, 0.)
                cell = past.loc[past.market_regime.eq(regime)]
                local = fit_intercept(cell.assign(probability=expit(offsets(cell.probability) + shift)), 0.)
                log_odds = offsets(candidates.regime) + shift
                calendar_forecasts.append(candidates.assign(adaptive_contract=expit(log_odds),
                                                            adaptive_contract_regime=expit(log_odds + local)))
        forecasts.extend(calendar_forecasts)
        receipts[calendar] = {"blocks": int(future.signal_at.dt.floor("6h").nunique()),
                              "latest_fit_exit_kst": latest.isoformat() if latest is not None else None}
    return pd.concat(forecasts, ignore_index=True), receipts


def portfolio(offers, control, *, floor=TARGET):
    ranked = STUDY.AUDIT.execute(offers, "probability")
    selected = STUDY.AUDIT.execute(offers.loc[offers.probability.ge(floor)], "probability")
    same_count = pair.raw_baseline(control, selected)
    same_clock = control.set_index("signal_at").reindex(selected.signal_at)
    if same_clock.net_pct.isna().any():
        raise ValueError("Every selected position needs its original control clock")
    paid, baseline = (STUDY.AUDIT.quality(book)["verified"] for book in (selected, same_count))
    rank = SCORE.REPLAY.concordance(ranked, ("market_regime", "verdict"))
    delta = paid["sum_net_pct"] - baseline["sum_net_pct"]
    omission = {month.isoformat(): float(selected.loc[selected.block_start.ne(month), "net_pct"].sum()
                                         - same_count.loc[same_count.block_start.ne(month), "net_pct"].sum())
                for month in sorted(selected.block_start.unique())}
    passes = bool(STUDY.frontier.robust_at_cost(selected) and rank["ordering_supported"])
    return {"qualified_signals": len(selected), "paid": paid, "score_order": rank, "raw_same_count": baseline,
            "gain_at_same_count_pct": delta, "gain_at_same_clocks_pct": float((selected.net_pct.to_numpy() - same_clock.net_pct.to_numpy()).sum()),
            "gain_omitting_each_month_pct": omission, "passes_55_net_and_score": passes,
            "improves_raw": bool(passes and delta > 0 and omission and min(omission.values()) > 0)}


def score_report(scored):
    report = {}
    for calendar, window in scored.groupby("calendar"):
        partitions = {"all": window, **{state: window.loc[window.market_regime.eq(state)] for state in SCORE.STATES}}
        report[calendar] = {}
        for context, pool in partitions.items():
            report[calendar][context] = {}
            for direction in ("both", *PRIOR.SIDES):
                offered = pool if direction == "both" else pool.loc[pool.verdict.eq(direction)]
                control = STUDY.AUDIT.execute(offered.assign(probability=offered.raw), "probability")
                report[calendar][context][direction] = {
                    method: portfolio(offered.assign(probability=offered[column]), control)
                    for method, column in SCORES.items()
                }
    return report


def extract_contracts(earlier, held):
    at_floor = earlier.loc[earlier.probability.ge(TARGET)]
    counts = at_floor.groupby(["contract", "verdict"]).size()
    selected = {}
    groups = earlier.groupby(["contract", "verdict"])
    for key in counts[counts.ge(MIN_CALIBRATION)].index:
        sample = groups.get_group(key)
        rules = []
        for cut in pair.CUTS:
            paid = STUDY.AUDIT.execute(sample.loc[sample.probability.ge(cut)], "probability")
            if STUDY.frontier.robust_at_cost(paid):
                rules.append((float(paid.net_pct.sum()), len(paid), -cut))
        if rules and SCORE.REPLAY.concordance(sample, ("market_regime",))["ordering_supported"]:
            selected[key] = -max(rules)[2]
    confirmations = []
    for (contract, side), cut in selected.items():
        offered = held.loc[held.contract.eq(contract) & held.verdict.eq(side)]
        windows = {name: PRIOR.measure(offered.loc[offered.calendar.eq(name)], cut) for name in PRIOR.CALENDARS[1:]}
        confirmations.append({"contract": contract, "direction": side, "cut_from_2025": cut, "holdouts": windows,
                              "passes_both": all(item["passes_score_win_and_profit"] for item in windows.values())})
    return {"contract_direction_pairs": groups.ngroups,
            "pairs_with_minimum_signals_at_floor": int(counts.ge(MIN_CALIBRATION).sum()),
            "max_signals_per_contract_direction_at_floor": int(counts.max()) if len(counts) else 0,
            "confirmed": [item for item in confirmations if item["passes_both"]], "earlier_selected": confirmations}


def run():
    raw = PRIOR.OUT.read_bytes()
    parent = json.loads(raw)
    offers = archive.sealed_prices(parent)
    earlier = offers.loc[offers.calendar.eq(PRIOR.CALENDARS[0])]
    held = offers.loc[offers.calendar.isin(PRIOR.CALENDARS[1:])]
    if (not (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(CUTOFF).all() or held.signal_at.lt(CUTOFF).any()
            or offers.duplicated(["signal_at", "verdict"]).any()
            or not (offers.complete_at - offers.timestamp).eq(pd.Timedelta(hours=4)).all()
            or set(held.calendar) != set(PRIOR.CALENDARS[1:])):
        raise ValueError("Keep the earlier fit, both disjoint evaluations and the original four-hour timing")
    fits = {side: fit_side(rows) for side, rows in earlier.groupby("verdict")}
    scored, adaptive_receipts = adaptive_forecast(earlier, forecast(held, fits), fits)
    outcomes = score_report(scored)
    qualified = {state: {side: [method for method in SCORES if method != "raw" and all(
        calendar[state][side][method]["improves_raw"] for calendar in outcomes.values())]
        for side in ("both", *PRIOR.SIDES)} for state in SCORE.STATES}
    shortlist = extract_contracts(earlier, held)
    coverage = {name: {"signals": len(rows), "known_contract": int(rows.contract_known.sum()),
                       "known_contract_in_regime": int(rows.cell_known.sum())} for name, rows in scored.groupby("calendar")}
    write_json(OUTPUT, {**{key: parent[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)},
                        "status": "historical_validation",
                        "observed_at_kst": kst_now().isoformat(), "source_sha256": sha256(raw).hexdigest(),
                        "fit_cutoff_kst": CUTOFF.isoformat(), "fit_by_side": {side: value[0]["time"] for side, value in fits.items()},
                        "coverage": coverage, "adaptive_fit": adaptive_receipts, "contract_shortlist": shortlist, "by_calendar": outcomes,
                        "passes_both_calendars_by_regime": qualified})
    print("Contract calibration", qualified, "confirmed contracts", len(shortlist["confirmed"]), flush=True)


if __name__ == "__main__":
    run()
