"""Measure whether out-of-range closed prices identify costly Binance nominations."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_cost_consensus_transfer as calendar
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY, CROSS = calendar.REF, calendar.STUDY, calendar.REPLAY, calendar.CROSS
clearance = calendar.clearance
OUT = calendar.OUT.with_stem("score_entry_binance_candle_price_support_veto")
CONTROL = clearance.GUARDED
CRITERIA = ("volatility_tail", "volatility_and_adverse_move")
QUANTILE = .99
INPUTS = ("volatility_24h", "adverse_move_4h")


def closed_features(offers, directory):
    def read(item):
        ticker, scope = item
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return pd.DataFrame(index=scope.index, columns=INPUTS, dtype=float)
        prices = pd.read_csv(path, usecols=["ts_kst", "close", "volume"], parse_dates=["ts_kst"])
        closes = prices.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index().asfreq("h")
        traded = closes.close.where(closes.close.gt(0.) & closes.volume.gt(0.))
        hourly = 100. * np.log(traded).diff()
        closed = pd.DataFrame({"volatility_24h": hourly.rolling(24).std(), "move_4h": hourly.rolling(4).sum()})
        values = closed.shift(freq=clearance.HOUR).reindex(scope.signal_at).set_axis(scope.index)
        adverse = -values.move_4h * np.where(scope.verdict.eq("LONG"), 1., -1.)
        return values.assign(adverse_move_4h=adverse.clip(lower=0.)).drop(columns="move_4h")

    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(read, offers.groupby("ticker", sort=False)))
    return pd.concat(frames).reindex(offers.index)


def gates(known, offered, before):
    supported = known.dropna(subset=list(INPUTS))
    if not (supported.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(before).all() or not offered.signal_at.ge(before).all():
        raise ValueError("The support cutoffs must come from fully settled nominations before the evaluated signals")
    pooled = supported[list(INPUTS)].quantile(QUANTILE)
    limits = {}
    compatible = offered[list(INPUTS)].notna().all(axis=1)
    high_volatility = pd.Series(False, index=offered.index)
    adverse_move = pd.Series(False, index=offered.index)
    for state, group in offered.groupby("market_regime"):
        history = supported.loc[supported.market_regime.eq(state)]
        # With fewer than 100 earlier examples, the 99th percentile stays pooled.
        local = len(history) >= round(1. / (1. - QUANTILE))
        cutoffs = history[list(INPUTS)].quantile(QUANTILE) if local else pooled
        limits[state] = {"training": len(history), "source": "regime" if local else "pooled", **cutoffs.to_dict()}
        high_volatility.loc[group.index] = group.volatility_24h.gt(cutoffs["volatility_24h"])
        adverse_move.loc[group.index] = group.adverse_move_4h.gt(cutoffs["adverse_move_4h"])
    return {"volatility_tail": ~compatible | high_volatility,
            "volatility_and_adverse_move": ~compatible | (high_volatility & adverse_move)}, limits


def chronological_2025(known, cost):
    known = known.assign(volatility_scale=np.log1p(2. * known.volatility_24h / cost).fillna(0.),
                         volatility_supported=known.volatility_24h.notna())
    ready = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    signals, audits = [], {}
    for cutoff, group in known.loc[known.signal_at.ge(clearance.archived.FIRST_VALIDATION)].groupby("block_start", sort=True):
        past = known.loc[ready.lt(cutoff)]
        model = clearance.fit(past, cutoff)
        offered = REPLAY.entries(clearance.predict(group, model, cutoff)[CONTROL])
        blocked, limits = gates(past, offered, cutoff)
        signals.append(offered.assign(**blocked, study="chronological_2025"))
        audits[cutoff.isoformat()] = {"fit": model[-1], "thresholds_by_regime": limits, "selected_before_veto": len(offered)}
    return pd.concat(signals), audits


def original_entries(book, reports, label):
    records = reports["plan"][label][CONTROL]
    forecasts = pd.DataFrame(records)
    forecasts.signal_at = pd.to_datetime(forecasts.signal_at, format="ISO8601")
    entries = REPLAY.entries(forecasts)
    columns = [*REF.CLOCK, "contract", "ticker", "verdict", "price_sign", "long_net_pct", "short_net_pct"]
    priced = entries.merge(book[columns], on=[*REF.KEYS, "verdict"], how="left", validate="one_to_one")
    long = priced.verdict.eq("LONG")
    if priced[columns].isna().any(axis=None):
        raise ValueError("Each previously admitted nomination needs a complete original market and funding receipt")
    return priced.assign(net_pct=priced.long_net_pct.where(long, priced.short_net_pct))


def compare(rows, veto):
    fixed = observed_target(rows.net_pct)
    trial = observed_target(rows.loc[~veto, "net_pct"])
    removed = observed_target(rows.loc[veto, "net_pct"])
    months = {}
    for month in sorted(rows.block_start.unique()):
        inside = rows.block_start.ne(month)
        kept, original = observed_target(rows.loc[inside & ~veto, "net_pct"]), observed_target(rows.loc[inside, "net_pct"])
        months[month.isoformat()] = {"after_veto": kept, "net_delta_pct_points": kept["sum_net_pct"] - original["sum_net_pct"]}
    surviving = rows.assign(probability=rows.probability.mask(veto, 0.))
    matched = REPLAY.robust_comparison(*REPLAY.matched_entries(rows, surviving, strata=REPLAY.GROUPS))
    return {"original": fixed, "after_veto": trial, "removed": removed, "omit_each_month": months,
            "net_delta_pct_points": trial["sum_net_pct"] - fixed["sum_net_pct"], "same_count_by_month_regime_side": matched}


def available_extreme_hours(observed, already_booked):
    extremes = ("crash", "surge")
    market = STUDY.PAYOFF.funded.market_history(observed, start=REF.START)
    states = market.market_state.loc[market.market_state.isin(extremes)]
    clocks = states.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks["timestamp"] = clocks.signal_at + STUDY.ROTATION.ENTRY
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    ready = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    unused = REF.TOP.balanced.without_overlap(ready, already_booked)
    return {state: {"settled_market_hours": int(ready.market_regime.eq(state).sum()),
                    "outside_existing_model_comparisons": int(unused.market_regime.eq(state).sum())} for state in extremes}


def main():
    earlier, held, terms, sources = clearance.archived.inputs()
    discovery, sources[clearance.OUT.name] = calendar.source_book(clearance.OUT, terms)
    transfer, sources[calendar.OUT.name] = calendar.source_book(calendar.OUT, terms)
    tapes, carried, _, archive_sources = calendar.reserve(held, terms)
    if len(tapes) != len(transfer["plan"][CONTROL]):
        raise ValueError("The diagnosis scopes must retain the original disjoint opportunities")
    if any(transfer["sources"][name] != value for name, value in archive_sources.items()):
        raise ValueError("The extreme loss diagnosis must use the same original quotes")
    _, transfer_paid, coverage, _ = calendar.settle(transfer, carried)
    if coverage["new_exact"] or coverage["missing_exact"]:
        raise ValueError("Use only the already published and completed transfer outcomes")
    scopes = {"primary_2026": original_entries(held, discovery, "2026"),
              "extreme_loss_discovery": transfer_paid[CONTROL]}
    occupied = [held[REF.WINDOW], tapes[REF.WINDOW]]
    for state, path in clearance.ordered.TRANSFER_ARCHIVES.items():
        _, priced, evidence = clearance.ordered.contract.transfer_book(held, terms, path, state)
        sources[path.name] = evidence["source_sha256"]
        scopes[f"{state}_transfer"] = original_entries(priced, discovery, f"{state}_transfer")
        booked_reference = REF.PARSE(pd.DataFrame(json.loads(path.read_bytes())["plan"]["clocks"]))
        occupied.append(booked_reference[REF.WINDOW])
    booked = pd.concat([earlier.assign(study="training"), *(rows.assign(study=label) for label, rows in scopes.items())],
                       ignore_index=True)
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    rows = booked.join(closed_features(booked, directory), validate="one_to_one")
    known = rows.loc[rows.study.eq("training")]
    held_out = rows.loc[~rows.study.eq("training")]
    vetoes, limits = gates(known, held_out, REF.START)
    monthly, chronology = chronological_2025(known, discovery["round_trip_cost_pct"])
    offered = pd.concat([held_out.assign(**vetoes), monthly])
    evidence = {}
    for name, tape in offered.groupby("study"):
        panels = {"all": tape, **dict(clearance.ordered.refit.scopes(tape))}
        evidence[name] = {scope: {rule: compare(panel, panel[rule]) for rule in CRITERIA} for scope, panel in panels.items()}
    fields = [*REF.CLOCK, "contract", "verdict", "ticker", "study", "probability", "net_pct", *INPUTS]
    plan = CROSS.RECORD(offered, [*fields, *CRITERIA])
    checked = kst_now()
    availability = available_extreme_hours(checked, pd.concat(occupied, ignore_index=True).drop_duplicates())
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": checked.isoformat(),
        "sources": sources, "support_quantile": QUANTILE, "fits_before_kst": REF.START.isoformat(), "thresholds_by_regime": limits,
        "monthly_2025_fits": chronology, "available_2026_extreme_hours": availability,
        "coverage": {name: int(data[list(INPUTS)].notna().all(axis=1).sum()) for name, data in rows.groupby("study")},
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Identify evidence outside historical price support before trying to improve extreme-market nominations. "
                 "Use only previously closed hours and fit cutoffs on the pre-2026 contract tape. Exclude high volatility alone, "
                 "or only when accompanied by an unusually large four-hour move against the signal. Replay 2025 monthly with "
                 "only evidence settled before each month. The new cost-consensus "
                 "transfer was the loss discovery tape. Other historical tapes serve as diagnostics. The filter retains the "
                 "original direction, costs, score and holding window. For the separate same-count comparison, retain the highest "
                 "scores on either side within each month, market regime and direction. Neither the diagnostics nor the discovery "
                 "tape establish live approval."})
    for label, scopes in evidence.items():
        for rule, result in scopes["all"].items():
            remaining = result["after_veto"]
            print(label, rule, "removed", result["removed"]["n"], "kept wins", remaining["wins"], "/", remaining["n"],
                  "net", round(remaining["sum_net_pct"], 2), "delta", round(result["net_delta_pct_points"], 2), flush=True)


if __name__ == "__main__":
    main()
