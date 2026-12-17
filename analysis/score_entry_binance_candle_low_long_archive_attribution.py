"""Explain transfer differences between low-score down-market Binance long calendars."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import score_entry_binance_candle_low_raw_score_transfer as source
import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


REF, STUDY, CROSS, REPLAY = source.REF, source.STUDY, source.CROSS, source.REPLAY
OUT = source.OUT.with_stem("score_entry_binance_candle_low_long_archive_attribution")
DISCOVERY = "additional_archives"
MARKET = ["market_change_1h", "market_change_4h", "breadth_bias", "breadth_change_4h"]
FEATURES = ["raw_probability", "probability", "r4", "relative4", "sd24", "log_turnover", *MARKET]


def inputs():
    _, held, terms, _ = source.calendar.clearance.archived.inputs()
    tape, carried, archives, _ = source.model_candidates(held, terms)
    old, prior_hash = source.calendar.source_book(source.OUT, terms)
    agreement_path = source.OUT.parent / "verification/binance_low_raw_down_long_score_agreement_2026-12-17.json"
    raw = agreement_path.read_bytes()
    agreement = json.loads(raw)
    if (agreement["status"] != "historical_validation" or agreement["forecast_report_sha256"] != prior_hash
            or STUDY.proof_hash(agreement["plan"]) != agreement["seal_sha256"]
            or STUDY.proof_hash(agreement["evidence"]) != agreement["evidence_sha256"]
            or any(agreement[key] != amount for key, amount in terms.items())):
        raise ValueError("Preserve the exact lower-score long forecasts, calendars and four-hour costs")
    selected = REF.PARSE(pd.DataFrame(agreement["plan"]["break_even"]))
    if (selected.duplicated(REF.KEYS).any() or not selected.verdict.eq("LONG").all()
            or not selected.market_regime.eq("down").all() or not selected.low_raw_score.all()
            or not pd.MultiIndex.from_frame(selected[REF.KEYS]).isin(pd.MultiIndex.from_frame(tape[REF.KEYS])).all()):
        raise ValueError("Use the original non-overlapping low-score long nominations")
    columns = [*REF.CLOCK, "contract", "ticker", "calendar", "raw_probability", "probability"]
    measured = STUDY.FRESH.score_features(selected[columns], selected.iloc[:0][REF.CLOCK], since=REF.START)
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=REF.START)
    measured = measured.join(market[["market_state", *MARKET]], on="signal_at", validate="many_to_one").assign(verdict="LONG")
    if len(measured) != len(selected) or not measured.market_state.eq("down").all() or not np.isfinite(measured[FEATURES]).all(axis=None):
        raise ValueError("Every result needs the same closed-hour regime and contract measurements")
    paid = CROSS.depth.leaders.receipt_rows([*carried, *old["new_exact_receipts"], *agreement["new_exact_receipts"]])
    candidates = paid.groupby(REF.KEYS)[source.calendar.PAID]
    if ((candidates.max() - candidates.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("A repeated archived trade has conflicting funded receipts")
    return measured, paid.drop_duplicates(REF.KEYS), terms, {**archives, source.OUT.name: prior_hash,
                                                            agreement_path.name: sha256(raw).hexdigest()}


def match(left, right, features, scales):
    pairs = []
    months = sorted(set(left.block_start) & set(right.block_start))
    for month in months:
        first = left.loc[left.block_start.eq(month)].sort_values(["signal_at", "contract"])
        second = right.loc[right.block_start.eq(month)].sort_values(["signal_at", "contract"])
        # Use only closed features, measured identically across all calendars.
        delta = (first[features].to_numpy()[:, None, :] - second[features].to_numpy()[None, :, :]) / scales
        distance = np.square(delta).mean(axis=2)
        i, j = linear_sum_assignment(distance)
        pairs.extend({"first": int(first.index[a]), "second": int(second.index[b]),
                      "month_kst": month.isoformat(), "distance": float(np.sqrt(distance[a, b]))}
                     for a, b in zip(i, j, strict=True))
    return pairs


def prefill_changes(rows):
    minute_span = pd.Timedelta(minutes=1)
    requests = []
    needed = set()
    for row in rows.itertuples():
        stamps = pd.date_range(row.signal_at, periods=4, freq="min")
        days = tuple(dict.fromkeys((stamps - minute.KST).strftime("%Y-%m-%d")))
        assets = ((row.contract, "asset"), ("BTCUSDT", "btc"))
        requests.append((row.Index, stamps, days, assets))
        needed.update((contract, day) for contract, _ in assets for day in days)
        if stamps[-1] + minute_span >= row.timestamp:
            raise ValueError("The confirmation must precede the scheduled fill")
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloads = list(pool.map(minute.acquire_day, sorted(needed)))
    available = {key: prices for key, prices, _, _ in downloads if prices is not None}
    results = []
    for index, stamps, days, assets in requests:
        change = {}
        for contract, side in assets:
            frames = [available.get((contract, day)) for day in days]
            if any(frame is None for frame in frames):
                change[side] = np.nan
                continue
            book = pd.concat(frames).reindex(stamps)
            endpoints = [book.open.iat[0], book.close.iat[-1]]
            valid = np.isfinite(endpoints).all() and min(endpoints) > 0. and book.volume.iloc[[0, -1]].gt(0.).all()
            change[side] = 100. * np.log(endpoints[1] / endpoints[0]) if valid else np.nan
        results.append((index, change["asset"], change["btc"]))
    return pd.DataFrame(results, columns=["row", "prefill_r4m", "prefill_btc_r4m"]).set_index("row")


def expectations(priced):
    net = priced.net_pct
    asset = priced.groupby("contract").net_pct.sum().idxmax() if len(priced) else None
    return {"funded": observed_target(net), "price_direction_hits": int(priced.price_direction_hit.sum()),
            "after_omitting_largest_contract": observed_target(priced.loc[priced.contract.ne(asset), "net_pct"]),
            "largest_contract": asset}


def report_matches(rows, pairs):
    primary = rows.loc[[pair["first"] for pair in pairs]]
    transfer = rows.loc[[pair["second"] for pair in pairs]]
    balance = (primary[FEATURES].median() - transfer[FEATURES].median()) if pairs else pd.Series(dtype=float)
    result = {"positions_per_arm": len(pairs), "discovery": expectations(primary), "transfer": expectations(transfer),
              "feature_median_differences": balance.to_dict(),
              "pnl_gap_pct_points": float(primary.net_pct.sum() - transfer.net_pct.sum())}
    if pairs:
        gaps = primary.net_pct.to_numpy() - transfer.net_pct.to_numpy()
        peak = int(gaps.argmax())
        drop_first, drop_second = primary.iloc[peak], transfer.iloc[peak]
        edge = np.arange(len(gaps)) != peak
        result["without_largest_difference_pair"] = {
            "removed": {"discovery_contract": drop_first.contract, "discovery_signal_at": drop_first.signal_at.isoformat(),
                        "discovery_net_pct": float(drop_first.net_pct), "transfer_contract": drop_second.contract,
                        "transfer_signal_at": drop_second.signal_at.isoformat(), "transfer_net_pct": float(drop_second.net_pct)},
            "positions_per_arm": int(edge.sum()), "pnl_gap_pct_points": float(gaps[edge].sum()),
            "discovery": expectations(primary.iloc[edge]), "transfer": expectations(transfer.iloc[edge])}
    return result


def evidence_for_screens(book):
    relative = book.r4.gt(0.) & book.relative4.gt(0.)
    breadth = book.breadth_change_4h.gt(0.) & book.market_change_1h.gt(0.)
    prefill = book.prefill_r4m - book.prefill_btc_r4m
    minute_coverage = book[["prefill_r4m", "prefill_btc_r4m"]].notna().all(axis=1)
    screens = {"relative_recovery": relative, "breadth_recovery": breadth, "both": relative & breadth,
               "no_prefill_selloff": ~(book.prefill_r4m.lt(0.) & prefill.lt(0.)),
               "positive_relative_prefill": minute_coverage & prefill.gt(0.)}
    results = {}
    for name, eligible in screens.items():
        chosen = book.loc[eligible]
        matched = REPLAY.robust_comparison(*REPLAY.matched_entries(book, chosen, strata=REPLAY.GROUPS))
        results[name] = {**expectations(chosen), "same_count": matched}
    return results


def main():
    offered, receipts, terms, hashes = inputs()
    offered = offered.join(prefill_changes(offered), validate="one_to_one")
    center = offered[FEATURES].median()
    scales = (offered[FEATURES].quantile(.75) - offered[FEATURES].quantile(.25)).clip(lower=.05).to_numpy()
    pools = dict(tuple(offered.groupby("calendar")))
    paired = {name: match(pools[DISCOVERY], rows, FEATURES, scales) for name, rows in pools.items() if name != DISCOVERY}
    plan = {"feature_fields": FEATURES, "feature_scales": dict(zip(FEATURES, scales.tolist(), strict=True)),
            "features": CROSS.RECORD(offered, [*REF.KEYS, "calendar", *FEATURES, "prefill_r4m", "prefill_btc_r4m"]), "pairs": paired}
    priced = offered.join(receipts.set_index(REF.KEYS)[source.calendar.PAID], on=REF.KEYS, validate="one_to_one")
    if priced[source.calendar.PAID].isna().any(axis=None):
        raise ValueError("Every matched pair requires the original funded outcomes")
    priced = priced.assign(net_pct=priced.long_net_pct, price_direction_hit=priced.price_sign.eq(1.))
    stats, features = {}, {}
    for label, book in priced.groupby("calendar"):
        stats[label] = {"original": expectations(book), "prefill_supported": int(book.prefill_r4m.notna().mul(book.prefill_btc_r4m.notna()).sum()),
                        "screens": evidence_for_screens(book),
                        "preferred_candles": CROSS.RECORD(book.assign(feature_row=book.index),
                            ["feature_row", *REF.KEYS, "net_pct", "long_funding_pct", "price_direction_hit"])}
        features[label] = (book[FEATURES].median() - center).to_dict()
    proof = {"by_calendar": stats, "monthly_feature_matches": {name: report_matches(priced, pairs) for name, pairs in paired.items()},
             "difference_from_pooled_feature_medians": features}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                     "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
                     "scope": "Compare already funded low-raw-score down-market longs within the same calendar months by nearest "
                              "closed market and contract features. Match equal trade counts without using returns, and test the "
                              "relative-price and breadth conditions separately on already observed calendars. The optional "
                              "prefill checks use only the first four closed signal minutes before the original fifth-minute fill."})
    for label, item in proof["monthly_feature_matches"].items():
        print(label, "same-month pairs", item["positions_per_arm"], "P&L gap", round(item["pnl_gap_pct_points"], 2), flush=True)
    for label, item in stats.items():
        for name, row in item["screens"].items():
            p = row["funded"]
            print(label, name, p["wins"], "/", p["n"], round(p["sum_net_pct"], 2), row["same_count"]["passes"], flush=True)


if __name__ == "__main__":
    main()
