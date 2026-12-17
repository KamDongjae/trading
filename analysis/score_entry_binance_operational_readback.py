"""Audit confirmed Binance paper entries and replay their next full four-hour price window."""

from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
from io import StringIO
import csv
import json
import re

import pandas as pd

import score_entry_binance_candle_leader_rotation_long as rotation
from score_entry_context import FEE, SLIP
from score_entry_net_policy_audit import ROOT, kst_now, observed_target
from auto_entry_loss_review import DOCUMENTS, timestamp
from simulation_review import write_json


OUT = ROOT / "results/score_entry_binance_operational_readback.json"
CACHE = OUT.parent / ".cache/binance_operational_readback_receipts.json"
ROOTS = (DOCUMENTS, ROOT, ROOT / "claude_view")
MODE = ("잔고내", "잔고무시")
LOOKBACK, HOLD = pd.Timedelta(days=30), pd.Timedelta(hours=4)
ENTRY_ID = re.compile(r"(?:^| )명령 ID (\d+_\d+)$")
DIRECTIONS = ("LONG", "SHORT")
REGIMES = {"상승장": "up", "하락장": "down", "횡보장": "range", "고변동성": "high_volatility"}
FEATURES = ("verdict", "verdict_raw", "client_signal", "regime", "p_up", "exp4", "short_cut_applied",
            "long_score", "short_score", "prediction_model")


def read_small(roots, name, sources):
    path = next((folder / name for folder in roots if (folder / name).is_file()), None)
    if path is None:
        return []
    blob = path.read_bytes()
    sources[name] = {"sha256": sha256(blob).hexdigest(), "bytes": len(blob)}
    return list(csv.DictReader(StringIO(blob.decode("utf-8-sig"))))


def collect(log, results, checked):
    records = defaultdict(list)
    replies = {row.get("cmd_id"): row for row in results if row.get("status") == "ok"}
    entries = []
    for row in log:
        if row.get("exchange") != "binance" or row.get("mode") not in MODE or row.get("side") not in ("long", "short"):
            continue
        time = timestamp(row.get("time"))
        if time is None:
            continue
        ticker, side = row["ticker"], row["side"].upper()
        message = row.get("message", "")
        if row.get("status") == "submitted" and (matched := ENTRY_ID.search(message)):
            records[ticker, side].append((time, matched.group(1), message.startswith("일반 ")))
        if row.get("status") == "ok" and checked - LOOKBACK <= time <= checked:
            candidates = []
            for sent, command, regular in records[ticker, side]:
                if not timedelta(0) <= time - sent <= timedelta(seconds=15):
                    continue
                result = replies.get(command, {})
                accepted_at = timestamp(result.get("ts"))
                linked = (result.get("message") == message and accepted_at is not None
                          and sent - timedelta(seconds=1) <= accepted_at <= time)
                candidates.append((sent, regular, accepted_at if linked else None))
            reply_matches = [record for record in candidates if record[2] is not None]
            chosen = reply_matches if len(reply_matches) == 1 else candidates
            sent, regular, accepted_at = chosen[0] if len(chosen) == 1 else (None, False, None)
            entries.append({"ticker": ticker, "verdict": side, "acknowledged_at": pd.Timestamp(time),
                            "reference_time": pd.Timestamp(sent or time), "regular_request": bool(regular),
                            "request_linked": sent is not None, "server_result_linked": accepted_at is not None})
    frame = pd.DataFrame.from_records(entries)
    return frame.drop_duplicates(["ticker", "verdict", "acknowledged_at"], ignore_index=True) if entries else frame


def locate(stream, header_end, size, first):
    """Seek close to a time in a client log without scanning an entire trading day."""
    left, right = header_end, size
    while right - left > 64_000:
        mid = (left + right) // 2
        stream.seek(mid)
        if mid != header_end:
            stream.readline()
        here = stream.tell()
        raw = stream.readline()
        if here >= size or not raw or raw[:19] >= first:
            right = mid
        else:
            left = here
    return left


def read_diagnostic_window(path, stamp):
    cutoff = stamp.strftime("%Y-%m-%d %H:%M:%S").encode("ascii")
    earliest = (stamp - pd.Timedelta(seconds=15)).strftime("%Y-%m-%d %H:%M:%S").encode("ascii")
    slack = (stamp - pd.Timedelta(seconds=30)).strftime("%Y-%m-%d %H:%M:%S").encode("ascii")
    with path.open("rb") as handle:
        header = next(csv.reader([handle.readline().decode("utf-8-sig")]), [])
        start = handle.tell()
        size = handle.seek(0, 2)
        handle.seek(locate(handle, start, size, slack))
        while handle.tell() < size:
            raw = handle.readline()
            if not raw or raw[:19] > cutoff:
                break
            if raw[:19] < earliest or not raw.endswith(b"\n"):
                continue
            fields = next(csv.reader([raw.decode("utf-8", errors="replace")]), [])
            if len(fields) == len(header):
                yield dict(zip(header, fields))


def path_classification(side, fields):
    if fields.get("client_signal") != side:
        return "unverified"
    raw, filtered = fields.get("verdict_raw"), fields.get("verdict")
    if raw == side and filtered == side:
        return "both_agree"
    if filtered == side:
        return "filtered_only"
    if raw == side:
        return "raw_only"
    return "unverified"


def client_signals(book, roots):
    files = {}
    for folder in roots:
        for path in folder.glob("auto_entry_diagnostics_*.csv"):
            tail = path.stem.rsplit("_", 1)[-1]
            files.setdefault(tail, {}).setdefault(path.name, path)
    details = {}
    for time, batch in book.groupby("reference_time"):
        at = time.to_pydatetime()
        paths = files.get(at.strftime("%Y%m%d"), {}).values()
        if at.hour == 0 and at.minute == 0:
            paths = [*paths, *files.get((at - timedelta(days=1)).strftime("%Y%m%d"), {}).values()]
        candidates = [row for path in paths for row in read_diagnostic_window(path, at)
                      if row.get("exchange") == "binance" and row.get("decision") == "new_signal"]
        for index, ref in batch.iterrows():
            tick = [row for row in candidates if row.get("ticker") == ref.ticker and row.get("client_signal") == ref.verdict]
            if not tick:
                details[index] = {"gate_path": "unverified", "market_regime": "unknown"}
                continue
            latest = max(row["time"] for row in tick)
            signals = {tuple(row.get(key, "") for key in FEATURES) for row in tick if row["time"] == latest}
            if len(signals) != 1:
                details[index] = {"gate_path": "unverified", "market_regime": "unknown"}
                continue
            record = dict(zip(FEATURES, signals.pop(), strict=True))
            path = path_classification(ref.verdict, record)
            server_verdict = record.pop("verdict")
            details[index] = {**record, "server_verdict": server_verdict, "gate_path": path, "client_observed_at": latest,
                              "market_regime": REGIMES.get(record["regime"], "unknown")}
    return book.join(pd.DataFrame.from_dict(details, orient="index"), validate="one_to_one")


def contract_catalog(book, clock_field):
    symbols = json.loads((ROOT / "history_binance/_symbols.json").read_bytes())
    catalog = {row["coin"]: name for name, row in symbols.items()}
    restored = {}
    if missing := set(book.ticker) - catalog.keys():
        from score_entry_binance_candle_pool_down_short_followup import historical_catalog

        for ticker, rows in book.loc[book.ticker.isin(missing)].groupby("ticker"):
            old, proof = historical_catalog(rows[clock_field].min())
            matches = [name for name, info in old.items() if name.endswith("USDT") and info["coin"] == ticker]
            if len(matches) == 1:
                catalog[ticker] = matches[0]
                restored[ticker] = {"contract": matches[0], **proof}
    return catalog, restored


def settle(book, checked):
    catalog, restored = contract_catalog(book, "acknowledged_at")
    # The acknowledgment is merely an upper bound on fill time. Use the next full traded minute for all proxy entries.
    start = book.acknowledged_at.dt.floor("min") + pd.Timedelta(minutes=1)
    full = book.assign(signal_at=book.acknowledged_at, timestamp=start, complete_at=start + HOLD,
                       contract=book.ticker.map(catalog))
    due = full.complete_at + pd.Timedelta(minutes=2) < checked
    selected = full.loc[due & full.contract.notna()].copy()
    if selected.duplicated(["signal_at", "contract", "verdict"]).any():
        raise ValueError("Each confirmed Binance paper entry must have one unique acknowledgment")
    poses, coverage = rotation.settle({"paper_acknowledgments": selected}, selected.signal_at, checked,
                                      cache=CACHE, symbol_map=catalog)
    # Rotation's legacy field name comes from long-only callers, but its return is already signed by verdict.
    outcomes = poses["paper_acknowledgments"].rename(columns={"gross_long_pct": "gross_direction_pct"})
    physical = outcomes.gross_direction_pct
    result = outcomes.assign(price_direction_correct=physical.gt(0.).where(physical.notna()))
    return result, {**coverage, "total_confirmed": len(full), "matured": int(due.sum()),
                    "restored_archived_contracts": restored, "without_catalog_contract": int((due & full.contract.isna()).sum()),
                    "not_yet_mature": int((~due).sum())}


def metrics(rows):
    p_up = pd.to_numeric(rows.p_up, errors="coerce").where(lambda values: values.between(0., 1.))
    exp4 = pd.to_numeric(rows.exp4, errors="coerce").where(lambda values: values.abs().lt(float("inf")))
    long_score = pd.to_numeric(rows.long_score, errors="coerce").where(lambda values: values.abs().lt(float("inf")))
    short_score = pd.to_numeric(rows.short_score, errors="coerce").where(lambda values: values.abs().lt(float("inf")))
    aligned = p_up.notna() & exp4.notna()
    sign = rows.verdict.eq("LONG")
    display = long_score.notna() & short_score.notna() & long_score.ne(short_score)
    # The dashboard's directional probability and expected return are separate fields.
    consistent = aligned & p_up.ne(.5) & exp4.ne(0.) & sign.eq(p_up.gt(.5)) & sign.eq(exp4.gt(0.))
    paid = rows.net_pct.dropna()
    correct = rows.price_direction_correct.eq(True)
    days = rows.loc[paid.index, "signal_at"].dt.strftime("%Y-%m-%d")
    return {"confirmed": len(rows), "exact_prices_and_funding": len(paid), "price_directions_correct": int(correct.sum()),
            "price_direction_correct_but_lost": int((correct & rows.net_pct.le(0.)).sum()),
            "with_comparable_direction_fields": int(aligned.sum()), "direction_fields_aligned": int(consistent.sum()),
            "with_distinct_side_scores": int(display.sum()),
            "higher_side_score_matches_entry": int((display & sign.eq(long_score.gt(short_score))).sum()),
            "paid": observed_target(paid), "paid_omitting_each_entry_day": {day: observed_target(paid.loc[days.ne(day)])
                for day in sorted(days.unique())}, "paid_omitting_largest_trade": observed_target(paid.drop(paid.idxmax()) if len(paid) else paid),
            "settled_entry_months": int(rows.loc[paid.index, "signal_at"].dt.to_period("M").nunique())}


def nonoverlapping(rows):
    booked, available = [], pd.Timestamp.min
    for row in rows.sort_values(["timestamp", "acknowledged_at", "ticker"]).itertuples():
        if row.timestamp >= available:
            booked.append(row.Index)
            available = row.complete_at
    return rows.loc[booked]


def main():
    checked = pd.Timestamp(kst_now())
    sources = {}
    orders = read_small(ROOTS, "auto_entry_log.csv", sources)
    results = read_small(ROOTS, "server_results.csv", sources)
    book = collect(orders, results, checked)
    if book.empty:
        raise ValueError("No confirmed Binance paper entries appeared in the local order log")
    book = client_signals(book, ROOTS)
    for name in FEATURES:
        if name not in book:
            book[name] = None
    rows, coverage = settle(book, checked)
    groups = {"all": metrics(rows), **{path: metrics(group) for path, group in rows.groupby("gate_path")}}
    disjoint = {"all": metrics(nonoverlapping(rows)),
                "raw_only": metrics(nonoverlapping(rows.loc[rows.gate_path.eq("raw_only")]))}
    by_context = {f"{state}/{side}": metrics(group) for (state, side), group in rows.groupby(["market_regime", "verdict"])}
    flag = next((folder / "prob_filter.json" for folder in ROOTS if (folder / "prob_filter.json").is_file()), None)
    current = json.loads(flag.read_bytes()).get("on") if flag is not None else None
    if type(current) is not bool:
        current = None
    write_json(OUT, {"status": "historical_operational_audit", "observed_at_kst": checked.isoformat(),
                     "fee_per_side": FEE, "slippage_per_side": SLIP, "hold_minutes": HOLD / pd.Timedelta(minutes=1),
                     "probability_filter_saved": current, "sources": sources, "coverage": coverage,
                     "confirmed_entry_paths": book.gate_path.value_counts().to_dict(),
                     "confirmed_entries_linked_to_server_results": int(book.server_result_linked.sum()),
                     "regular_requests_linked": int(book.regular_request.sum()), "four_hour_replay": groups, "by_context": by_context,
                     "nonoverlapping_replay": disjoint,
                     "method": "Use successful Binance paper open acknowledgments only. The first complete minute after the "
                     "acknowledgment anchors a four-hour public quote and funding replay. This is an execution proxy. Resolve the "
                     "historical client signal against pre-request diagnostics; when both verdicts agree the route is not inferable. "
                     "Use exact exchange funding over each replayed hold and separate it from the physical price direction. "
                     "The saved client setting is a current observation and does not infer earlier settings. The same clock may host multiple orders."})
    print("Confirmed orders", len(book), "route attribution", book.gate_path.value_counts().to_dict(), flush=True)
    for label, row in groups.items():
        paid = row["paid"]
        print(label, row["price_directions_correct"], "correct price sides", paid["wins"], "/", paid["n"],
              "wins after costs", round(paid["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
