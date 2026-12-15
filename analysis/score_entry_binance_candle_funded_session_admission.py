"""Measure whether completed pre-entry bars can admit stronger session-selected Binance signals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_context_replay as replay
import score_entry_binance_candle_funded_session_direction as direction
import score_entry_binance_candle_funded_session_movement as session
import score_entry_binance_candle_prefill_loss_filter as matching
import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, ROTATION, HOLDOUT = session.AUDIT, session.ROTATION, session.HOLDOUT
OUT = session.OUT.with_stem("score_entry_binance_candle_funded_session_admission")
BTC = "BTCUSDT"
FIRST_TEST = pd.Timestamp("2026-01-01")
LOOKBACK = pd.DateOffset(months=12)
PREFILL_MINUTES = 4
MIN_RELATIVE_MOVE_PCT = .10
MIN_SIGNED_TAKER_SHARE = .10
PRICE = "relative_price_confirmation"
FLOW = "taker_flow_confirmation"
BOTH = "price_and_flow_confirmation"
ADVERSE = "skip_adverse_relative_price"
CONFIRMATIONS = (PRICE, FLOW, BOTH)


def read_books():
    reports, references, books = {}, None, []
    for source in (session, direction):
        material = source.OUT.read_bytes()
        report = json.loads(material)
        costs = (report["fee_per_side"], report["slippage_per_side"], report["entry_delay_minutes"], report["hold_minutes"])
        if references is None:
            references = report["references"]
        if report["references"] != references or costs != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
            raise ValueError("Session reports must have the same archive, costs and execution timing")
        entries = report["matched_quotes"][session.SESSION] if source is session else report["matched_quotes"]
        book = pd.DataFrame(entries)
        if book.signal_at.tolist() != report["sampled_clocks_kst"] or book[["net_pct", "short_net_pct"]].isna().any(axis=None):
            raise ValueError("Both exact four-hour outcomes are required at every previously sampled clock")
        p_long = book.p_long / book.p_move if source is session else book[direction.NATIVE]
        goes_long = p_long.ge(.5)
        action = np.where(goes_long, "LONG", "SHORT")
        score = book.p_move * p_long.where(goes_long, 1. - p_long)
        realized = book.net_pct.where(goes_long, book.short_net_pct)
        books.append(book[["signal_at", "contract", "market_regime"]].assign(verdict=action, probability=score, net_pct=realized))
        reports[source.OUT.name] = {"source_sha256": sha256(material).hexdigest(), "positions": len(entries)}
    rows = pd.concat(books, ignore_index=True)
    rows["signal_at"] = pd.to_datetime(rows.signal_at, format="ISO8601")
    rows = rows.sort_values("signal_at").reset_index(drop=True)
    if rows.signal_at.diff().dropna().lt(ROTATION.HOLD).any():
        raise ValueError("The source windows overlap")
    return rows.assign(timestamp=rows.signal_at + ROTATION.ENTRY, complete_at=rows.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                       block_start=rows.signal_at.dt.to_period("M").dt.start_time), reports, references


def read_transfer(references):
    raw = replay.OUT.read_bytes()
    report = json.loads(raw)
    if (report["references"] != references or (report["fee_per_side"], report["slippage_per_side"]) != (AUDIT.FEE, AUDIT.SLIP)
            or (report["entry_delay_minutes"], report["hold_minutes"]) != (5, 240)):
        raise ValueError("The transfer archive must use the same reference, costs and execution window")
    rows = pd.DataFrame(report["held_out_actions"])
    rows["signal_at"] = pd.to_datetime(rows.signal_at, format="ISO8601")
    if not rows.signal_at.ge(FIRST_TEST).all() or rows.net_pct.isna().any():
        raise ValueError("The transfer archive must contain previously verified 2026 outcomes")
    keys = ["signal_at", "contract", "market_regime", "verdict", "net_pct"]
    return rows[keys].assign(probability=rows[["p_long", "p_short"]].max(axis=1), timestamp=rows.signal_at + ROTATION.ENTRY,
                              complete_at=rows.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                              block_start=rows.signal_at.dt.to_period("M").dt.start_time), sha256(raw).hexdigest()


def quote_veto_holdout(references, observed, expanded_cache, receipts):
    raw = HOLDOUT.OUT.read_bytes()
    report = json.loads(raw)
    if report["references"] != references or (report["fee_per_side"], report["slippage_per_side"]) != (AUDIT.FEE, AUDIT.SLIP):
        raise ValueError("The adverse-veto holdout requires the original priced and funded forecast archive")
    clocks = pd.to_datetime(report["sampled_clocks_kst"])
    keys = {key: references[key] for key in ("funding_sha256", "spacing_sha256")}
    proposals = HOLDOUT.paired.OVERLAP.cached_proposals(expanded_cache, FIRST_TEST.year, keys)["proposals"]
    priced = HOLDOUT.two_contract_tape(proposals.loc[proposals.signal_at.isin(clocks)])
    positions, coverage = HOLDOUT.competing.settle_alternatives(priced, observed, receipts)
    if coverage["exact_funding"] != len(priced):
        raise ValueError("A previously verified balanced holdout quote did not reconcile")
    actions = HOLDOUT.model.actions(positions.assign(net_pct=positions.long_net, short_net_pct=positions.short_net))
    book = HOLDOUT.model.allocate(actions)
    baseline = HOLDOUT.costs.robust(book)["result"]["verified"]
    original = report["results"]["original"]["all_signal_clocks"]["result"]["verified"]
    if len(book) != len(clocks) or baseline != original:
        raise ValueError("The adverse-veto holdout did not reproduce the published original entries")
    fields = ["signal_at", "contract", "market_regime", "verdict", "probability", "net_pct", "timestamp", "complete_at", "block_start"]
    return book[fields].reset_index(drop=True), {"report_sha256": sha256(raw).hexdigest(), "original_funding_coverage": coverage}


def prefill(tape, start):
    fields = ["open", "close", "quote_volume", "taker_buy_quote", "trades"]
    values = tape.reindex(pd.date_range(start, periods=PREFILL_MINUTES, freq="min"))[fields].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values[:, [0, 1, 2, 4]] <= 0).any()
            or (values[:, 3] < 0).any() or (values[:, 3] > values[:, 2]).any()):
        return np.nan, np.nan
    return 100. * np.log(values[-1, 1] / values[0, 0]), 2. * values[:, 3].sum() / values[:, 2].sum() - 1.


def confirmation(rows, observed):
    catalog = json.loads((ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    rows = rows.assign(ticker=rows.contract.map({key: v["coin"] for key, v in catalog.items()}))
    quote_rows = rows.assign(timestamp=rows.signal_at, complete_at=rows.signal_at + pd.Timedelta(minutes=PREFILL_MINUTES))
    mapped, tapes, _, coverage = minute.load_quote_windows(quote_rows, market_contract=BTC, flow=True, observed=observed)
    if not mapped.contract.equals(rows.contract):
        raise ValueError("The canonical symbol map changed a settled contract")
    values = []
    for row in rows.itertuples():
        day = (row.signal_at - minute.KST).date().isoformat()
        market, ticker = tapes.get((BTC, day)), tapes.get((row.contract, day))
        if market is None or ticker is None:
            values.append((np.nan, np.nan))
            continue
        mkt_move, _ = prefill(market, row.signal_at)
        move, imbalance = prefill(ticker, row.signal_at)
        sign = 1. if row.verdict == "LONG" else -1.
        values.append((sign * (move - mkt_move), sign * imbalance))
    measurements = pd.DataFrame(values, columns=["signed_relative_move_pct", "signed_taker_share"], index=rows.index)
    keyed = rows.join(measurements)
    known = measurements.notna().all(axis=1)
    price = known & keyed.signed_relative_move_pct.ge(MIN_RELATIVE_MOVE_PCT)
    flow = known & keyed.signed_taker_share.ge(MIN_SIGNED_TAKER_SHARE)
    adverse_veto = known & keyed.signed_relative_move_pct.gt(-MIN_RELATIVE_MOVE_PCT)
    return keyed.assign(prefill_verified=known, **{PRICE: price, FLOW: flow, BOTH: price & flow, ADVERSE: adverse_veto}), coverage


def in_scope(rows, boundary):
    return rows.loc[(rows.complete_at + AUDIT.SETTLEMENT_LAG).lt(boundary) & rows.signal_at.ge(boundary - LOOKBACK)]


def learn(rows):
    eligible = []
    for name in CONFIRMATIONS:
        selected = rows.loc[rows[name]]
        if len(selected) < MIN_CALIBRATION:
            continue
        proof = HOLDOUT.costs.robust(selected)
        if not proof["passed_55_and_profit"]:
            continue
        omissions = proof["omit_each_month"].values()
        eligible.append({"name": name, "training": proof["result"]["verified"],
                         "worst_month_omission_net_pct": min(x["verified"]["sum_net_pct"] for x in omissions)})
    return max(eligible, default=None, key=lambda x: (x["worst_month_omission_net_pct"], x["training"]["n"]))


def walk(rows, test):
    score_only, combined, certified, logs = [], [], [], []
    for boundary, month in test.groupby("block_start"):
        prior = in_scope(rows, boundary)
        contexts = {}
        for (state, side), group in month.groupby(["market_regime", "verdict"]):
            matching_prior = prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)]
            threshold = float(matching_prior.probability.median()) if len(matching_prior) >= MIN_CALIBRATION else None
            policy = learn(matching_prior)
            contexts[f"{state}/{side}"] = {"earlier_positions": len(matching_prior), "earlier_median_probability": threshold, "certified": policy}
            if threshold is not None:
                confidence = group.probability.ge(threshold)
                score_only.append(group.loc[confidence])
                combined.append(group.loc[confidence & group[BOTH]])
            if policy is not None:
                certified.append(group.loc[group[policy["name"]]])
        logs.append({"month": boundary.isoformat(), "latest_prior_exit": prior.complete_at.max().isoformat() if len(prior) else None,
                     "by_context": contexts})
    trials = {"prior_median_score": score_only, "prior_median_score_and_price_and_flow": combined, "certified_context_confirmation": certified}
    return {name: pd.concat(parts) if parts else test.iloc[:0] for name, parts in trials.items()}, logs


def assess(full, selected):
    reference = matching.matched_count(full, selected, "probability")
    losses = lambda group: int(group.net_pct.lt(0).sum())
    months = sorted(selected.block_start.unique())
    omitted = {}
    for month in months:
        after, before = (group.loc[group.block_start.ne(month)] for group in (selected, reference))
        omitted[month.isoformat()] = {"net_delta_pct": float(after.net_pct.sum() - before.net_pct.sum()),
                                     "loss_count_delta": losses(after) - losses(before)}
    return {"filtered": HOLDOUT.costs.robust(selected), "same_count_score_reference": HOLDOUT.costs.robust(reference),
            "net_delta_pct": float(selected.net_pct.sum() - reference.net_pct.sum()),
            "loss_count_delta": losses(selected) - losses(reference), "omit_each_month": omitted,
            "rank_agreement": score_win_order(selected, "probability", ("block_start", "market_regime", "verdict")),
            "regimes": {name: AUDIT.quality(group) for name, group in selected.groupby("market_regime")}}


def evaluate(history, test):
    calibrated, logs = walk(history, test)
    variants = {"fixed_55_score": test.loc[test.probability.ge(TARGET)],
                **{name: test.loc[test[name]] for name in CONFIRMATIONS}, **calibrated}
    return {name: assess(test, selected) for name, selected in variants.items()}, logs


def run(expanded_cache=None, receipts=None):
    book, sources, references = read_books()
    independent, transfer_hash = read_transfer(references)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    cohorts = [book.assign(cohort="session"), independent.assign(cohort="transfer")]
    veto_audit = None
    if expanded_cache is not None and receipts is not None:
        veto_book, veto_audit = quote_veto_holdout(references, observed, expanded_cache, receipts)
        cohorts.append(veto_book.assign(cohort="balanced_veto_holdout"))
    combined = pd.concat(cohorts, ignore_index=True)
    if combined.signal_at.sort_values().diff().dropna().lt(ROTATION.HOLD).any():
        raise ValueError("The source and transfer clocks overlap")
    tape, coverage = confirmation(combined, observed)
    verified = tape.loc[tape.prefill_verified & tape.cohort.eq("session")]
    test = verified.loc[verified.signal_at.ge(FIRST_TEST)]
    transfer = tape.loc[tape.prefill_verified & tape.cohort.eq("transfer")]
    result, logs = evaluate(verified, test)
    transferred, transfer_logs = evaluate(verified, transfer)
    veto = tape.loc[tape.prefill_verified & tape.cohort.eq("balanced_veto_holdout")]
    adverse_check = {"session_exploratory": assess(test, test.loc[test[ADVERSE]]),
                     "transfer_exploratory": assess(transfer, transfer.loc[transfer[ADVERSE]])}
    if veto_audit is not None:
        adverse_check["separate_balanced_holdout"] = {**veto_audit, "prefill_verified": len(veto),
            "same_clocks_no_filter": HOLDOUT.costs.robust(veto), "comparison": assess(veto, veto.loc[veto[ADVERSE]])}
    details = tape.astype(object)
    for field in ("signal_at", "timestamp", "complete_at", "block_start"):
        details[field] = tape[field].map(pd.Timestamp.isoformat)
    write_json(OUT, {"references": references, "source_reports": sources, "observed_at_kst": observed.isoformat(),
                     "entry_delay_minutes": 5, "minutes_observed_before_entry": PREFILL_MINUTES, "hold_minutes": 240,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "win_floor": TARGET,
                     "minimum_signed_relative_move_pct": MIN_RELATIVE_MOVE_PCT,
                     "minimum_signed_taker_share": MIN_SIGNED_TAKER_SHARE, "minute_coverage": coverage,
                     "all_price_flow_verified": len(verified), "test_price_flow_verified": len(test),
                     "same_clocks_no_filter": HOLDOUT.costs.robust(test), "rule_decisions": logs, "results_2026": result,
                     "transfer_holdout": {"source_sha256": transfer_hash, "offered": len(independent), "price_flow_verified": len(transfer),
                                          "same_clocks_no_filter": HOLDOUT.costs.robust(transfer), "rule_decisions": transfer_logs,
                                          "results": transferred},
                     "adverse_only_price_veto": {"reject_at_or_below_pct": -MIN_RELATIVE_MOVE_PCT, **adverse_check},
                     "observations": details.where(details.notna(), None).to_dict("records"),
                     "protocol": ("Keep the already fixed contract, side, minute-five entry and funding-adjusted four-hour return. "
                                  "Use BTC-relative movement and signed taker flow in four fully closed minutes. At each month boundary "
                                  "freeze confidence and certification using only settled earlier observations. Compare to the original "
                                  "score at the same trade counts within month, regime and direction. The same-count comparator is "
                                  "an offline benchmark. Transfer the unmodified confirmation to a separate previously quoted "
                                  "calendar and keep its results out of all monthly rule decisions.")})
    print("Exact pre-entry observations", len(verified), "of", len(book), "session;", len(transfer), "of", len(independent), "transfer", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded-cache", type=Path)
    parser.add_argument("--holdout-receipts", type=Path)
    args = parser.parse_args()
    if (args.expanded_cache is None) != (args.holdout_receipts is None):
        parser.error("Provide both --expanded-cache and --holdout-receipts to replay the balanced holdout")
    run(args.expanded_cache, args.holdout_receipts)
