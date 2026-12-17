"""Price fresh Binance USD-M clocks selected by the frozen payoff rule."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_payoff_distribution as payoff
import score_entry_binance_candle_funded_range_pair_transfer as past_ranges
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, DENSE = payoff.AUDIT, payoff.dense
OUT = payoff.OUT.with_stem("score_entry_binance_candle_funded_frozen_payoff_transfer")
ROTATION, HOLDOUT = DENSE.market.ROTATION, DENSE.market.HOLDOUT
FLOOR = .45
WIDE_CLOCKS_PER_REGIME = 24
LEGACY = "untested_original_proposals"
WIDE = "independent_liquid_universe"
FIELDS = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime", "ticker", "contract", "verdict"]


def prior_windows(args, book, refs, observed, *, since=payoff.direction.BOUNDARY):
    snapshot = joblib.load(args.rotation_panel)
    if any(snapshot["references"][key] != refs[key] for key in ("funding_sha256", "spacing_sha256")):
        raise ValueError("The prior rotation intervals need to come from the original market archive")
    used, exclusions = past_ranges.previously_used(pd.concat(snapshot["books"].values()), observed, since=since)
    earlier_ranges = json.loads(past_ranges.OUT.read_bytes())
    extra = [record["signal_at"] for calendar in earlier_ranges["calendars"].values()
             for record in calendar["matched_orders"].get("original", [])]
    range_starts = pd.to_datetime(extra, format="ISO8601") + ROTATION.ENTRY
    range_windows = pd.DataFrame({"timestamp": range_starts, "complete_at": range_starts + ROTATION.HOLD})
    archive, identity, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if identity != refs:
        raise ValueError("The exclusion ledger needs the original settled transaction archive")
    paid = archive.loc[archive.signal_at.ge(since) & archive.net_pct.notna()]
    blocked = past_ranges.merge_windows(pd.concat([book, used, paid, range_windows], ignore_index=True))
    return blocked, {**exclusions, "earlier_payoff_positions": len(book), "earlier_exact_archive_actions": len(paid),
                     "earlier_range_pair_clocks": len(extra)}


def archived_calendar(args, refs, year):
    keys = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    overlap = AUDIT.realized.overlap
    stored = overlap.cached_proposals(args.expanded_cache, year, keys)
    if stored is None:
        raise ValueError(f"Missing the verified original {year} two-proposal calendar")
    proposals = stored["proposals"]
    original = overlap.plan.blend.direction.action(proposals)
    return proposals, original


def eligibility(args, book, refs, observed):
    blocked, exclusions = prior_windows(args, book, refs, observed)
    proposals, original = archived_calendar(args, refs, 2026)
    unused = DENSE.windows.separate_from(original, blocked)
    legacy = unused.loc[(unused.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed), [*FIELDS, "probability"]].copy()
    legacy = legacy.reset_index(drop=True).assign(cohort=LEGACY)
    market = payoff.funded.market_history(observed)
    states = market.loc[market.market_state.notna(), "market_state"].rename("market_regime")
    all_clocks = pd.DataFrame({"signal_at": states.index, "market_regime": states.to_numpy()})
    all_clocks = all_clocks.assign(timestamp=all_clocks.signal_at + ROTATION.ENTRY)
    all_clocks["complete_at"] = all_clocks.timestamp + ROTATION.HOLD
    prior_regimes = all_clocks.loc[all_clocks.signal_at.ge(payoff.direction.BOUNDARY)
                                  & (all_clocks.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed)]
    wide_exclusions = past_ranges.merge_windows(pd.concat([blocked, proposals], ignore_index=True))
    available = DENSE.windows.separate_from(prior_regimes, wide_exclusions)
    clocks, counts = HOLDOUT.sample_clocks(available, wide_exclusions, per_state=WIDE_CLOCKS_PER_REGIME,
                                           salt="payoff-frozen-usdm-45-v1")
    wide = available.loc[available.signal_at.isin(clocks)].copy()
    wide["block_start"] = wide.signal_at.dt.to_period("M").dt.start_time
    exact_2026_actions = exclusions.pop("earlier_exact_archive_actions")
    proof = {**exclusions, "earlier_exact_2026_actions": exact_2026_actions,
             "archived_clocks_reserved_for_other_calendar": proposals.signal_at.nunique(),
             "legacy_clocks": len(legacy), "wide_available_clocks_by_regime": counts,
             "wide_sampled_clocks_by_regime": wide.market_regime.value_counts().to_dict()}
    return legacy, wide, proof


def score_features(legacy, wide, *, since=payoff.direction.BOUNDARY, supplemental=None, history=None, include_turnover=False,
                   catalog=None):
    path = history if history is not None else ROTATION.ARCHIVE.ROOT / "history_binance"
    if catalog is None:
        catalog = json.loads((path / "_symbols.json").read_text(encoding="utf-8-sig"))
    subtypes = path / "_subtypes.json"
    kinds = json.loads(subtypes.read_text(encoding="utf-8-sig")) if subtypes.is_file() else {}
    active = {(symbol, meta["coin"]) for symbol, meta in catalog.items() if not wide.empty and symbol.endswith("USDT")
              and (kinds.get(meta["coin"]) or ["COIN"])[-1] == "COIN"}
    # A sealed historical contract retains its ticker even if the live catalog later removes it.
    frozen = {}
    if not legacy.empty:
        listed_ticker = legacy.contract.map({symbol: meta["coin"] for symbol, meta in catalog.items()})
        ticker = legacy.get("ticker", listed_ticker)
        ticker = ticker.mask(ticker.eq(legacy.contract) & listed_ticker.notna(), listed_ticker).fillna(listed_ticker)
        frozen = dict(tuple(legacy.groupby([legacy.contract, ticker])))
    members = active | frozen.keys()
    btc = DENSE.asset_features(DENSE.market.bars(path / "binance_BTC_1h.csv"))[["r4", "r24"]]
    btc = btc.rename(columns={"r4": "btc_r4", "r24": "btc_r24"}).shift(freq=DENSE.HOUR)

    def read(item):
        contract, ticker = item
        filename = path / f"binance_{ticker}_1h.csv"
        if not filename.is_file():
            return []
        bars = DENSE.market.bars(filename).loc[since - pd.Timedelta(days=3):]
        inputs = DENSE.asset_features(bars)
        if supplemental is not None:
            inputs = inputs.join(supplemental(bars), validate="one_to_one")
        inputs = inputs.shift(freq=DENSE.HOUR)

        def join(rows):
            aligned = inputs.reindex(rows.signal_at).set_axis(rows.index)
            return rows.join(aligned if include_turnover else aligned.drop(columns="typical"))

        parts = []
        if item in active:
            rows = wide.assign(contract=contract, ticker=ticker, verdict=None, cohort=WIDE)
            liquid = inputs.typical.reindex(rows.signal_at).ge(DENSE.market.MIN_QUOTE).to_numpy()
            parts.append(join(rows.loc[liquid]))
        if item in frozen:
            parts.append(join(frozen[item]))
        return parts

    print("Checking closed-hour features for the two unused calendars across", len(members), "USD-M contracts", flush=True)
    books = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, frames in enumerate(pool.map(read, sorted(members)), 1):
            books.extend(rows for rows in frames if len(rows))
            if i % 100 == 0:
                print("Unused-calendar feature histories checked", i, "of", len(members), flush=True)
    if not books:
        return pd.concat([legacy, wide.assign(cohort=WIDE)], ignore_index=True).iloc[:0]
    return DENSE.market_inputs(pd.concat(books, ignore_index=True), btc).dropna(subset=DENSE.FEATURES)


def select(rated):
    long = rated.p_long.ge(rated.p_short)
    frame = rated.assign(chosen_side=np.where(long, "LONG", "SHORT"),
                         confidence=rated.p_long.where(long, rated.p_short),
                         expected_payout=rated.expected_long.where(long, rated.expected_short))
    selected = frame.loc[frame.confidence.ge(FLOOR) & frame.expected_payout.gt(0.)]
    chosen = (selected.sort_values(["confidence", "expected_payout", "contract"], ascending=[False, False, True])
              .drop_duplicates("signal_at").assign(original_side=lambda rows: rows.verdict,
                                                   original_probability=lambda rows: rows.probability,
                                                   verdict=lambda rows: rows.chosen_side))
    ordered = chosen.sort_values("timestamp").assign(probability=lambda rows: rows.confidence)
    orders = AUDIT.BOOK(ordered).sort_values("timestamp") if len(ordered) else ordered
    if orders.timestamp.shift(-1).lt(orders.complete_at).any():
        raise ValueError("The frozen trade selection must fit a single four-hour slot")
    return orders


def evidence(priced):
    known = priced.loc[priced.net_pct.gt(0.)]
    robustness = payoff.direction.costs.robust(priced)
    without_largest = priced.drop(known.net_pct.idxmax()) if len(known) else priced
    after_omission = AUDIT.quality(without_largest)
    return {"observed": robustness, "without_largest_win": after_omission,
            "passed_55_profit_and_largest_win_omission": robustness["passed_55_and_profit"] and AUDIT.qualifies(after_omission),
            "score_order": score_win_order(priced, "confidence", ("block_start", "market_regime", "verdict")),
            "by_regime_and_side": {f"{state}/{side}": payoff.direction.costs.robust(rows)
                                   for (state, side), rows in priced.groupby(["market_regime", "verdict"])}}


def run(args):
    old, refs, digest, _ = payoff.independent_book(args)
    prior_bytes = payoff.OUT.read_bytes()
    prior = json.loads(prior_bytes)
    if refs != prior["references"] or digest != prior["admission_report_sha256"]:
        raise ValueError("The frozen rule must reproduce its prior validation report")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    legacy, wide, excluded = eligibility(args, old, refs, observed)
    hourly, readback = DENSE.closed_features(old)
    cut = DENSE.FOLDS[-1]
    training = hourly.loc[hourly.signal_at.ge(cut - pd.DateOffset(months=12)) & hourly.complete_at.lt(cut)]
    if len(training) != prior["training_folds"][-1]["training_rows"]:
        raise ValueError("The pre-2026 training window changed")
    with threadpool_limits(limits=2):
        fit, note = payoff.fit_bands(training)
        test = payoff.predict_bands(fit, readback.loc[readback.signal_at.ge(cut)])
    saved = pd.DataFrame(prior["predictions"])
    saved["signal_at"] = pd.to_datetime(saved.signal_at, format="ISO8601")
    same = ["signal_at", "contract", "cohort"]
    checks = ["p_long", "p_short", "expected_long", "expected_short"]
    claimed = saved.loc[saved.signal_at.ge(cut)].set_index(same).sort_index()
    current = test.set_index(same).sort_index()
    if not current.index.equals(claimed.index) or not np.allclose(current[checks], claimed[checks], rtol=0., atol=1e-10):
        raise ValueError("The frozen model does not reproduce its existing 2026 scores")
    features = score_features(legacy, wide)
    with threadpool_limits(limits=2):
        rated = payoff.predict_bands(fit, features)
    chosen = select(rated)
    columns = [*FIELDS, "cohort", "original_side", "original_probability", "confidence", "expected_payout"]
    details = chosen[columns].copy()
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        details[key] = details[key].map(pd.Timestamp.isoformat)
    plan = details.astype(object).where(details.notna(), None).to_dict("records")
    identity = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    print("Locked before settlement:", chosen.cohort.value_counts().to_dict(), flush=True)
    report = {"observed_at_kst": observed.isoformat(), "references": refs, "prior_report_sha256": sha256(prior_bytes).hexdigest(),
              "status": "sealed_before_funding", "plan_sha256": identity, "score_floor": FLOOR, "win_floor": TARGET,
              "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
              "calendar_exclusions_and_coverage": excluded, "frozen_training": {"rows": len(training), **note},
              "matched_previous_scores": len(test), "offered_features": rated.cohort.value_counts().to_dict(), "sealed_orders": plan,
              "protocol": ("Reproduce the pre-2026 model on all archived 2026 prices. Reuse the fixed selection on untouched original "
                           "proposals and a separate set of liquid-universe clocks reserved before pricing. On wider clocks select the "
                           "highest qualifying forecasted win probability. A win requires positive net after fees, slippage and funding.")}
    write_json(OUT, report)
    pools = {label: rows.assign(verdict="LONG") for label, rows in chosen.groupby("cohort")}
    if pools:
        settled, coverage = ROTATION.settle(pools, chosen.signal_at, observed, cache=args.new_receipts)
        resolved = pd.concat([rows.assign(verdict=rows.chosen_side, long_net_pct=rows.net_pct,
                                          net_pct=rows.net_pct.where(rows.chosen_side.eq("LONG"), rows.short_net_pct),
                                          original_net=rows.net_pct.where(rows.original_side.eq("LONG"), rows.short_net_pct)
                                          .where(rows.original_side.notna()))
                              for rows in settled.values()]).sort_values("timestamp")
    else:
        resolved = chosen.assign(net_pct=np.nan, long_net_pct=np.nan, short_net_pct=np.nan,
                                 long_funding_pct=np.nan, original_net=np.nan)
        coverage = {"planned_distinct_actions": 0, "minute_paths": 0, "exact_funding": 0}
    outcomes = {label: evidence(resolved.loc[resolved.cohort.eq(label)]) for label in (LEGACY, WIDE)}
    original = resolved.loc[resolved.original_side.notna()]
    if len(original):
        outcomes[LEGACY]["original_side_on_identical_clocks"] = AUDIT.quality(original.assign(net_pct=original.original_net))
    paid_fields = ["net_pct", "long_net_pct", "short_net_pct", "long_funding_pct", "original_net"]
    paid = resolved[paid_fields].astype(object).where(resolved[paid_fields].notna(), None).to_dict("records")
    receipts = [{**order, **cashflows} for order, cashflows in zip(plan, paid, strict=True)]
    write_json(OUT, {**report, "status": "settled", "funding_coverage": coverage, "results": outcomes,
                     "combined": evidence(resolved), "settled_orders": receipts})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    run(parser.parse_args())
