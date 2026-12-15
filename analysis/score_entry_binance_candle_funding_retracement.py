"""Evaluate a closed-hour excursion retracement signal on verified funded entries."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_break_even as breakeven
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_retracement")
RULES = ("contract_retracement", "leader_retracement", "either_retracement")
MIN_RETRACE = .5
CONTRACT_EXCURSION = 2.
LEADER_EXCURSION = 1.5


def path_features(bars):
    clean = rotation.clean_hours(bars)
    opened = np.log(clean.open).shift(3)
    closed = np.log(clean.close)
    high, low = np.log(clean.high), np.log(clean.low)
    prior_range = (high - low).shift(4).rolling(24).mean()
    scale = prior_range.where(prior_range.gt(0.))
    long_excursion = high.rolling(4).max() - opened
    short_excursion = opened - low.rolling(4).min()
    return pd.DataFrame({"LONG_excursion": long_excursion / scale, "SHORT_excursion": short_excursion / scale,
                         "LONG_retracement": (long_excursion - (closed - opened)) / long_excursion.where(long_excursion.gt(0.)),
                         "SHORT_retracement": (short_excursion - (opened - closed)) / short_excursion.where(short_excursion.gt(0.))})


def signal_features(rows, history):
    legacy = rotation.ARCHIVE.ARCHIVES[2023]

    def load(ticker):
        return path_features(rotation.breakout.reclaim.candles(ticker, legacy / f"{ticker}.pkl", history / f"binance_{ticker}_1h.csv"))

    def align(features, offers):
        prior = features.reindex(offers.signal_at - rotation.HOUR).set_axis(offers.index)
        longs = offers.verdict.eq("LONG")
        return pd.DataFrame({"excursion": prior.LONG_excursion.where(longs, prior.SHORT_excursion),
                             "retracement": prior.LONG_retracement.where(longs, prior.SHORT_retracement)})

    def contract(item):
        ticker, offers = item
        return align(load(ticker), offers).add_prefix("contract_")

    leaders = {ticker: align(load(ticker), rows).add_prefix(f"{ticker.lower()}_") for ticker in rotation.LEADERS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        contracts = pd.concat(list(pool.map(contract, rows.groupby("ticker"))))
    return rows.join(pd.concat([contracts, *leaders.values()], axis=1), validate="one_to_one")


def keep(rows, rule):
    def reversed_after_move(prefix, excursion):
        return rows[f"{prefix}_excursion"].ge(excursion) & rows[f"{prefix}_retracement"].ge(MIN_RETRACE)

    contract = reversed_after_move("contract", CONTRACT_EXCURSION)
    market = reversed_after_move("btc", LEADER_EXCURSION) & reversed_after_move("eth", LEADER_EXCURSION)
    triggers = {RULES[0]: contract, RULES[1]: market, RULES[2]: contract | market}
    return rows.loc[~triggers[rule]]


def learn(prior):
    if len(prior) < MIN_CALIBRATION or prior.block_start.nunique() < 3:
        return None
    qualified = []
    for rule in RULES:
        selected = keep(prior, rule)
        if not MIN_CALIBRATION <= len(selected) < len(prior) or not costs.robust(selected)["passed_55_and_profit"]:
            continue
        proof = transition.same_count(prior, rule, filter_rule=keep)
        if proof["passed_same_count"]:
            worst = min(result["net_delta_pct"] for result in proof["omit_each_month"].values())
            qualified.append((worst, len(selected), rule))
    if not qualified:
        return None
    worst, n, rule = max(qualified)
    return {"rule": rule, "previous_trades": n, "worst_month_omission_improvement_pct": worst}


def walk(book):
    frames, notes = [], []
    for month, offers in book.loc[book.signal_at.ge(breakeven.FIRST_TEST)].groupby("block_start", sort=True):
        prior = audit.recent(book, month).dropna(subset=["net_pct"])
        decisions = {}
        for (regime, side), rows in offers.groupby(["market_regime", "verdict"]):
            local = prior.loc[prior.market_regime.eq(regime) & prior.verdict.eq(side)]
            rule = learn(local)
            decision = keep(rows, rule["rule"]) if rule else rows.iloc[:0]
            frames.append(decision)
            decisions[f"{regime}/{side}"] = {"earlier_local_trades": len(local), "configuration": rule, "admitted": len(decision)}
        notes.append({"month_kst": month.isoformat(), "latest_known_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                      "decisions": decisions})
    return (pd.concat(frames) if frames else book.iloc[:0]), notes


def evidence(book, prior, reference_name):
    prospective, snapshots = walk(book)
    annual = {}
    for year, rows in book.loc[book.signal_at.ge(breakeven.FIRST_TEST)].groupby(book.signal_at.dt.year):
        base = audit.quality(rows)
        baseline = prior["annual"][str(year)]
        expected = baseline["fixed_calibrated_55"] if reference_name == "calibrated_55" else baseline["risk_gates"]["regime_side_payoffs"]["gate_at_calibrated_55"]
        actual = base["verified"]
        comparator = expected["verified"]
        if (actual["n"], actual["wins"]) != (comparator["n"], comparator["wins"]) or not np.isclose(
                actual["sum_net_pct"], comparator["sum_net_pct"], atol=1e-10, rtol=0.):
            raise ValueError("The previous booked entries must match before applying a retracement veto")
        known = rows.dropna(subset=["contract_excursion", "btc_excursion", "eth_excursion"])
        calendar = prospective.loc[prospective.signal_at.dt.year.eq(year)]
        annual[str(year)] = {"original_book": base, "complete_pre_entry_bar_paths": len(known),
                             "fixed": {rule: transition.same_count(rows, rule, filter_rule=keep) for rule in RULES},
                             "by_regime_and_side": {f"{state}/{side}": {
                                 "original": audit.quality(cell),
                                 **{rule: transition.same_count(cell, rule, filter_rule=keep) for rule in RULES}}
                                 for (state, side), cell in rows.groupby(["market_regime", "verdict"])},
                             "qualified_monthly": costs.robust(calendar)}
    return {"annual": annual, "monthly_decisions": snapshots}


def main(args):
    source_bytes = breakeven.OUT.read_bytes()
    prior = json.loads(source_bytes)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != prior["references"] or tuple(prior[field] for field in settings) != (audit.FEE, audit.SLIP, 5, 240):
        raise ValueError("Require the prior funded break-even benchmark and the same four-hour timing and costs")
    scored, _ = audit.forecast(ledger, "probability")
    rated, _ = breakeven.forecast(scored)
    eligible = rated.loc[rated.calibrated.ge(TARGET)]
    books = {"calibrated_55": audit.execute(eligible, "calibrated"),
             "positive_local_edge": audit.execute(eligible.loc[eligible.local_edge.gt(0.)], "calibrated")}
    common = pd.concat(books.values(), ignore_index=True).drop_duplicates(audit.ACTION)
    featured = signal_features(common, args.hourly_history).set_index(audit.ACTION, drop=False).rename_axis(
        ["clock_key", "contract_key", "side_key"])
    results = {name: evidence(featured.loc[pd.MultiIndex.from_frame(book[audit.ACTION])], prior, name)
               for name, book in books.items()}
    write_json(OUT, {"references": refs, "source_break_even_sha256": sha256(source_bytes).hexdigest(),
                     "exact_funding_coverage": coverage, **{field: prior[field] for field in settings},
                     "minimum_retracement": MIN_RETRACE, "contract_excursion_in_prior_hour_ranges": CONTRACT_EXCURSION,
                     "leader_excursion_in_prior_hour_ranges": LEADER_EXCURSION, "results": results,
                     "protocol": ("Compare only omissions of already booked calibrated-55 or positive-local-edge positions. "
                         "Read the completed four-hour OHLC path, measure the favorable excursion from its first open, and test "
                         "whether price gave back at least half before the signal. Scale excursions by the preceding 24 closed "
                         "hourly ranges. Require prior local win, payoff and matched-count stability when learning monthly vetoes.")})
    print("2026 positive-local-edge veto results", {
        rule: (item["selected"]["verified"]["n"], item["selected"]["verified"]["wins"], item["net_delta_pct"])
        for rule, item in results["positive_local_edge"]["annual"]["2026"]["fixed"].items()}, flush=True)


if __name__ == "__main__":
    parser = audit.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--hourly-history", type=Path, required=True)
    main(parser.parse_args())
