"""Compare a prefill veto and protective exits on the same funded USD-M entries."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_calibrated_exits as exits
import score_entry_binance_candle_funded_prefill_veto as prefill
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, performance, score_win_order
from simulation_review import write_json


STRESS, EARLY = prefill.stress, exits.EARLY
OUT = prefill.OUT.with_stem("score_entry_binance_candle_funded_prefill_exits")
CACHE = prefill.OUT.parent / ".cache/binance_prefill_exit_funding.json"
FIXED = exits.FIXED
ENTRIES = ("all", "reverse_close", "adverse_range", "both")
EXITS = {FIXED: {}, "net_stop_5": {"stop": 5.}, "stop_5_take_5": {"stop": 5., "take": 5.},
         "paper_trailing": exits.POLICIES["paper_trailing"]}
POLICIES = {f"{entry}/{exit}": (entry, exit) for entry in ENTRIES for exit in EXITS}
BASELINE = f"all/{FIXED}"
CONTEXT = STRESS.LIQUIDITY.GROUPS


def book():
    source = prefill.OUT.read_bytes()
    first = json.loads(source)
    rows, costs, refs = STRESS.incoming()
    if (first["sources"] != refs or first["fixed_cuts"] != prefill.FIXED_CUTS or first["score_floor"] != TARGET
            or any(first[key] != costs[key] for key in STRESS.COST_KEYS)):
        raise ValueError("The joint study must reproduce the exact entry and prefill receipts")
    original = rows.loc[rows.signal_at.ge(STRESS.PAYOFF.ORIGIN.BEFORE_2025)]
    features = pd.DataFrame(first["rated"])
    times = ["signal_at", "timestamp", "complete_at", "last_feature_close"]
    features[times] = features[times].apply(pd.to_datetime, format="ISO8601")
    keys = ["signal_at", "contract", "verdict", "cohort", "market_regime", "timestamp", "complete_at"]
    matched = original.merge(features, on=keys, suffixes=("", "_prefill"), validate="one_to_one")
    if (len(matched) != len(features) or not np.allclose(matched.net_pct, matched.net_pct_prefill, rtol=0., atol=1e-10)
            or not np.allclose(matched.probability, matched.probability_prefill, rtol=0., atol=1e-10)
            or not matched.last_feature_close.eq(matched.signal_at + prefill.BAR_COUNT * prefill.ONE_MINUTE).all()
            or not matched.last_feature_close.lt(matched.timestamp).all()):
        raise ValueError("Prefill clocks, settled costs and directions differ from the original entries")
    path = prefill.minute.archive.ROOT / "history_binance/_symbols.json"
    symbols = json.loads(path.read_text(encoding="utf-8-sig"))
    coins = {row["coin"]: contract for contract, row in symbols.items()}
    tickers = matched.contract.map({key: row["coin"] for key, row in symbols.items()})
    if tickers.isna().any() or not tickers.map(coins).eq(matched.contract).all():
        raise ValueError("The minute quote reader must preserve each USD-M contract")
    return EARLY.position_index(matched.assign(ticker=tickers, log_atr=np.nan)), costs, sha256(source).hexdigest(), len(original)


def included(rows, entry):
    move = rows.signed_move_pct.ge(prefill.FIXED_CUTS["signed_move_pct"] - 1e-10)
    range_ok = rows.signed_adverse_range_pct.ge(prefill.FIXED_CUTS["signed_adverse_range_pct"] - 1e-10)
    kept = {"all": np.ones(len(rows), dtype=bool), "reverse_close": move, "adverse_range": range_ok, "both": move & range_ok}
    return rows.loc[kept[entry]]


def entry_evidence(held):
    actual_4h = STRESS.AUDIT.quality(held)
    order = score_win_order(held, "probability", CONTEXT)
    order_agrees = order["win_loss_pairs"] > 0 and order["winning_score_higher_pct"] > 50.
    omissions = {month.isoformat(): performance(held.loc[held.block_start.ne(month), "net_pct"])["win_pct"]
                 for month in sorted(held.block_start.unique())}
    passed = (len(held) >= MIN_CALIBRATION and len(omissions) >= 3 and actual_4h["verified"]["win_pct"] >= 100. * TARGET
              and order_agrees and all(value >= 100. * TARGET for value in omissions.values()))
    return actual_4h, order, omissions, bool(passed)


def comparison(book, outcomes, candidate):
    held = book.loc[candidate.index]
    fixed = STRESS.LIQUIDITY.original_at_selected_counts(book, held)
    matched = STRESS.LIQUIDITY.contrast(candidate, fixed)
    actual_4h, order, omissions, entry_passed = entry_evidence(held)
    return {"exact_4h_on_selected_entries": actual_4h, "early_exit_vs_same_count_original_4h": matched,
            "four_hour_win_pct_with_month_omissions": omissions, "four_hour_score_order": order,
            "exit_effect_on_same_trades": EARLY.compare(held, candidate, outcomes[FIXED]),
            "passes_joint_gate": entry_passed and matched["passes_profit_win_floor_and_month_omissions"]}


def apply(rows, policy, outcomes):
    entry, exit = POLICIES[policy]
    return outcomes[exit].loc[included(rows, entry).index]


def learn(rows, outcomes):
    eligible = []
    for entry in ENTRIES:
        selected = included(rows, entry)
        if len(selected) < MIN_CALIBRATION or not entry_evidence(selected)[-1]:
            continue
        fixed = STRESS.LIQUIDITY.original_at_selected_counts(rows, selected)
        for exit in EXITS:
            policy = f"{entry}/{exit}"
            if policy == BASELINE:
                continue
            joint = STRESS.LIQUIDITY.contrast(outcomes[exit].loc[selected.index], fixed)
            if joint["passes_profit_win_floor_and_month_omissions"]:
                worst = min(check["net_delta_pct"] for check in joint["omit_each_month"].values())
                eligible.append((worst, joint["delta_net_pct"], policy))
    return max(eligible)[2] if eligible else BASELINE


def adaptive(history, test, outcomes):
    arms, decisions = [], {}
    fallback = {side: learn(rows, outcomes) for side, rows in history.groupby("verdict")}
    for (state, side), group in test.groupby(["market_regime", "verdict"]):
        prior = history.loc[history.verdict.eq(side)]
        local = prior.loc[prior.market_regime.eq(state)]
        enough = len(local) >= MIN_CALIBRATION and local.block_start.nunique() >= 3
        policy = learn(local, outcomes) if enough else fallback.get(side, BASELINE)
        decisions[f"{state}/{side}"] = {"policy": policy, "scope": "regime_and_side" if enough else "side",
                                         "prior_positions": len(local if enough else prior), "available": len(group)}
        arms.append(apply(group, policy, outcomes))
    return pd.concat(arms), decisions


def monthly(archive, test, outcomes):
    if not archive.index.intersection(test.index).empty:
        raise ValueError("The monthly rule cannot learn from the evaluation entries")
    arms, receipts = [], {}
    for month, rows in test.groupby("block_start", sort=True):
        past = archive.loc[archive.complete_at.lt(month)]
        rated, decisions = adaptive(past, rows, outcomes)
        arms.append(rated)
        receipts[month.isoformat()] = {"trained": len(past), "last_settlement_kst": past.complete_at.max().isoformat(),
                                      "decisions": decisions}
    return pd.concat(arms), receipts


def run():
    signals, costs, evidence, original_count = book()
    observed = kst_now()
    paths, quotes = exits.AUDIT.CASH.archive.BRACKETS.minute_paths(signals, observed=observed)
    verified, payments, errors = exits.verify_funding(signals, paths, observed, CACHE)
    covered = verified.dropna(subset=["price_net_pct"])
    if len(covered) != len(signals):
        raise ValueError(f"Verified {len(covered)}/{len(signals)} exact price/funding receipts: {errors[:12]}")
    outcomes, _ = EARLY.funded_exits(covered, paths, payments, policies=EXITS, simulator=exits.simulate)
    print(f"Reconciled fixed-price and funding receipts for {len(covered)}/{original_count} entries", flush=True)
    boundary = STRESS.PAYOFF.ORIGIN.BEFORE_2026
    past, future = covered.loc[covered.complete_at.lt(boundary)], covered.loc[covered.signal_at.ge(boundary)]
    primary = future.cohort.isin(STRESS.PAYOFF.joint.transfer.frontier.INDEPENDENT)
    expansion = future.cohort.str.startswith("new_quote_")
    latest = future.cohort.eq("independent_causal_gate")
    independent = future.loc[primary | expansion | latest]
    adjusted, rules = adaptive(past, independent, outcomes)
    native = future.loc[future.cohort.isin(STRESS.PAYOFF.ORIGIN.TRAIN)]
    walked, monthly_rules = monthly(pd.concat([past, native]), independent, outcomes)
    samples = {"combined_2026": independent, "independent_2026": future.loc[primary],
               "quote_extension_2026": future.loc[expansion], "causal_gate_2026": future.loc[latest]}
    stats = {name: {policy: comparison(rows, outcomes, apply(rows, policy, outcomes)) for policy in POLICIES}
             for name, rows in samples.items()}
    stats["combined_2026"]["frozen_regime_policy"] = comparison(independent, outcomes, adjusted)
    stats["combined_2026"]["monthly_regime_policy"] = comparison(independent, outcomes, walked)
    by_regime = {state: {"baseline": comparison(rows, outcomes, outcomes[FIXED].loc[rows.index]),
                         "monthly": comparison(rows, outcomes, walked.loc[walked.index.intersection(rows.index)])}
                 for state, rows in independent.groupby("market_regime")}
    for name, group in stats.items():
        print(name, {policy: (row["exact_4h_on_selected_entries"]["verified"]["n"],
                              round(row["early_exit_vs_same_count_original_4h"]["selected"]["verified"]["sum_net_pct"], 2),
                              row["passes_joint_gate"]) for policy, row in group.items()}, flush=True)
    fields = ["signal_at", "contract", "verdict", "cohort", "market_regime", "probability", "price_net_pct", "net_pct",
              "optimistic_net_pct", "exit_minute", "exit_reason", "ambiguous_funding", "both_barriers"]
    largest = independent.loc[[independent.net_pct.idxmin()]]
    records = STRESS.TRANSFER.settlement.records
    write_json(OUT, {**costs, "observed_at_kst": observed.isoformat(), "score_floor": TARGET, "prefill_sha256": evidence,
                     "original_positions": original_count, "verified_with_prefill_and_funding": len(covered),
                     "minute_coverage": quotes, "training_positions": len(past), "frozen_before_kst": boundary.isoformat(),
                     "last_training_exit_kst": past.complete_at.max().isoformat(), "entry_rules": ENTRIES, "exit_rules": EXITS,
                     "frozen_regime_rules": rules, "monthly_regime_rules": monthly_rules, "results": stats, "combined_by_regime": by_regime,
                     "largest_full_hold_loss": {name: records(arm.loc[largest.index], fields) for name, arm in outcomes.items()},
                     "protocol": ("Use exact accepted entries with the original costs and reserved four-hour slot. Evaluate the "
                                  "exact four-hour win rate and score ordering on the chosen entries independently of any protective "
                                  "exit. Stops use the adverse gap open, stop priority when barriers share one minute, and adverse "
                                  "funding within an ambiguous exit minute. Compare each policy against the original four-hour score "
                                  "ranking at the same count in each cohort, month, market regime and side. Freeze adaptive rules on "
                                  "completed 2025 outcomes or update each month using additional earlier non-evaluation settlements. "
                                  "This is retrospective chronological evidence.")})


if __name__ == "__main__":
    run()
