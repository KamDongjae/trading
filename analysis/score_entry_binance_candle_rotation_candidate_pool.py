"""Compare all eligible rotation contracts with the frozen two-candidate selector."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_frozen_clock_audit as frozen
import score_entry_binance_candle_rotation_probability as model
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_candidate_pool")
RECEIPT_FIELDS = ("gross_pct", "price_net_pct", "trading_cost_pct", "funding_pct", "net_pct")


def action_index(rows):
    return rows.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])


def source_controls(source):
    records = source["update_or_continue_diagnostic"]["holdout"]["trades"]
    receipts = pd.DataFrame(records)
    for field in ("signal_at", "timestamp", "complete_at"):
        receipts[field] = pd.to_datetime(receipts[field], format="ISO8601")
    exact = receipts[list(RECEIPT_FIELDS)].notna().all(axis=1)
    if not (exact.all() and np.allclose(receipts.price_net_pct + receipts.funding_pct, receipts.net_pct, rtol=0., atol=1e-10)
            and receipts.timestamp.sub(receipts.signal_at).eq(rotation.ENTRY).all()
            and receipts.complete_at.sub(receipts.timestamp).eq(rotation.HOLD).all()):
        raise ValueError("The two-candidate comparator needs exact, reconciled four-hour receipts")
    return action_index(receipts.assign(block_start=receipts.signal_at.dt.to_period("M").dt.to_timestamp()))


def as_tape(books):
    return model.panel({name: book.assign(net_pct=np.nan, short_net_pct=np.nan) for name, book in books.items()})


def pick(offers, controls):
    shared_window = model.allocate(offers.loc[offers.signal_at.isin(controls.signal_at)])
    if sorted(shared_window.signal_at) != sorted(controls.signal_at):
        raise ValueError("The wider candidate search failed to preserve every original matched clock")
    additional = model.allocate(frozen.separate_from(offers, controls))
    return action_index(shared_window), action_index(additional)


def settle(arms, controls, observed):
    candidates = pd.concat(arms.values()).loc[lambda rows: ~rows.index.duplicated()]
    unknown = candidates.loc[~candidates.index.isin(controls.index)]
    checked, evidence = frozen.settle(unknown, observed)
    outcomes = pd.concat([controls[list(RECEIPT_FIELDS)], checked.reindex(columns=RECEIPT_FIELDS)])
    return {name: rows.drop(columns="net_pct").join(outcomes, validate="one_to_one")
            for name, rows in arms.items()}, {"priced_from_prior_exact_receipts": len(candidates) - len(unknown), **evidence}


def matched_comparison(arms, control, *, same_side=True):
    tested = arms.set_index("signal_at", drop=False).sort_index()
    baseline = control.set_index("signal_at", drop=False).sort_index()
    if not (tested.timestamp.equals(baseline.timestamp) and tested.complete_at.equals(baseline.complete_at)):
        raise ValueError("Comparisons must preserve the scheduled entry and exit times")
    if same_side and not tested.verdict.equals(baseline.verdict):
        raise ValueError("Changing the selected contract must preserve the direction")
    comparable = tested.net_pct.notna() & baseline.net_pct.notna()
    before, after = baseline.loc[comparable], tested.loc[comparable]
    better_by = after.net_pct - before.net_pct
    return {"matched_funded_count": len(after), "changed_contract": int(tested.contract.ne(baseline.contract).sum()),
            "before": AUDIT.quality(before), "after": AUDIT.quality(after),
            "net_delta_pct": float(better_by.sum()),
            "losses_avoided": int(before.net_pct.le(0.).sum() - after.net_pct.le(0.).sum()),
            "omit_each_month_net_delta_pct": {month.isoformat(): float(better_by.loc[after.block_start.ne(month)].sum())
                                             for month in sorted(after.block_start.unique())}}


def omission_check(rows):
    known = rows.loc[rows.net_pct.notna()]
    if known.empty:
        return {"largest_win_contribution_pct": None, "worst_one_trade_omitted": None, "worst_one_contract_omitted": None}
    total = known.net_pct.sum()
    contribution = known.net_pct.max()
    worst_trade = known.net_pct.idxmax()
    by_contract = known.groupby("contract").net_pct.sum()
    worst_contract = by_contract.idxmax()
    return {"largest_win_contribution_pct": float(contribution) if contribution > 0. else None,
            "largest_win_share_of_positive_net_pct": float(100 * contribution / total) if total > 0. else None,
            "worst_one_trade_omitted": AUDIT.quality(known.drop(worst_trade)),
            "worst_one_contract_omitted": AUDIT.quality(known.loc[known.contract.ne(worst_contract)])}


def main(args):
    source_bytes = args.frozen_report.read_bytes()
    source = json.loads(source_bytes)
    baseline_bytes = args.previous_audit.read_bytes()
    baseline_report = json.loads(baseline_bytes)
    model_digest = sha256(source_bytes).hexdigest()
    if baseline_report["source_report_sha256"] != model_digest:
        raise ValueError("The wider search must use the frozen scores from the prior non-overlap test")
    historical = joblib.load(args.study_panel)
    references, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if not source["references"] == references == historical["references"] == baseline_report["references"]:
        raise ValueError("The development and candidate universes must use the same sealed clocks")
    rules = frozen.frozen_rules(source)
    development = model.panel(historical["books"])
    frozen.verify_replay(development, rules, source)
    originals = source_controls(baseline_report)
    clock_months = calendar.index.to_period("M").to_timestamp()
    continued = frozen.continued_rules(clock_months.unique(), rules)
    carried = {**rules, **{month: rules[origin] for month, origin in continued.items()}}
    pool, coverage = rotation.scan_pool(calendar.loc[clock_months.isin(carried)])
    reference = as_tape(rotation.rank_pool(pool))
    prior_replay = action_index(frozen.reuse_thresholds(frozen.separate_from(reference, development), carried))
    if not prior_replay.index.equals(originals.index):
        raise ValueError("The original two-candidate policy could not reproduce the earlier exact portfolio")
    broad = as_tape({"full_pool": pool})
    unused = frozen.separate_from(broad, development)
    offers = frozen.eligible_offers(unused, carried)
    shared, extra = pick(offers, originals)
    boundary = pd.concat([development[["timestamp", "complete_at"]], originals[["timestamp", "complete_at"]]], ignore_index=True)
    if len(frozen.separate_from(extra, boundary)) != len(extra):
        raise ValueError("Incremental candidates may not displace a known validation position")
    print("Wider scan", len(unused), "contracts/times in", unused.signal_at.nunique(), "unreserved clocks;",
          len(shared), "matched selections and", len(extra), "new clocks", flush=True)
    observed = min(rotation.native.cash.recent.kst_now(), rotation.native.cash.recent.movement.exchange_clock())
    arms, price = settle({"same_clocks": shared, "incremental_clocks": extra}, originals, observed)
    pair = matched_comparison(arms["same_clocks"], originals)
    write_json(OUT, {"references": references, "frozen_model_sha256": model_digest, "prior_audit_sha256": sha256(baseline_bytes).hexdigest(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "coverage": coverage, "unused_clocks": unused.signal_at.nunique(), "eligible_actions": len(offers),
                     "priced": price, "paired_replacement": pair, "original_fixed_clocks": frozen.evaluate(originals),
                     "same_clocks": frozen.evaluate(arms["same_clocks"]), "incremental_clocks": frozen.evaluate(arms["incremental_clocks"]),
                     "concentration": {"original": omission_check(originals), **{key: omission_check(rows) for key, rows in arms.items()}},
                     "protocol": ("Use the identical frozen monthly movement and direction scores and thresholds. On the previously "
                                  "booked clocks compare the best of the two original candidates with the best eligible contract "
                                  "in the full causal scan. Separately book new clocks without overlapping the development or "
                                  "earlier funded validation trades. Check each new choice against its own exact quotes and funding. "
                                  "Measure sensitivity to removing the most profitable trade or contract.")})
    print("Same clocks net delta", pair["net_delta_pct"], "; additional", AUDIT.quality(arms["incremental_clocks"])["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--frozen-report", type=Path, default=model.OUT)
    parser.add_argument("--previous-audit", type=Path, default=frozen.OUT)
    main(parser.parse_args())
