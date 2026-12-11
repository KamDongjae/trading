"""Audit the frozen rotation admission rules on unused, non-overlapping clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
MODE = "calibrated_with_price_context"
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_frozen_clock_audit")


def frozen_rules(source):
    if (source["fee_per_side"], source["slippage_per_side"], source["entry_delay_minutes"], source["hold_minutes"]) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("Frozen model and unused-clock evaluation must use the same execution costs")
    fits = {pd.Timestamp(month["month_kst"]): month["fits"][MODE] for month in source["monthly_fits"]}
    rules = {}
    for entry in source["results"][MODE]["threshold_fits"]:
        month = pd.Timestamp(entry["month_kst"])
        choices = {key: rule["rule"]["cut"] for key, rule in entry["decisions"].items() if rule["rule"] is not None}
        if not choices:
            continue
        records = (entry["latest_known_exit_kst"], *(head["latest_exit_kst"] for head in fits[month].values()))
        if any(pd.Timestamp(stamp) + AUDIT.SETTLEMENT_LAG >= month for stamp in records if stamp is not None):
            raise ValueError("A frozen rule contains a settlement unavailable at its monthly decision")
        rules[month] = (fits[month], choices)
    return rules


def predict(rows, fits):
    predictions = {}
    for label, fit in fits.items():
        values = model.design(rows, label, context=True)
        if fit["fit"] == "prior_no_calibration":
            predictions[label] = rows["movement_prior" if label == "moved" else "direction_prior"]
            continue
        if set(values.columns) != set(fit["coefficients"]):
            raise ValueError("Frozen coefficients do not match the pre-entry model features")
        weights = pd.Series(fit["coefficients"]).reindex(values.columns)
        predictions[label] = pd.Series(expit(values.to_numpy() @ weights.to_numpy()), index=rows.index)
    return rows.join(model.combine(predictions["moved"], predictions["long_won"]))


def eligible_offers(tape, rules):
    offers = []
    for month, rows in tape.loc[tape.capacity_known].groupby("block_start", sort=True):
        if month not in rules:
            continue
        fits, cutoffs = rules[month]
        actions = model.actions(predict(rows, fits))
        cut = (actions.market_regime + "/" + actions.verdict).map(cutoffs)
        offers.append(actions.loc[actions.probability.ge(cut)])
    return pd.concat(offers, ignore_index=True) if offers else tape.iloc[:0]


def reuse_thresholds(tape, rules):
    return model.allocate(eligible_offers(tape, rules))


def separate_from(tape, control):
    original = control[["timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    starts, ends = original.timestamp.to_numpy(), original.complete_at.to_numpy()
    if len(original) <= 0:
        return tape
    if (starts[1:] < ends[:-1]).any() or (starts >= ends).any():
        raise ValueError("Development slots must be non-overlapping, positive holding intervals")
    # The most recent development slot beginning before the test exit is the only possible overlap.
    last = starts.searchsorted(tape.complete_at.to_numpy(), side="left") - 1
    return tape.loc[(last < 0) | (ends[last] <= tape.timestamp.to_numpy())]


def settle(rows, observed):
    if not len(rows):
        return rows, {"minute_paths": 0, "exact_funding": 0, "funding_errors": []}
    booked = rows.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    paths, quotes = rotation.native.cash.archive.BRACKETS.minute_paths(booked)
    quoted = booked.loc[booked.index.isin(paths)]
    endpoints = {key: (path[0, 0], path[-1, 3]) for key, (path, _) in paths.items()}
    fill = pd.DataFrame.from_dict(endpoints, orient="index", columns=["entry", "exit"]).reindex(quoted.index)
    gross, net = rotation.native.cash.entry_returns(quoted.verdict, fill.entry, fill.exit)
    priced = rotation.funded_receipts(quoted.assign(net_pct=net), endpoints, observed)
    exact = priced.mark_open_estimates.eq(0) & priced.all_in_net_pct.notna()
    evidence = {"minute_paths": len(quoted), "exact_funding": int(exact.sum()), "minute_quotes": quotes,
                "funding_errors": rotation.native.cash.receipts(priced.loc[~exact])}
    audited = priced.assign(net_pct=priced.all_in_net_pct.where(exact), gross_pct=gross,
                            price_net_pct=net, trading_cost_pct=gross - net)
    quantities = ["net_pct", "gross_pct", "price_net_pct", "trading_cost_pct", "funding_pct"]
    return booked.drop(columns="net_pct").join(audited[quantities], validate="one_to_one"), evidence


def verify_replay(development, rules, frozen):
    published = frozen["results"][MODE]["adaptive_holdout"]["result"]
    known = reuse_thresholds(development, rules)
    reproduced = AUDIT.quality(known)
    a, b = reproduced["verified"], published["verified"]
    if (reproduced["booked"] != published["booked"] or a["wins"] != b["wins"]
            or not np.isclose(a["sum_net_pct"], b["sum_net_pct"], rtol=0., atol=1e-10)):
        raise ValueError("Frozen coefficients and thresholds did not reproduce the published development trades")
    return known, reproduced


def evaluate(sample):
    known = sample.dropna(subset=["net_pct"])
    fields = ["signal_at", "timestamp", "complete_at", "contract", "market_regime", "verdict", "probability",
              "gross_pct", "price_net_pct", "trading_cost_pct", "funding_pct", "net_pct"]
    details = sample.reindex(columns=fields).copy()
    for field in ("signal_at", "timestamp", "complete_at"):
        details[field] = details[field].map(pd.Timestamp.isoformat, na_action="ignore")
    details = details.astype(object)
    return {"all": costs.robust(sample),
            "by_regime_and_direction": {f"{state}/{side}": costs.robust(group)
                                        for (state, side), group in sample.groupby(["market_regime", "verdict"])},
            "score_order": score_win_order(known, "probability", ("block_start", "market_regime", "verdict")),
            "by_month": {month.isoformat(): AUDIT.quality(group) for month, group in sample.groupby("block_start")},
            "trades": details.where(details.notna(), None).to_dict("records")}


def continued_rules(months, rules):
    previous = None
    continued = {}
    for month in sorted(months):
        if month in rules:
            previous = month
        elif previous is not None:
            continued[month] = previous
    return continued


def audit_calendar(available, development, rules, observed):
    available = available.loc[available.block_start.isin(rules)]
    separate = separate_from(available, development)
    candidates = reuse_thresholds(separate, rules)
    print("Unused", separate.signal_at.nunique(), "non-overlapping clocks, of", available.signal_at.nunique(),
          "available;", len(candidates), "met the frozen admission rule", flush=True)
    result, pricing = settle(candidates, observed)
    if len(result) and len(separate_from(result, development)) != len(result):
        raise ValueError("Validation trades overlap a development trade")
    return result, {"candidates_by_month": {month.isoformat(): {"original_clock_count": rows.signal_at.nunique(),
                                                                "nonoverlapping_clock_count": separate.loc[separate.block_start.eq(month)].signal_at.nunique(),
                                                                "booked_by_frozen_cut": int(candidates.block_start.eq(month).sum())}
                                              for month, rows in available.groupby("block_start")},
                    "pricing": pricing, "holdout": evaluate(result)}


def main(args):
    frozen_bytes = args.frozen_report.read_bytes()
    source = json.loads(frozen_bytes)
    rules = frozen_rules(source)
    references, books, _ = model.load_panel(args)
    if source["references"] != references:
        raise ValueError("The frozen rules and historical quotes use different proposal archives")
    development = model.panel(books)
    before, reproduced = verify_replay(development, rules, source)
    scan_refs, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if scan_refs != references:
        raise ValueError("The unused clocks must start from the same archived market calendar")
    calendar_months = calendar.index.to_period("M").to_timestamp()
    continued = continued_rules(calendar_months.unique(), rules)
    months = set(rules) | set(continued)
    ranked, coverage = rotation.scan(calendar.loc[calendar_months.isin(months)])
    available = model.panel({name: rows.assign(net_pct=np.nan, short_net_pct=np.nan) for name, rows in ranked.items()})
    available = available.loc[available.signal_at.ge(model.HOLDOUT)]
    observed = min(rotation.native.cash.recent.kst_now(), rotation.native.cash.recent.movement.exchange_clock())
    result, exact_replay = audit_calendar(available, development, rules, observed)
    held, persistence = audit_calendar(available, development, {month: rules[first] for month, first in continued.items()}, observed)
    if len(result) and len(separate_from(result, before)) != len(result):
        raise ValueError("Validation trades overlap a reproduced strategy trade")
    combined = model.allocate(pd.concat([result, held]))
    combined_check = evaluate(combined)
    write_json(OUT, {"source_report_sha256": sha256(frozen_bytes).hexdigest(), "references": references, "mode": MODE,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "frozen_thresholds": {month.isoformat(): rule[1] for month, rule in rules.items()},
                     "development_reproduced": reproduced, "scan": coverage, "development_clocks": development.signal_at.nunique(),
                     "monthly_replay": exact_replay, "continued_rule_diagnostic": {
                         "rule_month_for_each_new_month": {month.isoformat(): first.isoformat() for month, first in continued.items()},
                         **persistence},
                     "update_or_continue_diagnostic": {"available_before_booking": len(result) + len(held),
                                                       "holdout": combined_check},
                     "protocol": ("Replay the earlier model and thresholds without retraining. First reproduce the development "
                                  "trades, then reject every candle whose execution-to-exit window intersects any development "
                                  "window. Only the previously frozen month, regime and side thresholds can admit a new position. "
                                  "Keep each accepted contract and side fixed when checking five-minute entry, four-hour exit and "
                                  "exact accrued funding. The unused windows can share calendar dates with the original sample. "
                                  "Separately test reusing the last calibrated rule through months without a replacement, "
                                  "and rebook both test calendars together under a single active-position limit.")})
    print("Non-overlap outcome", exact_replay["holdout"]["all"]["result"]["verified"],
          "continued calendar", combined_check["all"]["result"]["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--funding-receipts", type=Path)
    parser.add_argument("--study-panel", type=Path)
    parser.add_argument("--frozen-report", type=Path, default=model.OUT)
    main(parser.parse_args())
