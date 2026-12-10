"""Replay Binance simultaneous entries and chronological same-direction exposure limits."""
import argparse
from collections import deque

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_signal_model_audit as signal_model
from score_entry_net_policy_audit import EXCHANGES, MIN_CALIBRATION, ROOT, STATES, TARGET, kst_now, performance
from score_entry_policy_stability_audit import START, choose_scores, policy_report, target_hit
from score_entry_relative_cut_audit import MAX_SETTLEMENT_WINDOW, comparison_groups
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_binance_capacity_audit.json"
CAPS = (1, 2, 3)


def allocate(rows, *, score="probability"):
    """Rank only entries in the same observed snapshot; keep older allocations until expiry."""
    open_until = {"LONG": deque(), "SHORT": deque()}
    chosen, snapshots = [], []
    for (stamp, side), group in rows.groupby(["timestamp", "verdict"], sort=True):
        active = open_until[side]
        while active and active[0] <= stamp:
            active.popleft()
        limit = group.capacity.dropna().min() if group.capacity.notna().any() else None
        if score is None:
            order = group.sort_values("ticker")
        else:
            order = group.sort_values([score, "ticker"], ascending=[False, True])
        available = len(group) if limit is None else max(0, int(limit) - len(active))
        accepted = order.head(available)
        chosen.extend(accepted.index)
        active.extend([stamp + MAX_SETTLEMENT_WINDOW] * len(accepted))
        snapshots.append({"timestamp_kst": stamp.isoformat(), "direction": side, "signals": len(group),
                          "entries": len(accepted), "capacity": int(limit) if limit is not None else None,
                          "active_after_entry": len(active)})
    return rows.loc[chosen], snapshots


def candidate_limit(known, simulations, state, side):
    for source, context in comparison_groups(known, state, side):
        if len(context) < MIN_CALIBRATION or context.block_start.nunique() < 2:
            continue
        options = []
        before = context.logged_net
        for cap, replayed in simulations.items():
            under_cap = replayed.loc[replayed.index.intersection(context.index)]
            net = under_cap.logged_net
            if len(under_cap) < MIN_CALIBRATION or under_cap.block_start.nunique() < 2 or not target_hit(net):
                continue
            if net.sum() <= before.sum() or net.gt(0).mean() < before.gt(0).mean():
                continue
            if not all(target_hit(under_cap.loc[under_cap.block_start.ne(omitted), "logged_net"])
                       for omitted in under_cap.block_start.unique()):
                continue
            options.append((float(net.sum()), len(net), cap))
        if options:
            return {"capacity": max(options)[2], "source": source, "known_outcomes": len(context)}
    return {"capacity": None, "source": "no_supported_limit", "known_outcomes": len(known)}


def planned_capacities(accepted):
    rows = accepted.assign(capacity=float("nan"))
    decisions = []
    for begin, test in rows.groupby("block_start", sort=True):
        prior = accepted.loc[accepted.complete_at.lt(begin)]
        assert prior.timestamp.lt(begin).all()
        simulations = {cap: allocate(prior.assign(capacity=cap))[0] for cap in CAPS}
        criteria = []
        for (state, side), group in test.groupby(["market_regime", "verdict"], sort=False):
            settings = candidate_limit(prior, simulations, state, side)
            if settings["capacity"] is not None:
                rows.loc[group.index, "capacity"] = settings["capacity"]
            criteria.append({"market_regime": state, "direction": side, **settings})
        decisions.append({"block_start_kst": begin.isoformat(), "earlier_settled_inputs": len(prior),
                          "latest_known_outcome_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                          "criteria": criteria})
    return rows, decisions


def report(ledger, planned, now):
    selected, snapshot_audit = allocate(planned)
    blind, _ = allocate(planned, score=None)
    membership = ["timestamp", "verdict"]
    assert selected.groupby(membership).size().equals(blind.groupby(membership).size())
    result = policy_report(ledger, selected, now)
    result["alphabetical_rank_at_same_capacity"] = performance(blind.logged_net)
    result["snapshot_capacity"] = snapshot_audit
    return result


def concentration(rows):
    snapshots = rows.groupby(["timestamp", "verdict"], sort=True)
    largest = snapshots.size().idxmax() if len(rows) else None
    largest_rows = snapshots.get_group(largest) if largest is not None else rows
    return {
        "same_time_direction_groups": snapshots.ngroups,
        "multi_signal_groups": int(snapshots.size().gt(1).sum()),
        "largest_group_kst": largest[0].isoformat() if largest is not None else None,
        "largest_group_direction": largest[1] if largest is not None else None,
        "largest_group": performance(largest_rows.logged_net),
        "without_largest_group": performance(rows.loc[~rows.index.isin(largest_rows.index), "logged_net"]),
    }


def evaluate(ledger, now):
    rows, _ = choose_scores(ledger, now)
    accepted = rows.loc[rows.current_adaptive]
    dynamic, settings = planned_capacities(accepted)
    policies = {"uncapped": report(rows, accepted.assign(capacity=float("nan")), now)}
    for cap in CAPS:
        policies[f"same_direction_{cap}"] = report(rows, accepted.assign(capacity=cap), now)
    policies["past_selected_capacity"] = report(rows, dynamic, now)
    return {"concentration": concentration(accepted), "policies": policies, "chronological_limits": settings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        all_signals = []
        for venue in EXCHANGES:
            data = signal_model.prepare(venue, now)
            all_signals.append(data)
            print(venue, "settled signals", len(data), flush=True)
        _, _, scores = signal_model.evaluate(pd.concat(all_signals, ignore_index=True), START, now)
    binance = scores.loc[scores.venue.eq("binance")] if not scores.empty else scores
    output = {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Use the same Binance chronological score, accepted signals, next-quote fill and 4h costs. Apply a maximum number of overlapping same-direction entries, conservatively reserving 4h22m after each signal. Rank only signals sharing an exact observable snapshot; earlier choices are never changed. The alphabetical control has identical accepted counts by timestamp and direction. The dynamic capacity uses only pre-block settled outcomes, requiring covered trades across older blocks, the 55 percent target, and positive net after each older block omission. With insufficient evidence, use the existing uncapped gate.",
        "binance": evaluate(binance, now) if not binance.empty else {},
    }
    write_json(OUTPUT, output)
    for name, item in output["binance"].get("policies", {}).items():
        print(name, item["all"], item["alphabetical_rank_at_same_capacity"], flush=True)


if __name__ == "__main__":
    main()
