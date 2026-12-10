"""Compare cost-aware win cuts with cuts that account for the size of losses."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_context_calibration import PRIOR_WINDOWS, fit_cells, offsets, weighted_windows
from score_entry_directional_model_audit import CONTEXT, same_count
from score_entry_market_state_audit import score_ledgers
from score_entry_net_policy_audit import EXCHANGES, ROOT, TARGET, kst_now, observed_target, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_relative_cut_audit import nonoverlapping_entries
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_payoff_gate_audit.json"
POLICIES = ("current_adaptive", "context_55", "payoff_break_even", "payoff_block_omission", "payoff_capped_gains")
GAIN_QUANTILE = .75


def payoff_stats(history, gain_cap):
    weights = weighted_windows(history)
    wins = history.logged_net.gt(0)
    magnitudes = history.logged_net.abs()
    gains = magnitudes.loc[wins].clip(upper=gain_cap)
    losses = magnitudes.loc[~wins]
    return {name: (float(values.mul(weights.loc[values.index]).sum()), float(weights.loc[values.index].sum()))
            for name, values in (("gain", gains), ("loss", losses))}


def payoffs(history, state, side, gain_cap=None):
    in_cell = history.market_regime.eq(state) & history.verdict.eq(side)
    inside = payoff_stats(history.loc[in_cell], gain_cap)
    outside = payoff_stats(history.loc[~in_cell], gain_cap)
    estimate = {}
    for name in ("gain", "loss"):
        total, count = inside[name]
        parent_total, parent_count = outside[name]
        if parent_count:
            total += PRIOR_WINDOWS * parent_total / parent_count
            count += PRIOR_WINDOWS
        if not count:
            return None
        estimate[name] = total / count
    return estimate


def break_even(estimate):
    return estimate["loss"] / (estimate["gain"] + estimate["loss"])


def earlier_gain_cap(history):
    wins = history.loc[history.logged_net.gt(0), "logged_net"].sort_values()
    weights = weighted_windows(history).loc[wins.index].cumsum()
    if weights.empty:
        return None
    return float(wins.iloc[weights.searchsorted(GAIN_QUANTILE * weights.iloc[-1])])


def forecast(ledger, now):
    rows, _ = choose_scores(ledger, now)
    rows = rows.assign(context_probability=rows.probability, expected_net=np.nan,
                       **{name: False for name in POLICIES if name != "current_adaptive"})
    decisions = []
    for begin, block in rows.groupby("block_start", sort=True):
        past = rows.loc[rows.complete_at.lt(begin)]
        assert past.timestamp.lt(begin).all()
        gain_cap = earlier_gain_cap(past)
        shifts = fit_cells(past)[1]
        older_blocks = list(past.block_start.unique())
        omissions = [past.loc[past.block_start.ne(previous)] for previous in older_blocks] if len(older_blocks) > 1 else []
        settings = []
        for (state, side), group in block.groupby(["market_regime", "verdict"], sort=False):
            shift = shifts[state][side]["shift"]
            probability = expit(offsets(group.probability) + shift) if shift else group.probability
            estimate = payoffs(past, state, side)
            capped = payoffs(past, state, side, gain_cap)
            break_even_rate = break_even(estimate) if estimate is not None else None
            omissions_rates = [break_even(p) if p is not None else None
                               for p in (payoffs(sample, state, side) for sample in omissions)]
            stable_rate = max(omissions_rates) if omissions_rates and None not in omissions_rates else None
            cut = max(TARGET, break_even_rate) if break_even_rate is not None else TARGET
            stable_cut = max(cut, stable_rate) if stable_rate is not None else cut
            capped_cut = max(TARGET, break_even(capped)) if capped is not None else TARGET
            rows.loc[group.index, "context_probability"] = probability
            rows.loc[group.index, "context_55"] = probability.ge(TARGET)
            rows.loc[group.index, "payoff_break_even"] = probability.ge(cut)
            rows.loc[group.index, "payoff_block_omission"] = probability.ge(stable_cut)
            rows.loc[group.index, "payoff_capped_gains"] = probability.ge(capped_cut)
            if estimate is not None:
                rows.loc[group.index, "expected_net"] = probability * estimate["gain"] - (1 - probability) * estimate["loss"]
            settings.append({"market_regime": state, "direction": side, "payoff_pct": estimate,
                             "raw_break_even": break_even_rate, "worst_omission_break_even": stable_rate,
                             "payoff_probability_cut": cut, "stress_probability_cut": stable_cut,
                             "capped_gain_probability_cut": capped_cut,
                             "past_local_signals": shifts[state][side]["earlier_signals"],
                             "entries_at_55": int(probability.ge(TARGET).sum()),
                             "entries_after_stress": int(probability.ge(stable_cut).sum())})
        decisions.append({"block_start_kst": begin.isoformat(), "earlier_signals": len(past),
                          "latest_known_outcome_kst": past.complete_at.max().isoformat() if len(past) else None,
                          "earlier_blocks": len(older_blocks), "earlier_gain_cap_pct": gain_cap, "settings": settings})
    return rows, decisions


def summarize_outcomes(net):
    losses = net.loc[net.lt(0)]
    return {**observed_target(net), "average_win_pct": float(net.loc[net.gt(0)].mean()) if net.gt(0).any() else None,
            "average_loss_pct": float(losses.mean()) if len(losses) else None,
            "worst_trade_pct": float(net.min()) if len(net) else None, "loss_sum_pct": float(losses.sum())}


def evaluate(ledger, now):
    rows, decisions = forecast(ledger, now)
    fixed = rows.loc[rows.context_55]
    reference = rows.assign(reference=rows.probability)
    results = {}
    for name in POLICIES:
        kept = rows.loc[rows[name]]
        rank = "probability" if name == "current_adaptive" else "context_probability"
        spaced = nonoverlapping_entries(kept.assign(probability=kept[rank]))
        results[name] = {**policy_report(rows, kept, now),
                         "net_after_costs": summarize_outcomes(kept.logged_net),
                         "nonoverlapping_4h": summarize_outcomes(spaced.logged_net),
                         "excluded_vs_context_55": summarize_outcomes(fixed.loc[~fixed.index.isin(kept.index), "logged_net"]),
                         "original_score_at_same_count": same_count(reference, kept)}
    paired = rows.loc[rows.expected_net.notna()].rename(columns={"logged_net": "net_pct"})
    alignment = {column: {"within_period": score_win_order(paired, column, ("block_start",)),
                          "within_state_and_side": score_win_order(paired, column, CONTEXT)}
                 for column in ("probability", "context_probability", "expected_net")}
    return {"scored_signals": len(rows), "policies": results, "decisions": decisions, "score_alignment": alignment}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        direct, movement = [], []
        for venue in EXCHANGES:
            market = read_market(venue, now)
            direct.append(signal_model.prepare(venue, now, market=market))
            movement.append(opportunity.prepare(venue, now, market=market)[0])
            print(venue, len(direct[-1]), len(movement[-1]), flush=True)
        scores = score_ledgers(direct, movement, now)
    exchanges = ({venue: evaluate(rows, now) for venue, rows in scores.groupby("venue", sort=False)}
                 if not scores.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Use the deployed-style chronological score and existing cost assumptions. Compare a 55 percent context-calibrated cutoff with the greater of 55 percent and loss/(gain+loss). Estimate positive and nonpositive realized magnitudes from earlier settled canonical signals. Each 4h22m bucket contributes one weight in the fitting sample. Within each venue, regime and direction, shrink conditional magnitude toward the other cells. For the stressful cutoff, also require the largest break-even rate from each available older block omission when all omissions can be estimated. With incomplete evidence fall back to the available less restrictive check. Preserve signals, fills and fees for all runs and report results with nonoverlapping windows as well as all signals.",
        "gain_cap_protocol": "The capped-gain stress test uses only the prior venue winners, capping their magnitudes at their window-weighted 75th percentile. Downside is left at full size, and held-out realized outcomes are scored at full size.",
        "prior_windows": PRIOR_WINDOWS, "exchanges": exchanges,
    })
    for venue, data in exchanges.items():
        for name, item in data["policies"].items():
            print(venue, name, item["all"], "recent", item["latest_complete_block"], flush=True)


if __name__ == "__main__":
    main()
