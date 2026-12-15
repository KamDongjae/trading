"""Test cross-instrument direction separation on the frozen funding strategy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_direction_gap as separation
import score_entry_binance_candle_funding_continuation_veto as controls
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_price_impact as replay
import score_entry_binance_candle_funding_protective_exits as archived
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


PLAN = overlap.plan
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_direction_consensus.json")
MARGINS = (.10, .20, .30)
CAPS = (.30, .40, .50)
RULES = {separation.GAP: (.20, .35, .65, .80), "other_contract_direction_share": (.20, .35),
         "other_contract_same_side_probability": (.20, .35)}


def directional_probabilities(proposals):
    native_long = proposals.verdict.eq("LONG")
    return pd.DataFrame({"long": proposals.p_native.where(native_long, proposals.p_reverse),
                         "short": proposals.p_reverse.where(native_long, proposals.p_native)})


def signed_margin(actions):
    best = actions.groupby(level=list(actions.index.names[1:])).max()
    return best.long - best.short


def audit_direction(proposals, choices):
    reference = signed_margin(directional_probabilities(proposals)).reindex(choices.index)
    sign = choices.verdict.map({"LONG": 1., "SHORT": -1.})
    if not np.allclose(sign * reference, choices[separation.GAP], atol=1e-12, rtol=0.):
        raise ValueError("The signed score margin must identify the chosen direction on the same clock")
    probes = {}
    for side, direction in (("LONG", 1.), ("SHORT", -1.)):
        extra = proposals.p_reverse.clip(upper=.025).where(proposals.verdict.eq(side), 0.)
        more_native = proposals.assign(p_native=proposals.p_native + extra, p_reverse=proposals.p_reverse - extra)
        changed = signed_margin(directional_probabilities(more_native)).reindex(choices.index)
        wrong = int(((changed - reference) * direction < -1e-12).sum())
        if wrong:
            raise ValueError("Stronger native probability moved the signed decision margin the wrong way")
        probes[side] = {"clocks_tested": len(changed), "opposite_movements": wrong}
    return probes


def features(proposals):
    choices = separation.score_gap(proposals)
    market_clocks = proposals.index.droplevel("origin_key")
    chosen = proposals.assign(chosen_contract=market_clocks.map(choices.contract), chosen_side=market_clocks.map(choices.verdict))
    other = chosen.loc[chosen.contract.ne(chosen.chosen_contract)]
    same_direction = other.p_native.where(other.verdict.eq(other.chosen_side), other.p_reverse)
    if not other.p_cost_move.gt(0.).all():
        raise ValueError("Conditional direction requires positive cost-movement probability")
    keys = other.index.droplevel("origin_key")
    votes = pd.DataFrame({"other_contract_same_side_probability": same_direction.to_numpy(),
                          "other_contract_direction_share": (same_direction / other.p_cost_move).to_numpy()}, index=keys)
    if not votes.index.is_unique:
        raise ValueError("Each clock must have at most one competing contract")
    return choices.join(votes, validate="one_to_one"), audit_direction(proposals, choices)


def threshold_diagnostics(rows):
    return {"gap_at_least": {str(cut): controls.compare(rows, rows.loc[rows[separation.GAP].ge(cut)]) for cut in MARGINS},
            "gap_at_most": {str(cut): controls.compare(rows, rows.loc[rows[separation.GAP].le(cut)]) for cut in CAPS},
            "distinct_contracts_both_support_action": controls.compare(rows, rows.loc[rows.other_contract_direction_share.gt(.5)]),
            "direction_gap_bands": {str(band): observed_target(group.net_pct) for band, group in
                                    rows.groupby(pd.cut(rows[separation.GAP], [-1., *MARGINS, 1.1], right=False), observed=True)}}


def main(proposal_cache, baseline_cache, expanded_cache):
    references, books = archived.entry_books(proposal_cache, baseline_cache, expanded_cache)
    hashes, original, _, counts = overlap.references(proposal_cache)
    frames, probes = [], {}
    for year, base in sorted(original.items()):
        entry = overlap.cached_proposals(expanded_cache, year, hashes)
        if entry is None:
            raise ValueError(f"Missing frozen funding alternatives for {year}")
        proposals = entry["proposals"]
        overlap.verify_proposals(proposals, base, counts[str(year)], year)
        scored, probes[str(year)] = features(proposals)
        frames.append(scored)
    ledger = pd.concat(frames).sort_index()
    if not ledger.index.is_unique:
        raise ValueError("The alternatives must have one chosen action per clock")
    results = {}
    fields = ["ticker", "verdict", "probability", "net_pct"]
    for name, book in books.items():
        scope = name.split("_", 1)[0]
        enriched = ledger.loc[book.index]
        pd.testing.assert_frame_equal(enriched[fields], book[fields], rtol=0., atol=1e-12)
        prior = ledger.loc[books[f"{scope}_fixed_55_and_wick"].index]
        results[name] = replay.run(enriched, prior, RULES)
        for year, group in enriched.groupby(enriched.signal_at.dt.year):
            results[name][str(year)]["threshold_diagnostics"] = threshold_diagnostics(group)
        recent = results[name]["2026"]
        print(name, "base", recent["baseline"]["n"], round(recent["baseline"]["sum_net_pct"], 2),
              "monthly", recent["monthly"]["comparison"]["results"]["n"],
              round(recent["monthly"]["comparison"]["results"]["sum_net_pct"], 2), flush=True)
    write_json(OUTPUT, {"references": references, "results": results, "signed_margin_probes": probes, "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Keep the existing funding action, scores, costs and fixed four-hour settlement. Compare the "
                                     "chosen action with the strongest opposite action and with the other contract's support for the "
                                     "same direction. Duplicate contracts supply no independent agreement. Check the signed decision "
                                     "margin under a native-probability increase with fixed cost-movement probability. Compare lower "
                                     "and upper margin limits. Freeze annual "
                                     "and monthly vetoes from earlier settled quotes and evaluate against identical month, regime and "
                                     "direction trade counts, without using omitted entries to refill portfolio slots.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
