"""Test fixed-side contract replacement using the two frozen wide model vintages."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_candidate_depth_price_replay as depth
import score_entry_binance_candle_vintage_contract_selection as previous
import score_entry_binance_candle_same_side_win_uplift_replay as uplift
import score_entry_binance_candle_wide_horizon_paper as paper
import score_entry_binance_candle_wide_horizon_vintage as vintage
import score_entry_binance_candle_wide_vintage_consensus_paper as consensus
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_consensus_contracts")
CACHE = OUT.parent / ".cache/binance_wide_consensus_contracts_receipts.json"
REF, STUDY, CROSS, WIDE = vintage.REF, vintage.STUDY, vintage.CROSS, vintage.WIDE
FIXED, NEWER, BOTH = "registered", "newer_one_point_gain", "consensus_one_point_gain"
TERMS = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
IDENTITY = [*REF.CLOCK, "cohort", "verdict"]
MAX_RANK = 4
FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability", "price_up_probability", "price_down_probability",
          "signed_strength", "older_verdict", "older_score", "consensus_score", *depth.RANKS]


def inputs():
    files = (depth.REF.OUT, depth.leaders.OUT, depth.OUT, paper.RECEIPT, consensus.RECEIPT)
    raw = [path.read_bytes() for path in files]
    hashes = {path.name: sha256(content).hexdigest() for path, content in zip(files, raw, strict=True)}
    original, pairs, menu, newer, older = map(json.loads, raw)
    terms = {key: original[key] for key in TERMS}
    for book in (original, pairs, menu):
        if (book["status"] != "settled" or any(book[key] != val for key, val in terms.items())
                or STUDY.proof_hash(book["plan"]) != book["seal_sha256"]):
            raise ValueError("Use only previously sealed and settled candidate menus at the exact four-hour costs")
    if (menu["sources"]["reference_quotes_sha256"] != hashes[depth.REF.OUT.name]
            or menu["sources"]["two_leader_replay_sha256"] != hashes[depth.leaders.OUT.name]
            or menu["original_calendar_sha256"] != original["seal_sha256"]):
        raise ValueError("The candidate menu must cover its originally reserved independent calendar")
    anchor = REF.PARSE(pd.DataFrame(original["plan"]["forecasts"]))
    contracts, candidates = depth.verify_plan(menu["plan"], anchor)
    anchor = contracts[FIXED]
    if (not anchor.signal_at.is_unique or not anchor.signal_at.is_monotonic_increasing
            or anchor.timestamp.shift(-1).lt(anchor.complete_at).any()):
        raise ValueError("The funded comparison needs nonoverlapping and independently reserved clocks")
    registered = registration.load()["metadata"]
    current = paper.load(registered)
    earlier = consensus.load(current["metadata"])
    if current["metadata"] != newer or earlier["metadata"] != older:
        raise ValueError("Use the two exact model revisions pre-registered for the annual paper comparison")
    receipts = {}
    for book in (original, pairs, menu, menu["long_score_audit"]):
        previous.merge_receipts(receipts, book["new_exact_receipts"])
    return terms, hashes, anchor, candidates, current, earlier, receipts


def choose(fixed, candidates):
    fixed = fixed.set_index("signal_at", drop=False)
    menu = candidates.join(fixed[["contract", "verdict", "probability"]].add_prefix("fixed_"), on="signal_at", how="inner")
    selected_rank = menu.long_rank.where(menu.fixed_verdict.eq("LONG"), menu.short_rank)
    eligible = menu.loc[menu.contract.ne(menu.fixed_contract) & menu.verdict.eq(menu.fixed_verdict) & selected_rank.le(MAX_RANK)]
    choices = {FIXED: fixed}
    for name, score in ((NEWER, "probability"), (BOTH, "consensus_score")):
        upgrades = eligible.loc[eligible[score].ge(TARGET) & eligible[score].sub(eligible.fixed_probability).ge(previous.GAIN - 1.e-12)]
        if name == BOTH:
            upgrades = upgrades.loc[upgrades.older_verdict.eq(upgrades.verdict)]
        leaders = (upgrades.sort_values(["signal_at", score, "contract"], ascending=[True, False, True])
                   .drop_duplicates("signal_at").set_index("signal_at", drop=False))
        replacement = pd.concat([leaders[fixed.columns], fixed.loc[~fixed.index.isin(leaders.index)]]).sort_index()
        choices[name] = replacement
    return choices


def score_menu(anchor, menu, current, earlier):
    # Nominate independently of whether prices exist for a candidate.
    ranked = menu.loc[menu.long_rank.le(MAX_RANK) | menu.short_rank.le(MAX_RANK)]
    shortlist = pd.concat([ranked, anchor], ignore_index=True).drop_duplicates(REF.KEYS)
    featured, feature_hashes = WIDE.replay.attach(shortlist)
    with threadpool_limits(limits=2):
        new = vintage.directional_prices(current, featured)
        old = vintage.directional_prices(earlier, featured)
    long = new.up.ge(new.down)
    old_score = old.long_net_win.where(long, old.short_net_win)
    raw = featured.assign(verdict=np.where(long, "LONG", "SHORT"), probability=new.long_net_win.where(long, new.short_net_win),
                          price_up_probability=new.up, price_down_probability=new.down, signed_strength=new.up - new.down,
                          older_verdict=np.where(old.up.ge(old.down), "LONG", "SHORT"), older_score=old_score)
    raw["consensus_score"] = np.minimum(raw.probability, old_score)
    base = raw.merge(anchor[REF.KEYS], on=REF.KEYS, how="inner", validate="one_to_one").sort_values("signal_at")
    offered = base.loc[base.probability.ge(TARGET)]
    if offered.empty:
        raise ValueError("There must be at least one preselected wide entry on the independent calendar")
    coverage = {"calendar_clocks": len(anchor), "rated_incumbents": len(base), "admitted_incumbents": len(offered),
                "shortlisted_contract_clocks": len(shortlist), "rated_contract_clocks": len(raw)}
    return {name: CROSS.RECORD(rows, FIELDS) for name, rows in choose(offered, raw).items()}, coverage, feature_hashes


def verify(report, anchor, terms, hashes):
    if (report["sources"] != hashes or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("Keep the model versions, chosen contracts and execution terms frozen when verifying receipts")
    choices = {name: REF.PARSE(pd.DataFrame(rows)) for name, rows in report["plan"].items()}
    fixed = choices[FIXED]
    if (not fixed.signal_at.is_unique or not fixed[REF.KEYS].merge(anchor[REF.KEYS], on=REF.KEYS, validate="one_to_one").equals(fixed[REF.KEYS])
            or fixed.timestamp.shift(-1).lt(fixed.complete_at).any()):
        raise ValueError("Each reference contract must be the nominated one from an original independent clock")
    for name, rows in choices.items():
        long = rows.price_up_probability.ge(rows.price_down_probability)
        selected_score = rows.consensus_score if name == BOTH else rows.probability
        changed = rows.contract.ne(fixed.contract)
        if (not rows[IDENTITY].equals(fixed[IDENTITY]) or not rows.verdict.eq(np.where(long, "LONG", "SHORT")).all()
                or not rows.probability.between(TARGET, rows.price_up_probability.where(long, rows.price_down_probability)).all()
                or not np.allclose(rows.signed_strength, rows.price_up_probability - rows.price_down_probability, rtol=0., atol=1.e-10)
                or not selected_score.loc[changed].sub(fixed.probability.loc[changed]).ge(previous.GAIN - 1.e-12).all()
                or (name == BOTH and not rows.loc[changed, "older_verdict"].eq(rows.loc[changed, "verdict"]).all())):
            raise ValueError("Alternate contracts must keep the original side and meet the predeclared score improvement")
    return choices


def compare(fixed, variant):
    result = previous.compare(fixed, variant)
    return {**result, "passes": result["passes"] and result["actual_direction_hit_change"] >= 0}


def adaptive_replay(paid):
    comparison = {name: rows.reset_index(drop=True).assign(cohort=np.where(rows.signal_at.dt.month.le(6), "first_half", "second_half"))
                  for name, rows in paid.items()}
    toolkit = WIDE.replay.archive.PARENT
    frames = uplift.adaptive_frames(comparison[FIXED], {mode: comparison[mode] for mode in (NEWER, BOTH)})
    return toolkit.walk.observe(frames, "second_half", cross_calendar=False, cuts=toolkit.policy.CUTS)


def direction_ceiling(base, paid):
    opposite = {f"opposite_{name}": rows.assign(net_pct=rows.short_net_pct.where(rows.verdict.eq("LONG"), rows.long_net_pct))
                for name, rows in paid.items()}
    same = {FIXED: paid[FIXED], "opposite_registered": opposite["opposite_registered"]}
    return {"original_contract_either_side": previous.paid_win_upper_bound(base, same),
            "priced_contracts_either_side": previous.paid_win_upper_bound(base, {**paid, **opposite})}


def main():
    terms, hashes, anchor, menu, current, earlier, tape = inputs()
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        selections, scoring, archived = score_menu(anchor, menu, current, earlier)
        report = {**terms, "sources": hashes, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(),
                  "scoring": scoring, "hourly_sha256": archived, "upper_rank": MAX_RANK, "gain": previous.GAIN,
                  "plan": selections, "seal_sha256": STUDY.proof_hash(selections)}
        write_json(OUT, report)
    choices = verify(report, anchor, terms, hashes)
    previous.merge_receipts(tape, report.get("new_exact_receipts", []))
    kept = {key for rows in choices.values() for key in rows[REF.KEYS].itertuples(index=False, name=None)}
    saved = [tape[key] for key in sorted(kept.intersection(tape))]
    exact, coverage, added = depth.price_plans({**report, "observed_at_kst": kst_now().isoformat()}, choices, saved,
                                               all_choices=True, cache=CACHE)
    paid = previous.price_first.depth.price_choices(choices, exact)
    control = paid[FIXED]
    periods = {"all": control, "first_half": control.loc[control.signal_at.dt.month.le(6)],
               "second_half": control.loc[control.signal_at.dt.month.gt(6)]}
    contexts = {f"{state}/{side}": rows for (state, side), rows in control.groupby(["market_regime", "verdict"])}
    comparisons = {scope: {arm: compare(base, paid[arm].loc[base.index]) for arm in (NEWER, BOTH)}
                   for scope, base in {**periods, **contexts}.items()}
    evidence = {"comparisons": comparisons, "priced_options_upper_bound": {scope: previous.paid_win_upper_bound(base, paid)
                  for scope, base in periods.items()}, "direction_ceiling": {scope: direction_ceiling(base, paid)
                  for scope, base in periods.items()}}
    if coverage["missing_exact"] == 0:
        evidence["six_hour_rules"] = adaptive_replay(paid)
    obtained = [*report.get("new_exact_receipts", []), *added]
    coverage["verified_in_this_study"] = len(obtained)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                     "new_exact_receipts": obtained, "quote_coverage": coverage,
                     "priced_at_kst": kst_now().isoformat(), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for scope in periods:
        for arm, result in comparisons[scope].items():
            print(scope, arm, result["different_contracts"], "replacements;", result["trial"]["wins"], "/", result["trial"]["n"],
                  "paid wins;", round(result["net_delta_pct_points"], 3), "net delta", flush=True)
    print("Coverage:", coverage, "hindsight bound:", evidence["priced_options_upper_bound"]["all"], flush=True)


if __name__ == "__main__":
    main()
