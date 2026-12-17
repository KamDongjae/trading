"""Test whether closed-label disagreement can veto or replace a funded Binance nominee."""

from collections import defaultdict
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_parallel_regime_confirmation as prior
import score_entry_binance_candle_refitted_candidate_pool as pool
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = prior.OUT.with_stem("score_entry_binance_candle_disagreement_nomination")
RAW = prior.RAW
VETO, STRICT, REPLACE = "veto_two_dissenting_heads", "require_both_heads", "replace_vetoed_nominee"
HOURLY, MINUTE = "quarterly_matched_hourly", prior.minute.DELAYED
EXTERNAL = {name: "new_exact_receipts" for name in ("two_leader_replay", "candidate_depth_price_replay", "extreme_candidate_depth",
                                                  "refitted_candidate_pool", "vintage_contract_selection", "post_funding_alternatives")}
EXTERNAL["cross_section_price_first"] = "held_new_receipts"
PANEL = "disagreement_nominees"


def load_inputs():
    _, carry, terms, sources = prior.inputs()
    parent, digest = prior.archive.source_book(prior.OUT, terms)
    if parent["sources"] != sources or parent["funding_coverage"]["missing_across_all_calendars"]:
        raise ValueError("Use the original complete two-calendar replay")
    sources = {prior.OUT.name: digest}
    labels = []
    for path in (prior.minute.OUT, prior.minute.OUT.with_stem("score_entry_binance_candle_minute_label_transfer_frozen_minute")):
        report, sources[path.name] = prior.archive.source_book(path, terms)
        labels.append(report["plan"])
    menu, carry = {}, list(carry)
    for sibling, receipts in EXTERNAL.items():
        path = prior.OUT.with_stem(f"score_entry_binance_candle_{sibling}")
        report, sources[path.name] = prior.archive.source_book(path, terms)
        menu[sibling] = report["plan"]
        carry.extend(report[receipts])
    return parent, labels, menu, carry, terms, sources


def choose(parent, labels, alternatives):
    incumbent = prior.REF.PARSE(pd.DataFrame(parent["plan"][RAW]))
    keys = prior.REF.KEYS
    votes = pd.DataFrame(index=incumbent.index)
    sealed_minute = prior.REF.PARSE(pd.DataFrame(parent["plan"][MINUTE])).set_index(keys).sort_index()
    for name in (HOURLY, MINUTE):
        forecast = prior.REF.PARSE(pd.DataFrame([row for book in labels for row in book[name]]))
        if not forecast.verdict.eq(np.where(forecast.signed_strength.ge(0.), "LONG", "SHORT")).all():
            raise ValueError("Both label fits need internally consistent directions")
        rates = forecast.set_index(keys).sort_index()
        if name == MINUTE and not rates[["probability", "verdict"]].equals(sealed_minute[["probability", "verdict"]]):
            raise ValueError("Use the originally published minute-model scores")
        paired = incumbent[keys].merge(forecast[[*keys, "verdict"]], on=keys, how="left", validate="one_to_one")
        if paired.verdict.isna().any():
            raise ValueError("Every candidate must have both label forecasts at the same clock")
        votes[name] = paired.verdict.eq(incumbent.verdict)
    support = votes.sum(axis=1)
    raw = incumbent.assign(label_votes=support, replaced=False)
    held = raw.assign(probability=raw.probability.where(support.gt(0), 0.))
    strict = raw.assign(probability=raw.probability.where(support.eq(2), 0.))

    wide = prior.REF.PARSE(pd.DataFrame(alternatives[pool.WIDE])).set_index("signal_at", drop=False)
    displaced = raw.loc[support.eq(0) & raw.probability.ge(TARGET)].set_index("signal_at", drop=False)
    paired = wide.loc[wide.index.intersection(displaced.index)].copy()
    displaced = displaced.loc[paired.index]
    eligible = (paired.contract.ne(displaced.contract) & paired.verdict.eq(displaced.verdict)
                & paired.original_direction.eq(paired.verdict) & paired.original_score_on_selected_side.ge(TARGET)
                & paired.probability.ge(TARGET))
    substitute = paired.loc[eligible].copy()
    if (not substitute[prior.REF.CLOCK].equals(displaced.loc[substitute.index, prior.REF.CLOCK])
            or not substitute.verdict.eq(np.where(substitute.price_up_probability.ge(substitute.price_down_probability), "LONG", "SHORT")).all()):
        raise ValueError("A replacement must preserve the market regime, entry/exit clock and original side")
    substitute["cohort"] = displaced.loc[substitute.index, "cohort"]
    substitute["label_votes"] = 0
    substitute["replaced"] = True
    substitute["signed_strength"] = substitute.price_up_probability - substitute.price_down_probability
    substitute["probability"] = np.minimum(substitute.probability, substitute.original_score_on_selected_side)
    selected = pd.concat([held.loc[~held.signal_at.isin(substitute.index)], substitute[held.columns]], ignore_index=True)
    selected = selected.sort_values("signal_at", ignore_index=True)
    books = {RAW: raw, VETO: held, STRICT: strict, REPLACE: selected}
    for book in books.values():
        if (not book.verdict.eq(np.where(book.signed_strength.ge(0.), "LONG", "SHORT")).all()
                or not book.probability.between(0., np.maximum(book.price_up_probability, book.price_down_probability) + 1.e-10).all()):
            raise ValueError("A veto or replacement must keep the published price direction and funded score consistent")
    return books


def same_clock_capacity(original, exact):
    """Measure opportunity among already paid contracts, with no assumption about unpriced contracts."""
    prices = defaultdict(list)
    for _, row in exact.iterrows():
        prices[row.signal_at].append(row)
    original_entries = prior.archive.REPLAY.entries(original)
    calendar = original_entries.cohort.where(original_entries.cohort.eq("primary_2026"), "other_calendars")
    scopes = {"all": original_entries, **dict(tuple(original_entries.groupby(calendar, sort=True)))}
    scopes.update({f"{source}/{state}/{side}": rows for (source, state, side), rows in
                   original_entries.groupby([calendar, "market_regime", "verdict"], sort=True)})
    result = {}
    for name, rows in scopes.items():
        capacity = {"priced_alternative_contract_clocks": 0, "reverse_original_contract_wins_on_losses": 0,
                    "other_contract_same_side_wins_on_losses": 0, "other_contract_either_side_wins_on_losses": 0,
                    "any_priced_direction_and_contract_wins": 0}
        for row in rows.itertuples():
            choices = prices[row.signal_at]
            alternative = [quote for quote in choices if quote.contract != row.contract]
            same_side = "long_net_pct" if row.verdict == "LONG" else "short_net_pct"
            opposite = "short_net_pct" if row.verdict == "LONG" else "long_net_pct"
            reverse_won = getattr(row, opposite) > 0.
            another_same = any(quote[same_side] > 0. for quote in alternative)
            another_either = another_same or any(quote[opposite] > 0. for quote in alternative)
            loss = row.net_pct <= 0.
            capacity["priced_alternative_contract_clocks"] += bool(alternative)
            capacity["reverse_original_contract_wins_on_losses"] += loss and reverse_won
            capacity["other_contract_same_side_wins_on_losses"] += loss and another_same
            capacity["other_contract_either_side_wins_on_losses"] += loss and another_either
            capacity["any_priced_direction_and_contract_wins"] += not loss or reverse_won or another_either
        required = (55 * len(rows) + 99) // 100
        result[name] = {"original": observed_target(rows.net_pct), "wins_required_for_55": required, **capacity}
    return result


def evaluate(books):
    incumbent = books[RAW]
    calendar = incumbent.cohort.where(incumbent.cohort.eq("primary_2026"), "other_calendars")
    scopes = {"all": incumbent, **dict(tuple(incumbent.groupby(calendar, sort=True)))}
    scopes.update({f"{source}/{state}/{side}": rows for (source, state, side), rows in
                   incumbent.groupby([calendar, "market_regime", "verdict"], sort=True)})
    results = {}
    for scope, original in scopes.items():
        results[scope] = {}
        for name, book in books.items():
            offered = book.loc[original.index]
            admitted = prior.archive.REPLAY.entries(offered)
            fixed, trial = prior.archive.REPLAY.matched_entries(original, offered, strata=prior.archive.REPLAY.GROUPS)
            results[scope][name] = {"at_55": observed_target(admitted.net_pct), "admitted_replacements": int(admitted.replaced.sum()),
                                    "same_count": prior.archive.REPLAY.robust_comparison(fixed, trial),
                                    "price_hits": int(admitted.direction_hit.sum()),
                                    "omitted_original_at_55": int((original.probability.ge(TARGET) & offered.probability.lt(TARGET)).sum())}
    return results


def opposite_side_diagnostic(original):
    admitted = prior.archive.REPLAY.entries(original)
    calendar = admitted.cohort.where(admitted.cohort.eq("primary_2026"), "other_calendars")
    result = {}
    for (archive, votes), rows in admitted.groupby([calendar, "label_votes"], sort=True):
        reverse = rows.short_net_pct.where(rows.verdict.eq("LONG"), rows.long_net_pct)
        result.setdefault(archive, {})[str(votes)] = {"original": observed_target(rows.net_pct), "reversed": observed_target(reverse)}
    return result


def main():
    parent, labels, menus, carry, terms, sources = load_inputs()
    books = choose(parent, labels, menus["refitted_candidate_pool"])
    fields = [*prior.FIELDS, "label_votes", "replaced"]
    plan = {name: prior.CROSS.RECORD(book, fields) for name, book in books.items()}
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": prior.STUDY.proof_hash(plan), "scope": "Test two preset disagreement vetoes on 55-point "
                       "forecasts. On unanimous dissent allow one alternative on the same original side only when both its registered "
                       "and refitted scores already exceed the cutoff. The priced-choice capacity is a hindsight diagnostic only."}
    if OUT.exists():
        old = json.loads(OUT.read_bytes())
        if any(old[key] != report[key] for key in ("sources", "seal_sha256", *terms)):
            raise ValueError("Preserve the frozen choices, receipts and costs across repeated verification")
        report["observed_at_kst"] = old["observed_at_kst"]
    else:
        write_json(OUT, report)

    priced, coverage, _ = prior.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("Each original opportunity needs both exact paid sides")
    columns = [*prior.REF.KEYS, *prior.archive.PAID]
    prices = prior.CROSS.depth.leaders.receipt_rows([*carry, *parent["new_exact_receipts"]])
    prices = pd.concat([prices[columns], priced[RAW][columns]], ignore_index=True)
    prices = prices.loc[prices.signal_at.isin(books[RAW].signal_at)]
    groups = prices.groupby(prior.REF.KEYS)[prior.archive.PAID]
    if ((groups.max() - groups.min()).abs() > 1.e-8).any(axis=None) or prices[prior.archive.PAID].isna().any(axis=None):
        raise ValueError("All included exact contract quotes must agree on both directions and funding")
    prices = prices.drop_duplicates(prior.REF.KEYS)

    paid = {}
    for name, book in books.items():
        joined = book.merge(prices, on=prior.REF.KEYS, how="left", validate="one_to_one")
        if joined[prior.archive.PAID].isna().any(axis=None):
            raise ValueError("No selected replacement can be omitted from the exact evidence")
        long = joined.verdict.eq("LONG")
        paid[name] = joined.assign(net_pct=joined.long_net_pct.where(long, joined.short_net_pct),
                                   direction_hit=joined.price_sign.eq(np.where(long, 1., -1.)))
    evidence = evaluate(paid)
    capacity = same_clock_capacity(paid[RAW], prices)
    fixed = paid[RAW].assign(cohort=PANEL)
    frames = {name: prior.archive.REPLAY.admission_frames(fixed, book.assign(cohort=PANEL)) for name, book in paid.items()}
    walk = prior.walk.observe(frames, PANEL, cross_calendar=False, cuts=prior.policy.CUTS)
    proof = {"fixed_rules": evidence, "priced_choice_capacity": capacity, "walk_forward": walk,
             "opposite_side_diagnostic_by_label_votes": opposite_side_diagnostic(paid[RAW])}
    write_json(OUT, {**report, "status": "historical_validation", "evidence": proof, "evidence_sha256": prior.STUDY.proof_hash(proof)})
    for name in ("primary_2026", "other_calendars"):
        print(name, {arm: (row["at_55"]["n"], row["at_55"]["wins"], round(row["at_55"]["sum_net_pct"], 2), row["admitted_replacements"])
                     for arm, row in evidence[name].items()}, flush=True)
        print("paid choice capacity", {key: value for key, value in capacity[name].items() if key != "original"}, flush=True)
    print("walk forward", walk["positions"]["paid"]["n"], "positions", flush=True)


if __name__ == "__main__":
    main()
