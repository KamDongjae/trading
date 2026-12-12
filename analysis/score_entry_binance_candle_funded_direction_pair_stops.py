"""Reprice stop policies on exactly the same funded joint-direction signals."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_direction_pair_choice as choice
import score_entry_binance_candle_funded_universe_protective_exits as protective
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY = choice.PRIOR, choice.SCORE, choice.STUDY
EXITS, ASSESS = protective.EXITS, protective.expanded
OUT = choice.OUT.with_stem("score_entry_binance_candle_funded_direction_pair_stops")
EVENTS = OUT.parent / ".cache/binance_direction_pair_stop_funding.json"
ENTRY = "joint_tree"
FIXED = EXITS.FIXED
POLICIES = {FIXED: {}, "stop_5": {"stop": 5.}, "stop_8": {"stop": 8.}, "confirmed_stop_5": {"confirmed_stop": 5.},
            "atr_stop_2": {"atr_multiplier": 2.}, "checkpoint_30": {"checkpoint": 30}, "checkpoint_60": {"checkpoint": 60},
            "take_4": {"take": 4.}, "take_6": {"take": 6.}, "stop_5_take_4": {"stop": 5., "take": 4.},
            "stop_8_take_6": {"stop": 8., "take": 6.}}
PROFIT_LOCKS = {"lock_1_after_4": {"trail": {"activate": 4., "lock": 1.}},
                "lock_1_after_6": {"trail": {"activate": 6., "lock": 1.}},
                "atr_stop_2_lock_1_after_4": {"trail": {"activate": 4., "lock": 1.}, "atr_initial_stop": True}}
FIELDS = [*choice.CLOCK, "contract", "ticker", "verdict", "probability", "net_pct"]


def holdout(source, paid):
    rows = PRIOR.PARSE(pd.DataFrame(source["predictions"])).set_index("signal_at", drop=False)
    if not rows.index.is_unique or len(rows) * len(PRIOR.SIDES) != len(paid):
        raise ValueError("The two frozen test calendars must match the paid directional records")
    for side in PRIOR.SIDES:
        name = side.lower()
        known = paid.loc[paid.verdict.eq(side)].set_index("signal_at", drop=False).reindex(rows.index)
        if not rows[choice.CLOCK].equals(known[choice.CLOCK]) or any(
                not rows[f"{name}_{field}"].equals(known[field]) for field in ("contract", "probability", "net_pct")):
            raise ValueError("Preserve every test clock, original contract, score and exact funding outcome")
        rows[f"{name}_ticker"] = known.ticker
    offers = choice.choose(rows.reset_index(drop=True), ENTRY, TARGET, False)
    accepted = offers.loc[offers.admitted]
    for calendar, compared in source["heldout_results"].items():
        fixed = compared["all"][ENTRY]["paid"]
        actual = STUDY.AUDIT.quality(accepted.loc[accepted.calendar.eq(calendar)])["verified"]
        if any(not np.isclose(actual[key], fixed[key], atol=1e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The exit experiment must reproduce the published positions without changing admission")
    return accepted


def earlier_entries(earlier):
    pairs = choice.pair(choice.rescore.inputs(earlier))
    selected, refreshes = [], []
    for month, offered in pairs.groupby("block_start", sort=True):
        if month.month < 5:
            continue
        known = pairs.loc[(pairs.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        fit = SCORE.fit_receipt(known, month)
        scored = choice.choose(choice.train(known, offered), ENTRY, TARGET, False)
        selected.append(scored.loc[scored.admitted])
        refreshes.append({**fit, "offered": len(offered), "admitted": int(scored.admitted.sum())})
    return pd.concat(selected), refreshes


def prepare(source, book, paid, hashes):
    held = holdout(source, paid.loc[~paid.calendar.eq("prior_2025")])
    earlier, fits = earlier_entries(paid.loc[paid.calendar.eq("prior_2025")])
    entries = pd.concat([earlier, held], ignore_index=True).sort_values("timestamp")
    if (entries.timestamp.shift(-1).lt(entries.complete_at).any() or not entries.signal_at.is_unique
            or not entries.probability.ge(TARGET).all() or not np.isfinite(entries.net_pct).all()):
        raise ValueError("Maintain one previously funded position per four-hour capital slot")
    print("Frozen minute-path book", entries.calendar.value_counts().to_dict(), flush=True)
    plan = STUDY.settlement.records(entries, FIELDS)
    report = {**{key: book[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "sealed_before_exit_replay",
              "observed_at_kst": kst_now().isoformat(), "sources": hashes, "entries": plan, "seal_sha256": STUDY.proof_hash(plan),
              "earlier_entry_fits": fits, "policies": POLICIES, "protocol": (
                  "Preserve the exact joint-tree 55-point admissions and both archived 2026 sets. Generate 2025 entries with the same "
                  "classifier using only completed earlier months. Reconcile all fixed holds with real minute prices and cashflows. "
                  "Test resting stops and profit targets, confirmed and ATR-scaled stops, and closed-minute price checkpoints. Select exits "
                  "per regime and side on 2025, then hold the selected recipe fixed. Keep the fixed four-hour win target independently visible.")}
    write_json(OUT, report)
    return report


def warm_events():
    if EVENTS.is_file():
        return
    merged, disputed = {}, set()
    for path in (protective.CACHE, ASSESS.CACHE, EVENTS.with_name("binance_prefill_exit_funding.json")):
        if not path.is_file():
            continue
        raw = json.loads(path.read_bytes())
        for key, events in raw.items():
            if isinstance(events, list):
                if key in merged and merged[key] != events:
                    disputed.add(key)
                merged[key] = events
    write_json(EVENTS, {key: events for key, events in merged.items() if key not in disputed})


def trajectories(rows, paths):
    details = []
    for key, row in rows.iterrows():
        bars, minutes = paths[key]
        direction = 1. if row.verdict == "LONG" else -1.
        adverse, favorable = (2, 1) if direction == 1. else (1, 2)
        worst = EXITS.STOP.net_at_price(bars[0, 0], bars[:, adverse], direction)
        best = EXITS.STOP.net_at_price(bars[0, 0], bars[:, favorable], direction)
        bad = np.flatnonzero(worst <= -8.)
        details.append((float(worst.min()), float(best.max()), int(minutes[bad[0]]) if len(bad) else None))
    return pd.DataFrame(details, index=rows.index, columns=["worst_price_net_pct", "best_price_net_pct", "first_minus_8_minute"])


def path_summary(rows, paths):
    bad = rows.net_pct.le(-8.)
    weak = rows.net_pct.le(0.)
    winners = ~weak
    first_bad = paths.first_minus_8_minute.loc[rows.index]
    best = paths.best_price_net_pct.loc[rows.index]
    severe = first_bad.loc[bad].dropna()
    return {"positions": len(rows), "fixed_severe_losses": int(bad.sum()),
            "fixed_severe_losses_touched_minus_8_on_price_within_30m": int(severe.le(30.).sum()),
            "fixed_severe_losses_touched_minus_8_on_price_within_60m": int(severe.le(60.).sum()),
            "fixed_winners_that_touched_minus_8_on_price": int((winners & first_bad.notna()).sum()),
            "fixed_losses_that_touched_positive_on_price": int((weak & best.gt(0.)).sum()),
            "median_first_minus_8_minute_for_fixed_severe_loss": float(severe.median()) if len(severe) else None}


def compare(rows, variant, fixed):
    proof = ASSESS.measure(rows, variant, fixed)
    before, after = fixed.loc[rows.index, "net_pct"], variant.loc[rows.index, "net_pct"]
    return {**proof, "fixed_losses_that_became_wins": int((before.le(0.) & after.gt(0.)).sum()),
            "fixed_wins_that_became_losses": int((before.gt(0.) & after.le(0.)).sum())}


def assess(rows, alternatives, paths):
    early = rows.loc[rows.calendar.eq("prior_2025")]
    fit = SCORE.fit_receipt(early, SCORE.REPLAY.BEFORE_2026)
    pooled = ASSESS.choose_policy(early, alternatives)["rule"]
    rules = {f"{state}/{side}": ASSESS.choose_policy(early.loc[early.market_regime.eq(state) & early.verdict.eq(side)], alternatives)["rule"]
             for state in SCORE.STATES for side in PRIOR.SIDES}
    fixed = alternatives[FIXED]

    def sample(book):
        variants = {name: compare(book, recipe, fixed) for name, recipe in alternatives.items() if name != FIXED}
        chosen = [alternatives[rules[f"{state}/{side}"] or pooled or FIXED].loc[part.index]
                  for (state, side), part in book.groupby(["market_regime", "verdict"])]
        earlier_rule = pd.concat(chosen) if chosen else fixed.iloc[:0]
        fixed_proof = STUDY.AUDIT.quality(fixed.loc[book.index])["verified"]
        return {"fixed_4h": fixed_proof, "paths": path_summary(book, paths), "exit_rules": variants,
                "prior_chosen_exit": compare(book, earlier_rule, fixed)}

    results = {calendar: {"all": sample(group), "by_regime": {state: sample(group.loc[group.market_regime.eq(state)]) for state in SCORE.STATES}}
               for calendar, group in rows.loc[~rows.calendar.eq("prior_2025")].groupby("calendar")}
    approved = {state: [name for name in ("prior_chosen_exit", *(level for level in POLICIES if level != FIXED))
                        if all((group["by_regime"][state][name] if name == "prior_chosen_exit" else group["by_regime"][state]["exit_rules"][name])["passes_all_criteria"]
                               for group in results.values())] for state in SCORE.STATES}
    return {"fit": fit, "prior_pooled_rule": pooled, "prior_rules_by_regime_side": rules, "heldout_results": results,
            "exit_rules_passing_both_calendars": approved}


def profit_lock_replay(entries, alternatives):
    fixed = alternatives[FIXED]
    earlier = entries.loc[entries.calendar.eq("prior_2025")]
    active = {name: alternatives[name] for name in (FIXED, *PROFIT_LOCKS)}
    prior_rule = ASSESS.choose_policy(earlier, active)["rule"]
    results = {}
    for calendar, held in entries.loc[~entries.calendar.eq("prior_2025")].groupby("calendar"):
        samples = {"all": held, **{state: held.loc[held.market_regime.eq(state)] for state in SCORE.STATES}}
        results[calendar] = {scope: {name: compare(sample, alternatives[name], fixed) for name in PROFIT_LOCKS}
                             for scope, sample in samples.items()}
    return {"policies": PROFIT_LOCKS, "prior_pooled_rule": prior_rule, "heldout_results": results,
            "protocol": "Exploratory follow-up to the fixed profit targets on the same archived samples. Activate only after a completed "
                        "minute closes at the specified net profit. If activated, maintain a +1% modeled stop before funding, using "
                        "the worse traded open when price gaps. Keep the remaining part of the four-hour window available for upside."}


def run():
    choice_raw, directional_raw = choice.OUT.read_bytes(), PRIOR.OUT.read_bytes()
    source, book = json.loads(choice_raw), json.loads(directional_raw)
    hashes = {"joint_choice_sha256": sha256(choice_raw).hexdigest(), "directional_sha256": sha256(directional_raw).hexdigest()}
    if (source["status"] != "settled" or source["directional_source_sha256"] != hashes["directional_sha256"]
            or any(source[key] != book[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))):
        raise ValueError("The same completed joint directional study must supply the exact costed entries")
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(source, book, choice.rescore.sealed_prices(book), hashes)
    if report["sources"] != hashes or report["policies"] != POLICIES or STUDY.proof_hash(report["entries"]) != report["seal_sha256"]:
        raise ValueError("Keep the original frozen plans and settings when retrying a protective exit replay")
    entries = EXITS.EARLY.position_index(PRIOR.PARSE(pd.DataFrame(report["entries"])))
    entries = entries.assign(log_atr=EXITS.closed_atr(entries))
    observed = pd.Timestamp(report["observed_at_kst"])
    paths, quotes = EXITS.AUDIT.CASH.archive.BRACKETS.minute_paths(entries, observed=observed)
    warm_events()
    exact, cash, errors = EXITS.verify_funding(entries, paths, observed, EVENTS)
    checked = int(exact.price_net_pct.notna().sum())
    state = {**report, "status": "incomplete_pricing" if errors or checked != len(entries) else "settled", "verified_positions": checked,
             "minute_quote_coverage": quotes, "funding_errors": errors}
    if state["status"] == "settled":
        variants, _ = EXITS.EARLY.funded_exits(exact, paths, cash, policies={**POLICIES, **PROFIT_LOCKS}, simulator=EXITS.simulate)
        analysis = assess(exact, {name: variants[name] for name in POLICIES}, trajectories(exact, paths))
        state.update(analysis)
        state["exploratory_profit_locks"] = profit_lock_replay(exact, variants)
    write_json(OUT, state)
    print("Joint-entry stop replay", state["status"], checked, len(entries), state.get("exit_rules_passing_both_calendars"), flush=True)


if __name__ == "__main__":
    run()
