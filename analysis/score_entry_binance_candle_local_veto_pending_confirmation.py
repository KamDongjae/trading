"""Confirm the last frozen local-path short rules on separately priced Binance hours."""

from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_local_price_paths as local
import score_entry_binance_candle_up_short_variance_extension as extension
import score_entry_binance_candle_vintage_rank_transfer as vintage
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY = local.REF, local.STUDY, local.REPLAY
CROSS, ARCHIVE = local.BASE.cross, local.ARCHIVE
OUT = local.OUTPUT.with_stem("score_entry_binance_candle_local_veto_pending_confirmation")
CACHE = OUT.parent / ".cache/binance_local_veto_pending_confirmation_receipts.json"
COHORT = "post_selection_local_short_rules"
STATES = ("down", "range")
HOURS_PER_STATE = 280
FIELDS = [*CROSS.FIELDS, "trial_score", "path_style", "past_same_move_rate", "same_move_clocks", "veto"]
ARCHIVE_PLANS = {"cross_section_fresh_holds": "forecasts", "range_positioning_confirmation": "nominees",
                 "capacity_confirmation": "forecasts", "frozen_down_short_confirmation": "registered"}


def inputs():
    raw = local.OUTPUT.read_bytes()
    source = json.loads(raw)
    original, terms, _ = REPLAY.source_rows()
    if (source["status"] != "historical_validation" or any(source[key] != val for key, val in terms.items())
            or STUDY.proof_hash(source["evidence"]) != source["evidence_sha256"]):
        raise ValueError("Use the earlier recorded six-hour decisions and unchanged four-hour costs")
    transitions = source["evidence"]["adaptive_six_hours"]["transitions"]
    rules = {}
    for state in STATES:
        last = [row for row in transitions if row["regime"] == state and row["side"] == "SHORT"][-1]
        if last["status"] != "awaiting_confirmation" or last["rule"]["gate"] != "all":
            raise ValueError(f"Only an already pending, unchanged short candidate can be confirmed for {state}")
        rules[state] = {name: last["rule"][name] for name in ("model", "cut", "trained_at_kst")}
    archives, hashes = vintage.source_books()
    archive = vintage.historical_rows(archives)
    blocked = [original.loc[original.signal_at.ge(REF.START), REF.WINDOW],
               archive.loc[archive.signal_at.ge(REF.START), REF.WINDOW]]
    excluded_for_selection = pd.concat(blocked, ignore_index=True).drop_duplicates()
    for name in ARCHIVE_PLANS:
        path = OUT.with_stem(f"score_entry_binance_candle_{name}")
        data = path.read_bytes()
        doc = json.loads(data)
        if STUDY.proof_hash(doc["plan"]) != doc["seal_sha256"]:
            raise ValueError(f"The prior hold calendar in {path.name} has changed")
        blocked.append(REF.PARSE(pd.DataFrame(doc["plan"]["clocks"]))[REF.WINDOW])
        hashes[path.name] = sha256(data).hexdigest()
    hashes[local.OUTPUT.name] = sha256(raw).hexdigest()
    used = pd.concat(blocked, ignore_index=True).drop_duplicates().sort_values(REF.WINDOW, ignore_index=True)
    return terms, rules, used, excluded_for_selection, hashes


def remaining_clocks(market, rules, used, observed):
    parts, counts = [], {}
    for state, rule in rules.items():
        boundary = pd.Timestamp(rule["trained_at_kst"])
        states = market.loc[(market.index > boundary) & market.market_state.eq(state), "market_state"]
        clocks = states.rename("market_regime").rename_axis("signal_at").reset_index()
        clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                               block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
        clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
        ready = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
        free = REF.TOP.balanced.without_overlap(ready, used)[REF.CLOCK]
        order = free.signal_at.map(lambda stamp: sha256(f"{COHORT}/{state}/{stamp.isoformat()}".encode()).hexdigest())
        parts.append(free.loc[order.sort_values().head(HOURS_PER_STATE).index])
        counts[state] = len(free)
    return pd.concat(parts, ignore_index=True).sort_values("signal_at"), counts


def qualifying_shorts(leaders, rules):
    short = leaders.loc[leaders.verdict.eq("SHORT") & leaders.market_regime.isin(STATES)].copy()
    selected_at = pd.to_datetime(short.market_regime.map({state: rule["trained_at_kst"] for state, rule in rules.items()}))
    floors = short.market_regime.map({state: min(TARGET, rule["cut"]) for state, rule in rules.items()})
    return short.loc[short.signal_at.gt(selected_at) & short.probability.ge(floors)].reset_index(drop=True)


def apply_vetoes(eligible, rules):
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    measured = local.attach_prices(eligible, directory)
    rows = []
    for state, rule in rules.items():
        controls = measured.loc[measured.market_regime.eq(state)].copy()
        variants = local.local_veto_frames({"registered": controls})
        chosen = variants[rule["model"]]
        available = controls.path_style.notna()
        if rule["model"].startswith("same_move/"):
            available &= controls.same_move_clocks.gt(0)
        trial = chosen.probability.where(available, 0.)
        rows.append(controls.assign(trial_score=trial, veto=~available | chosen.veto))
    return pd.concat(rows, ignore_index=True)


def freeze(terms, rules, used, hashes):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=CROSS.VALIDATION)
    clocks, counts = remaining_clocks(market, rules, used, observed)
    clocks = clocks.assign(cohort=COHORT)
    print("Separate eligible market hours", counts, "; scoring", len(clocks), flush=True)
    boundary = min(pd.Timestamp(rule["trained_at_kst"]) for rule in rules.values())
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=boundary,
                                         supplemental=CROSS.measurements)
    panel = CROSS.design(features, market)
    registered = registration.load()
    if registered["metadata"]["parent_revision"] != terms["revision"]:
        raise ValueError("The confirmation must reproduce scores from the original price-and-cost model")
    with threadpool_limits(limits=2):
        rated = CROSS.rate_candidates(registered["raw_models"], panel)
    leaders = REPLAY.entries(rated, cut=0.).assign(cohort=COHORT)
    all_eligible = apply_vetoes(qualifying_shorts(leaders, rules), rules)
    # Ensure a single four-hour slot is available to either arm before looking up any returns.
    selected = extension.nonoverlap(all_eligible)
    print("Nominees at either cutoff:", len(all_eligible), "; non-overlapping:", len(selected), flush=True)
    plan = {"clocks": CROSS.RECORD(clocks, [*REF.CLOCK, "cohort"]), "eligible": CROSS.RECORD(all_eligible, FIELDS),
            "offered": CROSS.RECORD(selected, FIELDS)}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": hashes,
              "rules": rules, "unused_hour_counts": counts, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "excluded_windows_sha256": STUDY.proof_hash(CROSS.RECORD(used, REF.WINDOW))}
    write_json(OUT, report)
    return report


def evidence(priced, rules):
    results = {}
    for state, rule in rules.items():
        rows = priced.loc[priced.market_regime.eq(state)].copy()
        verified = rows.dropna(subset=["short_net_pct", "long_net_pct", "price_sign"])
        official = verified.loc[verified.probability.ge(TARGET)]
        switched = verified.loc[verified.trial_score.ge(rule["cut"])]
        records = [{"signal_at": row.signal_at.isoformat(), "verdict": row.verdict, "fixed_side": row.verdict,
                    "probability": row.trial_score, "fixed_score": row.probability, "price_sign": row.price_sign,
                    "trial_net": row.short_net_pct, "fixed_net": row.short_net_pct, "score_valid": not row.veto,
                    "fill_at": row.timestamp.isoformat(), "complete_at": row.complete_at.isoformat()}
                   for row in verified.itertuples()]
        proof = ARCHIVE.policy.proof(records, rule["cut"])
        verified_paths = rows.path_style.notna()
        if rule["model"].startswith("same_move/"):
            verified_paths &= rows.same_move_clocks.gt(0)
        missing_paths = int((~verified_paths).sum())
        results[state] = {"priced": len(verified), "missing_exact": len(rows) - len(verified),
                          "missing_closed_paths": missing_paths,
                          "baseline": observed_target(official.short_net_pct), "trial": observed_target(switched.short_net_pct),
                          "approval_proof": proof, "passes": bool(not missing_paths and len(rows) == len(verified) and proof["passes"])}
    return results


def archived_confirmation(terms, rules, selection_windows, hashes):
    groups, coverage = [], {}
    for name, key in ARCHIVE_PLANS.items():
        path = OUT.with_stem(f"score_entry_binance_candle_{name}")
        material = path.read_bytes()
        archive = json.loads(material)
        if sha256(material).hexdigest() != hashes[path.name] or any(archive[k] != val for k, val in terms.items()):
            raise ValueError("Archive confirmation must use the same verified receipts and costs")
        recorded = REF.PARSE(pd.DataFrame(archive["plan"][key]))
        raw = REPLAY.entries(recorded, cut=0.).assign(cohort=name)
        eligible = REF.TOP.balanced.without_overlap(qualifying_shorts(raw, rules), selection_windows)
        receipts = CROSS.depth.leaders.receipt_rows(archive["new_exact_receipts"])
        prices = eligible.merge(receipts, on=REF.KEYS, how="left", validate="one_to_one")
        exact = prices.dropna(subset=["short_net_pct", "long_net_pct", "price_sign"])
        coverage[name] = {"eligible": len(eligible), "exact_receipts": len(exact)}
        groups.append(exact)
    combined = pd.concat(groups, ignore_index=True).drop_duplicates("signal_at")
    quoted = apply_vetoes(extension.nonoverlap(combined), rules)
    return quoted, coverage


def main():
    terms, rules, used, selection_windows, hashes = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(terms, rules, used, hashes)
    plan = report["plan"]
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"]))
    eligible = REF.PARSE(pd.DataFrame(plan["eligible"], columns=FIELDS))
    offers = REF.PARSE(pd.DataFrame(plan["offered"], columns=FIELDS))
    locked = pd.to_datetime(clocks.market_regime.map({state: rule["trained_at_kst"] for state, rule in rules.items()}))
    observed = pd.Timestamp(report["observed_at_kst"])
    if (report["sources"] != hashes or report["rules"] != rules or any(report[key] != val for key, val in terms.items())
            or report["seal_sha256"] != STUDY.proof_hash(plan)
            or report["excluded_windows_sha256"] != STUDY.proof_hash(CROSS.RECORD(used, REF.WINDOW))
            or len(REF.TOP.balanced.without_overlap(clocks, used)) != len(clocks)
            or not clocks.signal_at.gt(locked).all() or not (clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed).all()
            or not eligible.signal_at.isin(clocks.signal_at).all() or not eligible.verdict.eq("SHORT").all()
            or STUDY.proof_hash(CROSS.RECORD(extension.nonoverlap(eligible), FIELDS)) != STUDY.proof_hash(plan["offered"])):
        raise ValueError("The independent quote request must preserve both frozen decisions and chronological entry clocks")
    receipts = report.get("new_exact_receipts", [])
    prices, coverage, new = CROSS.depth.price_plans(report, {COHORT: offers}, receipts, all_choices=True, cache=CACHE)
    priced = offers.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
    checked = evidence(priced, rules)
    archive, archive_coverage = archived_confirmation(terms, rules, selection_windows, hashes)
    combined = pd.concat([priced, archive], ignore_index=True).sort_values("timestamp")
    if combined.timestamp.shift(-1).lt(combined.complete_at).any():
        raise ValueError("The newly priced and previously archived positions must not overlap")
    transfer = {"coverage": archive_coverage, "contexts": evidence(archive, rules),
                "nominees": CROSS.RECORD(archive, [*FIELDS, "long_net_pct", "short_net_pct", "price_sign"])}
    proof = {"reserved_hours": clocks.market_regime.value_counts().to_dict(), "contexts": checked,
             "archived_transfer": transfer, "combined_contexts": evidence(combined, rules)}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "funding_coverage": coverage, "new_exact_receipts": [*receipts, *new], "evidence": proof,
        "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Test only the last pending six-hour down/SHORT and range/SHORT local-path rules without refitting or changing "
                 "their cutoffs. Exclude the prior historical studies and reserve up to 280 usable hours per regime after its own "
                 "selection. Seal the same registered nominees and veto decisions before obtaining exact funding and quotes. "
                 "Choose disjoint entry slots without seeing returns and compare the existing 55-point baseline with each "
                 "frozen trial on one contract, side, fill and four-hour exit. Apply the production quality checks to the "
                 "new historical sample. Report an additional transfer on exact quotes reserved for other experiments. "
                 "Those quotes are also outside all selection windows and the previous same-move confirmation."})
    for state, result in checked.items():
        print(state, "priced", result["priced"], "baseline", result["baseline"], "trial", result["trial"],
              "passed", result["passes"], flush=True)


if __name__ == "__main__":
    main()
