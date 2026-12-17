"""Verify the fixed down-short calibration on additional nonoverlapping four-hour holds."""

import json
import subprocess
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_frozen_down_short_confirmation as down
import score_entry_binance_candle_minute_label_transfer as transfer
import score_entry_binance_candle_pool_score_calibration as calibration
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


PARENT, PICK, POOL = calibration.PARENT, down.BALANCED, calibration.pool
REF, STUDY, CROSS = transfer.REF, transfer.STUDY, transfer.CROSS
OUT = calibration.OUT.with_stem("score_entry_binance_candle_pool_down_short_followup")
RECEIPTS = OUT.parent / ".cache/binance_pool_down_short_followup_receipts.json"
RAW, EQUAL, TRIAL = calibration.RAW, calibration.EQUAL, calibration.CONTEXT
START = transfer.labels.quarterly.CUTS[-1]
UNUSED, PRICED, SEPARATE = "outside_referenced_studies", "prior_reserved_holds", "other_separate_holds"
WATCH = ((down.OUT, "registered"), (REF.OUT, "forecasts"), (down.capacity.OUT, "forecasts"))
CATALOG = "history_binance/_symbols.json"


def historical_catalog(sealed_at):
    cutoff = pd.Timestamp(sealed_at)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("Asia/Seoul")
    root = OUT.parent.parent
    ref = subprocess.check_output(["git", "rev-list", "-1", f"--before={cutoff.isoformat()}", "HEAD", "--", CATALOG],
                                  cwd=root, text=True).strip()
    if not ref:
        raise ValueError("No symbol catalog was committed before the original directional study")
    raw = subprocess.check_output(["git", "show", f"{ref}:{CATALOG}"], cwd=root)
    return json.loads(raw), {"catalog_commit": ref, "catalog_sha256": sha256(raw).hexdigest()}


def available(offers, occupied):
    open_windows = PICK.without_overlap(offers.sort_values("timestamp"), occupied)
    frame = CROSS.RECORD(open_windows.assign(fill_at=open_windows.timestamp), [*REF.CLOCK, "fill_at"])
    selected = PARENT.policy.disjoint_entries(frame)
    return open_windows.loc[open_windows.signal_at.isin(pd.to_datetime([row["signal_at"] for row in selected]))]


def reserve(market, held, occupied, reserves, cutoff):
    windows = market.loc[market.market_state.eq("down") & (market.index > START), "market_state"]
    windows = windows.rename("market_regime").rename_axis("signal_at").reset_index()
    windows = windows.assign(timestamp=windows.signal_at + STUDY.ROTATION.ENTRY,
                             block_start=windows.signal_at.dt.to_period("M").dt.start_time)
    windows["complete_at"] = windows.timestamp + STUDY.ROTATION.HOLD
    windows = windows.loc[(windows.complete_at + PARENT.policy.READY_LAG).lt(cutoff)]
    shared = pd.concat([occupied, held, *(rows[REF.WINDOW] for rows in reserves)], ignore_index=True).drop_duplicates()
    new = available(windows, shared).assign(cohort=UNUSED)
    partitions = [new]
    consumed = pd.concat([new[REF.WINDOW], held], ignore_index=True)
    for frame in reserves:
        eligible = windows.loc[windows.signal_at.isin(frame.signal_at)]
        taken = available(eligible, consumed).assign(cohort=PRICED)
        if len(taken):
            partitions.append(taken)
            consumed = pd.concat([consumed, taken[REF.WINDOW]], ignore_index=True)
    partitions.append(available(windows, consumed).assign(cohort=SEPARATE))
    plan = pd.concat(partitions, ignore_index=True).sort_values("signal_at", ignore_index=True)
    if (plan.empty or not plan.signal_at.is_unique or plan.timestamp.shift(-1).lt(plan.complete_at).any()
            or len(PICK.without_overlap(plan, held)) != len(plan)):
        raise ValueError("The Q4 follow-up needs a genuinely separate four-hour calendar")
    return plan, {"down_market_candidate_clocks": len(windows),
                  "maximum_disjoint_without_extra_study_exclusion": len(available(windows, held)),
                  "reserved_by_source": plan.cohort.value_counts().to_dict()}


def archived_forecasts(clocks, reserves):
    found = []
    for frame in reserves:
        eligible = frame.loc[frame.signal_at.isin(clocks.signal_at) & frame.market_regime.eq("down")]
        # A quoted archive can hold several nominees. Accept its registered leader only.
        leaders = eligible.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
        found.append(leaders.drop_duplicates("signal_at"))
    pinned = pd.concat(found, ignore_index=True).drop_duplicates("signal_at")
    return pinned.set_index("signal_at")[["ticker", "contract"]]


def forecasts(clocks, reserves, held, registration, original, terms, sources, market, catalog):
    pinned = archived_forecasts(clocks.loc[clocks.cohort.eq(PRICED)], reserves)
    open_clocks = clocks.loc[~clocks.signal_at.isin(pinned.index)]
    with threadpool_limits(limits=2):
        fits, digest = transfer.load_models(held, registration, original, terms, sources, market)
        transfer_book, _ = PARENT.archive.source_book(transfer.OUT, terms)
        if transfer_book["model_sha256"] != digest:
            raise ValueError("Use only the published quarterly price models")
        clock_union = pd.concat([held[REF.CLOCK], clocks[REF.CLOCK]], ignore_index=True)
        if not clock_union.signal_at.is_unique:
            raise ValueError("The new directions must remain separate from all original training-study offers")
        universe = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clock_union,
                                              since=REF.START, supplemental=CROSS.measurements, catalog=catalog)
        panel = CROSS.design(universe, market)
        scored = CROSS.rate_candidates(registration["raw_models"], panel.loc[panel.signal_at.isin(open_clocks.signal_at)])
        picked = scored.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
        fresh = picked.drop_duplicates("signal_at").set_index("signal_at")[["ticker", "contract"]]
        labels = pd.concat([pinned, fresh])
        chosen = clocks.join(labels, on="signal_at", validate="one_to_one").dropna(subset=["contract"])
        if chosen.empty:
            raise ValueError("No additional clocks have a candidate with complete closed features")
        plans = transfer.score(held, chosen, registration, fits, original, market, panel=panel)
    return plans, digest


def equal_forecast(plans):
    raw, hourly, minute = (REF.PARSE(pd.DataFrame(plans[name])) for name in (RAW, transfer.labels.HOURLY, transfer.labels.DELAYED))
    identity = [*REF.CLOCK, "ticker", "contract", "cohort"]
    if not all(frame[identity].equals(raw[identity]) for frame in (hourly, minute)):
        raise ValueError("The three price heads must agree on the nominated contracts and exactly timed holds")
    physical = raw.price_up_probability.where(raw.verdict.eq("LONG"), raw.price_down_probability)
    requested = POOL.REPLAY.attach_prior(raw.assign(original_hurdle=raw.probability.div(physical)))
    components = pd.concat([frame.price_up_probability.div(frame.price_up_probability + frame.price_down_probability)
                            for frame in (raw, hourly, minute)], axis=1)
    conditional = components.to_numpy() @ POOL.FLAT_WEIGHTS
    discordance = ~(raw.verdict.eq(hourly.verdict) & raw.verdict.eq(minute.verdict))
    seed, sources = POOL.CONFIDENCE.training_book()
    if not (seed.complete_at + PARENT.policy.READY_LAG).lt(REF.START).all():
        raise ValueError("The cost model must finish training before any tested 2026 price forecast")
    with threadpool_limits(limits=1):
        cost_fit = POOL.CONFIDENCE.fit_costs(seed.loc[seed.price_sign.ne(0.)])
        cost = POOL.CONFIDENCE.conditional_costs(requested, cost_fit)
    return calibration.anchor(POOL.rate(requested, conditional, cost).assign(disagreement=discordance)), sources


def align_settlements(report, carried, clocks, held, observed):
    plan = report["plan"]
    scheduled = REF.PARSE(pd.DataFrame(plan["clocks"]))
    raw, equal, proposed = (REF.PARSE(pd.DataFrame(plan[name])) for name in (RAW, EQUAL, TRIAL))
    if (not scheduled.equals(clocks[[*REF.CLOCK, "cohort"]]) or len(PICK.without_overlap(scheduled, held)) != len(scheduled)
            or not raw[REF.KEYS].equals(equal[REF.KEYS]) or not raw[REF.KEYS].equals(proposed[REF.KEYS])
            or not proposed.verdict.eq(equal.verdict).all() or not scheduled.signal_at.is_unique
            or not scheduled.signal_at.gt(START).all()
            or not proposed.verdict.eq(np.where(proposed.signed_strength.ge(0.), "LONG", "SHORT")).all()):
        raise ValueError("Preserve the previously registered calendar and the calibrated nominee's physical side")
    known = CROSS.depth.leaders.receipt_rows([*carried, *report.get("new_exact_receipts", [])])
    distinct = known.groupby(REF.KEYS)[transfer.PAID]
    if ((distinct.max() - distinct.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("An archived contract and window has conflicting exact four-hour settlements")
    cached = CROSS.RECORD(known.drop_duplicates(REF.KEYS), [*REF.KEYS, *transfer.PAID])
    # An exact retry may see a later public funding event without changing the sealed forecast.
    pricing = {**report, "observed_at_kst": observed.isoformat()}
    quotes, coverage, added = CROSS.depth.price_plans(pricing, {TRIAL: proposed}, cached, all_choices=True, cache=RECEIPTS)
    priced = {}
    for name, frame in ((RAW, raw), (EQUAL, equal), (TRIAL, proposed)):
        paid = calibration.anchor(frame).merge(quotes[[*REF.KEYS, *transfer.PAID]], on=REF.KEYS, how="left", validate="one_to_one")
        long = paid.verdict.eq("LONG")
        priced[name] = paid.assign(net_pct=paid.long_net_pct.where(long, paid.short_net_pct),
                                   direction_hit=paid.price_sign.eq(np.where(long, 1., -1.)))
    return priced, coverage, added


def summarize(priced):
    trial = priced[TRIAL]
    offered = trial.verdict.eq("SHORT")
    settled = trial[transfer.PAID].notna().all(axis=1)
    source_masks = {"all": offered, **{name: (offered & trial.cohort.eq(name)) for name in (UNUSED, PRICED, SEPARATE)}}
    comparison = {}
    for scope, mask in source_masks.items():
        observed = {name: rows.loc[settled & mask] for name, rows in priced.items()}
        base, equal, later = (observed[name] for name in (RAW, EQUAL, TRIAL))
        group = PARENT.policy.proof(POOL.REPLAY.admission_frames(base, later).get(("all", "down", "SHORT"), []),
                                    TARGET, diagnostics=True)
        below = later.loc[later.probability.lt(TARGET)]
        comparison[scope] = {"short_offers": int(mask.sum()), "missing_receipts": int((mask & ~settled).sum()),
                             "missing_at_55": int((mask & ~settled & trial.probability.ge(TARGET)).sum()),
                             "highest_score": float(trial.loc[mask, "probability"].max()) if mask.any() else None,
                             "below_55_diagnostic": {**observed_target(below.net_pct), "price_hits": int(below.direction_hit.sum())},
                             "confirmation": group,
                             "metrics": {name: POOL.consensus.attribution(base, rows, equal, pd.Series(True, index=base.index),
                                                                           baseline_name=EQUAL) for name, rows in observed.items()}}
    return comparison


def main():
    _, known, terms, sources = calibration.source_book()
    calibrated, calibrated_hash = PARENT.archive.source_book(calibration.OUT, terms)
    held, registration, earlier_terms, model_sources, original = transfer.original_inputs()
    _, _, capacity_terms, occupied, prior_sources = down.capacity.inputs()
    catalog, catalog_proof = historical_catalog(original["observed_at_kst"])
    if (earlier_terms != terms or capacity_terms != terms or calibrated["sources"] != sources
            or PARENT.STUDY.proof_hash(calibrated["plan"]) != calibrated["seal_sha256"]):
        raise ValueError("Confirm only the previously sealed cost calibration at the original 55-point floor")
    reserves, carried = [], []
    hashes = {**sources, **prior_sources, **model_sources, calibration.OUT.name: calibrated_hash}
    for path, key in WATCH:
        document, hashes[path.name] = PARENT.archive.source_book(path, terms)
        reserves.append(REF.PARSE(pd.DataFrame(document["plan"][key])))
        carried.extend(document.get("new_exact_receipts", []))
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if (any(report["sources"].get(name) != value for name, value in hashes.items())
                or PARENT.STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or report["score_floor"] != TARGET or any(report[key] != value for key, value in terms.items())
                or report["historical_catalog"] != catalog_proof):
            raise ValueError("Retry only the same Q4 nominees, costs and independently frozen scores")
        clocks = REF.PARSE(pd.DataFrame(report["plan"]["clocks"]))
    else:
        observed = kst_now()
        cutoff = pd.Timestamp(calibrated["observed_at_kst"])
        market = STUDY.PAYOFF.funded.market_history(observed, start=CROSS.START)
        clocks, inventory = reserve(market, known[REF.WINDOW], occupied, reserves, cutoff)
        print("Q4 separate windows", inventory, flush=True)
        opinions, model_hash = forecasts(clocks, reserves, held, registration, original, terms, hashes, market, catalog)
        equal, extra = equal_forecast(opinions)
        with threadpool_limits(limits=1):
            predictions, chronology = calibration.walk(equal, history=known)
        proposed = predictions[TRIAL]
        plan = {"clocks": CROSS.RECORD(clocks, [*REF.CLOCK, "cohort"]), RAW: opinions[RAW],
                EQUAL: CROSS.RECORD(equal, POOL.FIELDS[:-len(POOL.HEADS) - 1]),
                TRIAL: CROSS.RECORD(proposed.assign(fit_boundary=proposed.fit_boundary.map(pd.Timestamp.isoformat)), calibration.FIELDS)}
        report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
                  "sources": {**hashes, **extra}, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "inventory": inventory, "fit_chronology": chronology, "quarterly_label_model_sha256": model_hash,
                  "quarter_fit_before_kst": START.isoformat(), "followup_cutoff_kst": cutoff.isoformat(),
                  "historical_catalog": catalog_proof,
                  "scope": "Apply the unchanged regime-side score calibration to the registered leader of each additional Q4 "
                  "down-market clock. Untouched-by-listed-studies windows and other historical archives are reported apart. "
                  "Every chosen interval is disjoint from both original calibration-replay calendars; the quarterly direction "
                  "models saw only earlier labels before the start of Q4. The calibration uses only earlier receipts from "
                  "its original book; the new outcomes never enter a fit. Seal the plan before requesting further exact quotes."}
        write_json(OUT, report)
    observed = kst_now()
    priced, coverage, added = align_settlements(report, carried, clocks, known[REF.WINDOW], observed)
    proof = summarize(priced)
    for scope, row in proof.items():
        paid = row["confirmation"]["funded"]
        print(scope, "short offers", row["short_offers"], "at 55", paid["wins"], "/", paid["n"],
              "net", round(paid["sum_net_pct"], 3), "passes", row["confirmation"]["passes"], flush=True)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                     "pricing_checked_at_kst": observed.isoformat(),
                     "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *added],
                     "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof)})


if __name__ == "__main__":
    main()
