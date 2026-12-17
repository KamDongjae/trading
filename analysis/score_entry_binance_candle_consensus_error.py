"""Test price corrections in cases where the three original models agree."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direction_recovery as recovery
import score_entry_binance_candle_market_lead_lag as lead
import score_entry_binance_candle_market_rank_transfer as rank
import score_entry_binance_candle_payoff_weighted_direction as direction
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PARENT, REPLAY, CONFIDENCE = lead.PARENT, lead.REPLAY, lead.CONFIDENCE
OUT = PARENT.OUT.with_stem("score_entry_binance_candle_consensus_error")
RAW, STACK, CONTEXT = lead.RAW, "stacked_label_models", "correct_shared_errors"
LOOKBACK = pd.Timedelta(days=180)
MIN_FIT, MIN_UNANIMOUS = 48, 24
FIELDS = [*PARENT.FIELDS, "unanimous_original", "fit_boundary", "active_stack", "active_correction"]


def attach_inputs(parent, labels, market):
    raw, hourly, minute = recovery.paired_label_forecasts(parent, labels)
    context = PARENT.REF.PARSE(pd.DataFrame(market["plan"][lead.MARKET]))
    if not context[PARENT.REF.KEYS].equals(raw[PARENT.REF.KEYS]):
        raise ValueError("The archived market readings must cover the same original contracts and clocks")
    physical = raw.price_up_probability.where(raw.verdict.eq("LONG"), raw.price_down_probability)
    book = REPLAY.attach_prior(raw.assign(original_hurdle=raw.probability.div(physical)))
    for label, head in (("hourly", hourly), ("minute", minute)):
        mass = head.price_up_probability + head.price_down_probability
        raw_odds = logit(book.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
        other_odds = logit(head.price_up_probability.div(mass).clip(1.e-4, 1. - 1.e-4))
        book[f"{label}_delta"] = (other_odds - raw_odds).clip(-4., 4.)
    return book.assign(cohort=book.cohort.where(book.cohort.eq("primary_2026"), "other_calendars"),
                       unanimous_original=book.verdict.eq(hourly.verdict) & book.verdict.eq(minute.verdict),
                       btc_impulse=context.btc_impulse, alt_impulse=context.alt_impulse)


def design(rows):
    base = CONFIDENCE.direction_design(rows, "learned_slope")
    heads = rows[["hourly_delta", "minute_delta"]].to_numpy()
    impulses = rows[["btc_impulse", "alt_impulse"]].fillna(0.).to_numpy()
    return np.column_stack([base, heads, impulses])


def agreement_design(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    raw_margin = (rows.price_up_probability - rows.price_down_probability).abs().to_numpy()
    btc, alt = (rows[key].fillna(0.).to_numpy() for key in ("btc_impulse", "alt_impulse"))
    against = np.maximum(0., -btc * sign)
    # Only the error correction can react to market pressure conditional on the common direction.
    states = [sign * against * rows.market_regime.eq(state).to_numpy() for state in PARENT.policy.REGIMES]
    return np.column_stack([sign, sign * raw_margin, sign * against, alt * against, *states])


def enough_labels(rows, primary_minimum):
    up = int(rows.price_sign.gt(0.).sum())
    return len(rows) >= primary_minimum and min(up, len(rows) - up) >= 6


def estimate(known, offered, costs):
    training = known.loc[known.price_sign.ne(0.)]
    unanimous = training.loc[training.unanimous_original]
    have_stack = enough_labels(training, MIN_FIT)
    have_correction = have_stack and enough_labels(unanimous, MIN_UNANIMOUS)
    fit = {"nonflat": len(training), "unanimous_nonflat": len(unanimous), "fit_stack": have_stack, "fit_correction": have_correction}
    if not have_stack:
        original = offered.assign(active_stack=False, active_correction=False)
        return {STACK: original, CONTEXT: original}, fit

    baseline = logit(offered.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
    correction = np.zeros(len(offered))
    beta = direction.fit_research_adjustment(design(training), training.original_up_nonflat,
                                            training.price_sign.gt(0.), weighted_windows(training))
    offsets = design(offered) @ beta
    if have_correction:
        local = logit(unanimous.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + design(unanimous) @ beta
        gamma = direction.fit_research_adjustment(agreement_design(unanimous), expit(local),
                                                 unanimous.price_sign.gt(0.), weighted_windows(unanimous))
        correction = (agreement_design(offered) @ gamma) * offered.unanimous_original.to_numpy()
    clearance = CONFIDENCE.conditional_costs(offered, costs)
    variants = {}
    for name, odds in ((STACK, baseline + offsets), (CONTEXT, baseline + offsets + correction)):
        conditional_up = expit(odds)
        up = (1. - offered.original_flat) * conditional_up
        down = (1. - offered.original_flat) * (1. - conditional_up)
        long = up.ge(down)
        score = (up * clearance["LONG"]).where(long, down * clearance["SHORT"])
        variants[name] = offered.assign(original_up_nonflat=conditional_up, price_up_probability=up,
            price_down_probability=down, signed_strength=up - down, verdict=np.where(long, "LONG", "SHORT"),
            probability=score, active_stack=have_stack, active_correction=have_correction)
    return variants, fit


def forecast(book, costs, *, excluded=None):
    boundary = (book.signal_at - pd.Timedelta(nanoseconds=1)).dt.to_period("W-SUN").dt.start_time
    available = book.complete_at + PARENT.policy.READY_LAG
    allowed = book.cohort.ne(excluded) if excluded is not None else pd.Series(True, index=book.index)
    ratings = {STACK: [], CONTEXT: []}
    chronology = []
    for start, offered in book.groupby(boundary, sort=True):
        prior = book.loc[allowed & available.lt(start) & book.signal_at.ge(start - LOOKBACK)]
        variants, fit = estimate(prior, offered, costs)
        for key, rows in variants.items():
            ratings[key].append(rows.assign(fit_boundary=start))
        chronology.append({"fit_boundary": start.isoformat(), "first_forecast": offered.signal_at.min().isoformat(),
                           "latest_training_receipt": available.loc[prior.index].max().isoformat() if len(prior) else None,
                           "sources": sorted(prior.cohort.unique()), **fit})
    result = {name: pd.concat(rows).sort_index() for name, rows in ratings.items()}
    for rows in result.values():
        if (not rows.verdict.eq(np.where(rows.signed_strength.ge(0.), "LONG", "SHORT")).all()
                or not rows.probability.between(0., np.maximum(rows.price_up_probability, rows.price_down_probability) + 1.e-10).all()):
            raise ValueError("Funded score and signed strength must agree with the physical direction")
    return result, chronology


def rates_with_funding(forecasts):
    frame = {}
    for name, rows in forecasts.items():
        long = rows.verdict.eq("LONG")
        frame[name] = rows.assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                                  direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))
    return frame


def attribution(raw, rows, comparison, mask, *, baseline_name=STACK):
    pilot, default, baseline = rows.loc[mask], raw.loc[mask], comparison.loc[mask]
    proof = CONFIDENCE.summarize(pilot, baseline, default, baseline_name=baseline_name)
    anchor, chosen = REPLAY.matched_entries(default, pilot, strata=REPLAY.GROUPS, trial_cut=0.)
    return {**proof, "registered_volume_diagnostic": REPLAY.robust_comparison(anchor, chosen),
            f"direction_changes_vs_{'stack' if baseline_name == STACK else baseline_name}": int(pilot.verdict.ne(baseline.verdict).sum())}


def evaluate(raw, rated, target):
    allowed = raw.cohort.eq(target) if target != rank.COMBINED else pd.Series(True, index=raw.index)
    scopes = {"all": allowed, "unanimous_input": allowed & raw.unanimous_original}
    scopes.update({f"{state}/{side}": allowed & raw.market_regime.eq(state) & raw.verdict.eq(side)
                   for state, side in raw[["market_regime", "verdict"]].drop_duplicates().itertuples(index=False, name=None)})
    all_rows = {RAW: raw, **rated}
    diagnostics = {scope: {name: attribution(raw, rows, rated[STACK], mask) for name, rows in all_rows.items()}
                   for scope, mask in scopes.items()}
    frames = {name: REPLAY.admission_frames(raw, rows if target != rank.COMBINED else rows.assign(cohort=rank.COMBINED))
              for name, rows in all_rows.items()}
    replay = PARENT.walk.observe(frames, target, cross_calendar=target != rank.COMBINED, cuts=PARENT.policy.CUTS)
    return {"results": diagnostics, "six_hour_rules": replay}


def main():
    parent, labels, _, carry, terms, sources = recovery.dissent.load_inputs()
    market, digest = PARENT.archive.source_book(lead.OUT, terms)
    sources[lead.OUT.name] = digest
    if market["sources"][PARENT.OUT.name] != sources[PARENT.OUT.name]:
        raise ValueError("Preserve the original prediction and funding lineage")
    offers = attach_inputs(parent, labels, market)
    seed, seed_sources = CONFIDENCE.training_book()
    if not (seed.complete_at + PARENT.policy.READY_LAG).lt(PARENT.REF.START).all():
        raise ValueError("The conditional cost model must finish training before 2026")
    exact, coverage, _ = PARENT.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("The holdouts must all have original quote and funding receipts")
    paid = lead.study.score_funded({RAW: offers}, exact[RAW])[RAW]
    with threadpool_limits(limits=1):
        costs = CONFIDENCE.fit_costs(seed.loc[seed.price_sign.ne(0.)])
        cases = {calendar: forecast(paid, costs, excluded=calendar if calendar in rank.CALENDARS else None)
                 for calendar in (rank.COMBINED, *rank.CALENDARS)}
    plan = {calendar: {key: PARENT.CROSS.RECORD(rows.assign(fit_boundary=rows.fit_boundary.map(pd.Timestamp.isoformat)), FIELDS)
                       for key, rows in models.items()} for calendar, (models, _) in cases.items()}
    report = {**terms, "status": "sealed_before_evaluation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**sources, **seed_sources}, "plan": plan, "seal_sha256": PARENT.STUDY.proof_hash(plan),
              "fit_settings": {"period": "weekly", "lookback_days": LOOKBACK.days, "min_price_labels": MIN_FIT,
                               "min_unanimous_price_labels": MIN_UNANIMOUS},
              "scope": "Stack the original, hourly-label and delayed-minute price forecasts. Separately fit corrections "
                       "only on previous cases where all three agreed, using closed market impulses. Keep 2025 cost calibration "
                       "and fixed 2026 contracts, four-hour execution, fees, slippage and funding. Weekly fits only use prior paid "
                       "receipts; strict transfer removes the whole evaluated calendar. Six-hour admission still requires "
                       "later confirmation, equal-count results and realized 55% wins. These are historical held-out comparisons."}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "fit_settings")):
            raise ValueError("The sealed comparison cannot be replaced after reading the historical results")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)
    evidence = {}
    for calendar, (models, history) in cases.items():
        evidence[calendar] = {**evaluate(paid, rates_with_funding(models), calendar), "fit_chronology": history}
        item = evidence[calendar]["results"]["unanimous_input"][CONTEXT]
        print(calendar, "shared-error actual price", item["actual_direction_hits"], "/", item["nominees"],
              "funded at 55", item["admitted_at_55"]["wins"], "/", item["admitted_at_55"]["n"],
              "adaptive admissions", evidence[calendar]["six_hour_rules"]["positions"]["paid"]["n"], flush=True)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
                     "evidence_sha256": PARENT.STUDY.proof_hash(evidence)})


if __name__ == "__main__":
    main()
