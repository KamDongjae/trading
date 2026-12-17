"""Compare frozen and quarterly updated prices and cost models outside the evaluation holds."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_refitted_candidate_pool as pool
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


vintage, REF, STUDY, cross = pool.vintage, pool.REF, pool.STUDY, pool.cross
refit, ARCHIVE, REPLAY = vintage.refit, vintage.ARCHIVE, vintage.REPLAY
OUT = pool.OUT.with_stem("score_entry_binance_candle_quarterly_refit")
CUTS = tuple(pd.Timestamp(f"2026-{month:02d}-01") for month in (1, 4, 7, 10))
RAW, POOLED, FROZEN, PRICE, JOINT = "registered", "frozen_2024_2025", "frozen_2025", "quarterly_price_only", "quarterly_price_and_cost"
ARMS = (RAW, POOLED, FROZEN, PRICE, JOINT)
FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability", *refit.PROBABILITIES, "signed_strength"]


def inputs():
    book, terms, hashes = vintage.inputs()
    held = book.loc[book.signal_at.ge(REF.START)].reset_index(drop=True)
    prior_raw = pool.OUT.read_bytes()
    prior = json.loads(prior_raw)
    if (held.empty or not held.signal_at.is_unique or held.timestamp.shift(-1).lt(held.complete_at).any()
            or prior["status"] != "historical_validation" or any(prior[k] != value for k, value in terms.items())
            or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]
            or STUDY.proof_hash(prior["evidence"]) != prior["evidence_sha256"]):
        raise ValueError("Use the original closed-price ledger and exact four-hour costs")
    model, other_terms, _, _, _, source_anchor = pool.earlier.source_book()
    if other_terms != terms:
        raise ValueError("The rolling fits must retain the original funded return terms")
    return held, model, terms, {**hashes, pool.OUT.name: sha256(prior_raw).hexdigest()}, source_anchor, prior


def closed_panel(held, market):
    blocks = held[["signal_at", *REF.WINDOW]].copy().assign(contract="")
    # The dense reader expects one contract to locate; every other row is only an excluded holding window.
    blocks.loc[blocks.index[-1], "contract"] = "BTCUSDT"
    raw, _ = cross.dense.closed_features(blocks, label_from=cross.VALIDATION, label_before=CUTS[-1],
                                         supplemental=cross.measurements, include_price_ratio=True)
    panel = cross.design(raw, market)
    dates = panel[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    if len(cross.dense.windows.separate_from(dates, held[REF.WINDOW])) != len(dates):
        raise ValueError("A proxy training label overlaps an exact 2026 evaluation window")
    return panel, STUDY.proof_hash(cross.RECORD(dates, REF.WINDOW))


def full_features(held, market, *, panel=None):
    if panel is None:
        windows = held[REF.CLOCK]
        tapes = STUDY.FRESH.score_features(windows.iloc[:0].assign(contract=""), windows, since=REF.START,
                                           supplemental=cross.measurements)
        panel = cross.design(tapes, market)
    inputs = panel.set_index(REF.KEYS)[list(cross.FEATURES)]
    selected = held[[*REF.CLOCK, "cohort", "contract", "ticker"]].join(inputs, on=REF.KEYS, validate="one_to_one")
    if not pd.MultiIndex.from_frame(selected[REF.KEYS]).isin(inputs.index).all():
        raise ValueError("Every fixed evaluation contract needs its original closed-hour context")
    return selected


def fit_quarter(panel, cutoff):
    start = cutoff - pd.DateOffset(years=1)
    train = panel.loc[panel.signal_at.ge(start) & panel.complete_at.lt(cutoff)]
    if train.empty or not train.complete_at.lt(cutoff).all():
        raise ValueError("Each quarterly model needs closed labels strictly before its cutoff")
    dates = train[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    models = cross.fit(train, before=cutoff)
    return models, {"fit_before_kst": cutoff.isoformat(), "start_kst": start.isoformat(),
                    "latest_label_end_kst": train.complete_at.max().isoformat(), "contract_windows": len(train),
                    "independent_proxy_windows": len(dates), "windows_sha256": STUDY.proof_hash(cross.RECORD(dates, REF.WINDOW)),
                    "current_year_proxy_windows": int(dates.timestamp.ge(REF.START).sum())}


def seal(held, registration, terms, hashes, anchor, previous):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    offers = full_features(held, market)
    panel, digest = closed_panel(held, market)
    paths = {name: [] for name in ARMS}
    fits = {}
    with threadpool_limits(limits=2):
        locked, locked_digest = pool.fit_pool(registration, market, held.iloc[[-1]][REF.CLOCK], previous["sources"],
                                             anchor["training"][refit.POOLED])
        if locked_digest != previous["model_sha256"]:
            raise ValueError("The frozen comparison must reproduce the earlier joint 2024–2025 model")
        for start, stop in zip(CUTS, (*CUTS[1:], pd.Timestamp("2027-01-01")), strict=True):
            block = offers.loc[offers.signal_at.ge(start) & offers.signal_at.lt(stop)]
            fitted, fits[start.isoformat()] = fit_quarter(panel, start)
            if start == REF.START:
                frozen = fitted
            choices = {RAW: registration["raw_models"], POOLED: locked, FROZEN: frozen,
                       PRICE: (fitted[0], frozen[1]), JOINT: fitted}
            for name, (model, costs) in choices.items():
                paths[name].append(refit.quote_forecast(block, model, costs))
            print(start.date(), fits[start.isoformat()]["contract_windows"], "fit labels;",
                  fits[start.isoformat()]["current_year_proxy_windows"], "2026 train clocks;",
                  len(block), "held contracts scored", flush=True)
    predictions = {name: pd.concat(parts).sort_index() for name, parts in paths.items()}
    raw = predictions[RAW]
    if (not raw.verdict.equals(held.verdict) or not np.allclose(
            raw[["probability", "price_up_probability", "price_down_probability"]],
            held[["probability", "price_up_probability", "price_down_probability"]], rtol=0., atol=1.e-10)):
        raise ValueError("The same exact price candidates must reproduce the registered directions and funded scores")
    plan = {name: cross.RECORD(rows, FIELDS) for name, rows in predictions.items()}
    report = {**terms, "status": "forecasts_sealed", "observed_at_kst": observed.isoformat(), "sources": hashes,
              "model_sha256": locked_digest, "training": fits, "proxy_windows_sha256": digest,
              "held_windows_sha256": STUDY.proof_hash(cross.RECORD(held[REF.WINDOW], REF.WINDOW)),
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def summarize(registered, frozen, trial):
    fixed_clocks = REPLAY.entries(registered)
    return {"directions_and_actual_win_rate": refit.direction_stats(trial),
            "at_55": refit.direction_stats(REPLAY.entries(trial)),
            "same_original_55_clocks": refit.comparison(fixed_clocks, trial.loc[fixed_clocks.index]),
            "same_original_55_clocks_vs_frozen_year": refit.comparison(frozen.loc[fixed_clocks.index], trial.loc[fixed_clocks.index]),
            "equal_count_month_regime_side_at_55": refit.comparison(*REPLAY.matched_entries(registered, trial, strata=REPLAY.GROUPS))}


def evaluate(held, report):
    forecasts = {}
    for name, tape in report["plan"].items():
        predicted = REF.PARSE(pd.DataFrame(tape))
        if (not predicted[[*REF.CLOCK, "cohort", "contract"]].equals(held[[*REF.CLOCK, "cohort", "contract"]])
                or not predicted.verdict.eq(np.where(predicted.signed_strength.ge(0.), "LONG", "SHORT")).all()):
            raise ValueError("Each quarterly score must retain the original contract, time and aligned forecast direction")
        long = predicted.verdict.eq("LONG")
        forecasts[name] = predicted.assign(price_sign=held.price_sign, long_net_pct=held.long_net_pct, short_net_pct=held.short_net_pct,
            net_pct=held.long_net_pct.where(long, held.short_net_pct), direction_hit=held.price_sign.eq(np.where(long, 1., -1.)))
    fixed, frozen = forecasts[RAW], forecasts[FROZEN]
    groups = {"all": fixed, "after_first_update": fixed.loc[fixed.signal_at.ge(CUTS[1])], **dict(refit.scopes(fixed)),
              **{f"calendar/{name}": rows for name, rows in fixed.groupby("cohort")},
              **{f"quarter/{name}": rows for name, rows in fixed.groupby(fixed.signal_at.dt.to_period("Q").astype(str))}}
    results = {scope: {name: summarize(rows, frozen.loc[rows.index], frame.loc[rows.index]) for name, frame in forecasts.items()}
               for scope, rows in groups.items()}
    policies = {name: REPLAY.admission_frames(fixed, rows.assign(cohort="quarterly_2026")) for name, rows in forecasts.items()}
    operating = ARCHIVE.observe(policies, "quarterly_2026", cross_calendar=False)
    return {"independent_clocks": len(held), "comparisons": results, "chronological_six_hour_review": operating}


def run():
    held, model, terms, hashes, anchor, previous = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(held, model, terms, hashes, anchor, previous)
    if (report["sources"] != hashes or any(report[k] != value for k, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"] or report["model_sha256"] != previous["model_sha256"]
            or report["held_windows_sha256"] != STUDY.proof_hash(cross.RECORD(held[REF.WINDOW], REF.WINDOW))):
        raise ValueError("Do not change the scored positions or approved labels after the pre-settlement forecast seal")
    evidence = evaluate(held, report)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                    "scope": ("Refit the four-hour price direction and conditional cost clearance quarterly using only "
                              "closed hourly labels from the preceding 12 months. Permanently exclude any label that "
                              "overlaps the independently priced 2026 evaluation holds. Compare the original model, two-year "
                              "and one-year frozen models, and refreshing direction only or direction and costs. Settle each "
                              "forecast with its original exact minute quotes, fees, slippage and funding. Compare the original "
                              "55-point clocks and also replay six-hour cutoff training and forward confirmation.")})
    for name, summary in evidence["comparisons"]["after_first_update"].items():
        match = summary["same_original_55_clocks"]
        print(name, "price hits", summary["directions_and_actual_win_rate"]["hits"],
              "paid fixed-slot wins", match["trial"]["wins"], "/", match["trial"]["n"],
              "net delta", round(match["net_delta_pct_points"], 3), "pp", flush=True)


if __name__ == "__main__":
    run()
