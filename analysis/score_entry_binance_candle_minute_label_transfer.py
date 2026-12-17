"""Independently transfer the frozen quarterly minute-label direction forecasts."""

import argparse
from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cost_consensus_transfer as archived
import score_entry_binance_candle_minute_label_refit as labels
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


REF, STUDY, CROSS, REPLAY = labels.REF, labels.STUDY, labels.cross, labels.quarterly.REPLAY
OUT = labels.OUT.with_stem("score_entry_binance_candle_minute_label_transfer")
MODELS = OUT.parent / ".cache/binance_minute_label_transfer_models.joblib"
RECEIPTS = OUT.parent / ".cache/binance_minute_label_transfer_receipts.json"
ARMS = labels.ARMS
FROZEN_MINUTE = "frozen_2025_minute_labels"
PAID = archived.PAID


def original_inputs():
    held, parent, terms, sources, _, _ = labels.quarterly.inputs()
    material = labels.OUT.read_bytes()
    old = json.loads(material)
    if (old["status"] != "historical_validation" or old["sources"] != sources or labels.held_digest(held) != old["held_windows_sha256"]
            or any(old[key] != value for key, value in terms.items()) or STUDY.proof_hash(old["plan"]) != old["seal_sha256"]
            or STUDY.proof_hash(old["evidence"]) != old["evidence_sha256"]):
        raise ValueError("Only transfer models that reproduce the sealed original direction comparison")
    return held, parent, terms, {**sources, labels.OUT.name: sha256(material).hexdigest()}, old


def reserve(held, terms):
    added, quotes, availability, sources = archived.reserve(held, terms)
    old, fingerprint = archived.source_book(archived.OUT, terms)
    original = REF.PARSE(pd.DataFrame(old["plan"][archived.METHODS[0]]))
    if not added[REF.KEYS].equals(original[REF.KEYS]) or any(old["sources"][name] != value for name, value in sources.items()):
        raise ValueError("Use the unchanged disjoint nomination calendars")
    paid = [*quotes, *old["new_exact_receipts"]]
    # The original low-score replay also settled alternative four-hour payoffs on these clocks.
    other_path = OUT.with_stem("score_entry_binance_candle_low_raw_score_transfer")
    other, other_hash = archived.source_book(other_path, terms)
    paid.extend(other["new_exact_receipts"])
    return added, paid, availability, {**sources, archived.OUT.name: fingerprint, other_path.name: other_hash}


def load_models(held, parent, old, terms, sources, market):
    model_sources = {name: value for name, value in sources.items() if name in old["sources"] or name == labels.OUT.name}
    if not MODELS.is_file():
        panel, digest = labels.quarterly.closed_panel(held, market)
        if digest != old["hourly_windows_sha256"]:
            raise ValueError("The original hourly training windows cannot be recovered")
        original_time = pd.Timestamp(old["observed_at_kst"]).tz_localize("Asia/Seoul").timestamp()
        available = {path.stem for path in labels.minute.CACHE.glob("*.zip") if path.stat().st_mtime <= original_time}
        paired, coverage = labels.minute_labels(panel, held, terms, archive_paths=available)
        if coverage != old["coverage"]:
            raise ValueError(f"The original minute archive inventory does not reconcile: {coverage}")
        models = {}
        fields = [*REF.KEYS, *REF.WINDOW, "proxy_price_ratio", "minute_ratio"]
        with threadpool_limits(limits=2):
            for cutoff in labels.quarterly.CUTS:
                beginning = cutoff - pd.DateOffset(years=1)
                training = paired.loc[paired.signal_at.ge(beginning) & paired.complete_at.lt(cutoff)]
                note = old["training"][cutoff.isoformat()]
                if STUDY.proof_hash(CROSS.RECORD(training.sort_values(REF.KEYS), fields)) != note["matched_labels_sha256"]:
                    raise ValueError(f"The paired price labels changed at {cutoff.date()}")
                hourly, before = labels.refit.direction_fit(training, cutoff, beginning)
                delayed, after = labels.refit.direction_fit(training.assign(proxy_price_ratio=training.minute_ratio), cutoff, beginning)
                if before != note["hourly_fit"] or after != note["minute_fit"]:
                    raise ValueError(f"The fitted labels differ at {cutoff.date()}")
                models[cutoff.isoformat()] = {labels.HOURLY: hourly, labels.DELAYED: delayed}
                print("Reproduced", len(training), "paired labels before", cutoff.date(), flush=True)
        stream = BytesIO()
        joblib.dump(models, stream, compress=3)
        material = stream.getvalue()
        save_once(MODELS, {"sources": model_sources, "sha256": sha256(material).hexdigest(), "models": material,
                           "parent_revision": parent["metadata"]["revision"]})
    cached = joblib.load(MODELS)
    material = cached["models"]
    if cached["sources"] != model_sources or cached["parent_revision"] != parent["metadata"]["revision"] or sha256(material).hexdigest() != cached["sha256"]:
        raise ValueError("The retained quarterly model file must match the original validation")
    return joblib.load(BytesIO(material)), cached["sha256"]


def score(held, offered, parent, fits, original, market, *, panel=None):
    # Rebuild both the original test contracts and the added ones through the same closed-hour feature pipeline.
    original_rows = held.assign(cohort="original")
    together = pd.concat([original_rows, offered], ignore_index=True)
    supplied = labels.quarterly.full_features(together, market, panel=panel)
    frozen = fits[REF.START.isoformat()][labels.HOURLY]
    raw, costs = parent["raw_models"]
    plans = {arm: [] for arm in ARMS}
    for start, stop in zip(labels.quarterly.CUTS, (*labels.quarterly.CUTS[1:], pd.Timestamp("2027-01-01")), strict=True):
        scope = supplied.loc[supplied.signal_at.ge(start) & supplied.signal_at.lt(stop)]
        fitted = {labels.quarterly.RAW: raw, labels.quarterly.FROZEN: frozen, **fits[start.isoformat()]}
        with threadpool_limits(limits=2):
            for arm, model in fitted.items():
                plans[arm].append(labels.refit.quote_forecast(scope, model, costs))
    checked = {}
    fields = ["probability", *labels.refit.PROBABILITIES, "signed_strength"]
    for arm in ARMS:
        rows = pd.concat(plans[arm]).sort_values("signal_at")
        old = rows.loc[rows.cohort.eq("original")].reset_index(drop=True)
        sealed = REF.PARSE(pd.DataFrame(original["plan"][arm])).sort_values("signal_at").reset_index(drop=True)
        if (not old[[*REF.KEYS, "verdict"]].equals(sealed[[*REF.KEYS, "verdict"]])
                or not np.allclose(old[fields], sealed[fields], rtol=0., atol=1.e-10)):
            raise ValueError(f"The restored {arm} model could not reproduce its original forecasts")
        new = rows.loc[~rows.cohort.eq("original")].reset_index(drop=True)
        if not new.verdict.eq(np.where(new.signed_strength.ge(0.), "LONG", "SHORT")).all():
            raise ValueError(f"Scores and signed price strength disagree in {arm}")
        checked[arm] = CROSS.RECORD(new, labels.quarterly.FIELDS)
    return checked


def settle(archive, carried):
    plans = {arm: REF.PARSE(pd.DataFrame(rows)) for arm, rows in archive["plan"].items()}
    admit = {arm: REPLAY.entries(rows) for arm, rows in plans.items()}
    previous = CROSS.depth.leaders.receipt_rows([*carried, *archive.get("new_exact_receipts", [])])
    observed = previous.groupby(REF.KEYS)[PAID]
    if ((observed.max() - observed.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("The independent calendars have inconsistent original price and funding receipts")
    exact = CROSS.RECORD(previous.drop_duplicates(REF.KEYS), [*REF.KEYS, *PAID])
    quoted, coverage, added = CROSS.depth.price_plans(archive, admit, exact, all_choices=True, cache=RECEIPTS)
    results = {}
    for arm, plan in plans.items():
        paid = plan.merge(quoted, on=REF.KEYS, validate="one_to_one", how="left")
        long = paid.verdict.eq("LONG")
        results[arm] = paid.assign(net_pct=paid.long_net_pct.where(long, paid.short_net_pct),
                                  direction_hit=paid.price_sign.eq(np.where(long, 1., -1.)))
    return plans, results, coverage, added


def evaluate(paid):
    original = paid[labels.quarterly.RAW]
    periods = {"all": original, **{f"calendar/{name}": rows for name, rows in original.groupby("cohort")},
               **{f"quarter/{name}": rows for name, rows in original.groupby(original.signal_at.dt.to_period("Q"))}}
    states = {f"{state}/{side}": side for state in labels.quarterly.ARCHIVE.policy.REGIMES for side in CROSS.SIDES}
    periods.update({scope: original.loc[original.market_regime.eq(scope.partition("/")[0])] for scope in states})
    results = {}
    for name, scope in periods.items():
        portfolios = {arm: REPLAY.entries(rows.loc[scope.index]) for arm, rows in paid.items()}
        if name in states:
            portfolios = {arm: rows.loc[rows.verdict.eq(states[name])] for arm, rows in portfolios.items()}
        result = {}
        for arm, rows in portfolios.items():
            outcome = rows.net_pct
            exact = outcome.dropna()
            trimmed = exact.drop(exact.idxmax()) if len(exact) else exact
            result[arm] = {"eligible_at_55": len(rows), "missing_paid": int(outcome.isna().sum()), "funded": observed_target(outcome),
                           "without_best_trade": observed_target(trimmed),
                           "omit_each_entry_month": {month.isoformat(): observed_target(outcome.loc[rows.block_start.ne(month)])
                                                     for month in sorted(rows.block_start.unique())},
                           "actual_price_direction_hits": int(rows.direction_hit.sum())}
        if not any(row["missing_paid"] for row in result.values()):
            for arm in (name for name in (labels.DELAYED, labels.HOURLY, FROZEN_MINUTE) if name in portfolios):
                result[arm]["same_count_vs_registered"] = REPLAY.robust_comparison(*REPLAY.matched_entries(
                    portfolios[labels.quarterly.RAW], portfolios[arm], strata=REPLAY.GROUPS))
                fixed = portfolios[labels.quarterly.RAW]
                fixed_clocks = fixed[[*REF.KEYS]]
                if len(fixed_clocks):
                    variant = fixed_clocks.merge(paid[arm], on=REF.KEYS, validate="one_to_one")
                    variant.index = fixed.index
                    result[arm]["same_registered_clocks"] = labels.refit.comparison(fixed, variant)
            result["same_count_delayed_vs_hourly"] = REPLAY.robust_comparison(*REPLAY.matched_entries(
                portfolios[labels.HOURLY], portfolios[labels.DELAYED], strata=REPLAY.GROUPS))
            if FROZEN_MINUTE in portfolios:
                result["same_count_delayed_vs_frozen_minute"] = REPLAY.robust_comparison(*REPLAY.matched_entries(
                    portfolios[FROZEN_MINUTE], portfolios[labels.DELAYED], strata=REPLAY.GROUPS))
        results[name] = result
    return results


def main(*, test_frozen_minute=False):
    held, parent, terms, frozen_sources, original = original_inputs()
    candidates, carried, availability, archive_sources = reserve(held, terms)
    sources = {**frozen_sources, **archive_sources}
    output = OUT.with_stem(f"{OUT.stem}_frozen_minute") if test_frozen_minute else OUT
    if test_frozen_minute:
        previous, fingerprint = archived.source_book(OUT, terms)
        carried.extend(previous["new_exact_receipts"])
        sources[OUT.name] = fingerprint
    if output.is_file():
        report = json.loads(output.read_bytes())
        if (report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or any(report[key] != value for key, value in terms.items())):
            raise ValueError("Keep the original independent plan during quote retries")
    else:
        observed = kst_now()
        market = STUDY.PAYOFF.funded.market_history(observed, start=CROSS.START)
        fits, model_digest = load_models(held, parent, original, terms, sources, market)
        if test_frozen_minute:
            if previous["model_sha256"] != model_digest:
                raise ValueError("The frozen test must use the models already reproduced on the same clocks")
            named = labels.quarterly.full_features(candidates, market)
            model = fits[REF.START.isoformat()][labels.DELAYED]
            with threadpool_limits(limits=2):
                scored = labels.refit.quote_forecast(named, model, parent["raw_models"][1])
            if not scored.verdict.eq(np.where(scored.signed_strength.ge(0.), "LONG", "SHORT")).all():
                raise ValueError("The fixed-minute score must agree with the forecast direction")
            plan = {**previous["plan"], FROZEN_MINUTE: CROSS.RECORD(scored, labels.quarterly.FIELDS)}
        else:
            plan = score(held, candidates, parent, fits, original, market)
        report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
                  "sources": sources, "available": availability, "model_sha256": model_digest,
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
        write_json(output, report)
    _, paid, coverage, added = settle(report, carried)
    proof = evaluate(paid)
    write_json(output, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "new_exact_receipts": [*report.get("new_exact_receipts", []), *added], "funding_coverage": coverage,
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Reproduce every previous hourly-label and delayed-minute-label forecast before quoting the separate calendar. "
                 "Use the same trained head for the same quarter and the same registered cost head on the identical transfer nominations. "
                 "Every scored entry uses an already completed model fit. Historical settlements cover the same fifth-minute entry, four-hour "
                 "exit, fees, slippage and funding for both directions. The optional frozen-minute head uses the January "
                 "model across every held quarter, with all other sealed forecasts unchanged."})
    for name, result in proof["all"].items():
        if name not in (*ARMS, FROZEN_MINUTE):
            continue
        paid = result["funded"]
        print(name, paid["wins"], "/", paid["n"], round(paid["sum_net_pct"], 2), "net points", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-minute", action="store_true", help="Compare the fixed 2025 minute-label head on the sealed new clock list")
    main(test_frozen_minute=parser.parse_args().frozen_minute)
