"""Check whether closed taker flow improves actual four-hour direction on fixed contracts."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_directional_rescore as archive_features
import score_entry_binance_candle_funded_raw_direction_regime_interactions as price_fit
import score_entry_binance_candle_monthly_price_refresh_replay as calendar
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


RAW, REF, STUDY, INDEPENDENT = calendar.RAW, calendar.REF, calendar.STUDY, calendar.independent
OUT = RAW.OUT.with_stem("score_entry_binance_candle_funded_closed_taker_direction")
REPLAY = RAW.OUT.with_stem("score_entry_binance_candle_closed_taker_direction_replay")
RECEIPTS = OUT.parent / ".cache/binance_closed_taker_direction_receipts.json"
FIELDS = ("taker_last_hour", "taker_change", "taker_price_disagreement", "taker_prior_hours_available")
MODEL = price_fit.POOLED


def taker_measurements(bars):
    quote = bars.value.where(bars.value.gt(0.) & bars.taker_buy_value.between(0., bars.value))
    signed = 2. * bars.taker_buy_value.where(quote.notna()) - quote
    imbalance = signed.rolling(4).sum() / quote.rolling(4).sum()
    preceding = (signed.rolling(20).sum() / quote.rolling(20).sum()).shift(4)
    surprise = (imbalance - preceding).where(preceding.notna(), 0.)
    recent_move = 100. * np.log(bars.close).diff(4)
    disagreement = imbalance * (1. - np.sign(imbalance) * np.tanh(recent_move / 4.))
    return bars[[]].assign(taker_last_hour=signed / quote, taker_change=surprise, taker_price_disagreement=disagreement,
                           taker_prior_hours_available=preceding.notna().astype(float))


def flow_levels(rows, with_lag):
    base = RAW.price_features(rows, with_lag)
    return np.column_stack([base, rows.taker_last_hour, rows.flow4])


def flow_changes(rows, with_lag):
    levels = flow_levels(rows, with_lag)
    pressure = np.tanh(rows.log_turnover.to_numpy(dtype=float)) * rows.flow4
    return np.column_stack([levels, rows.taker_change, rows.taker_price_disagreement, pressure, rows.taker_prior_hours_available])


DESIGNS = {"closed_taker_levels": flow_levels, "closed_taker_changes": flow_changes}


def evaluate(panel):
    return {state: {f"{method}/{cut:.3f}": price_fit.evaluate(RAW.lag.scope(panel, state), method, cut)
                    for method in (MODEL, *DESIGNS) for cut in RAW.lag.CUTS} for state in ("all", *RAW.SCORE.STATES)}


def historical(source, hashes, past, held, prior):
    joined, walked, folds = RAW.train_walk(past, predictor=partial(price_fit.predict, designs=DESIGNS))
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    known = joined.loc[(joined.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = past.loc[(past.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    fit_receipt = RAW.SCORE.fit_receipt(known, cutoff)
    if fit_receipt != prior["prior_fit"]:
        raise ValueError("The additional taker readings must preserve the earlier funded trade training clocks")
    before = evaluate(walked)
    rules = {}
    for state, options in before.items():
        accepted = [key for key, item in options.items() if not key.startswith(f"{MODEL}/") and item["passes"]]
        if accepted:
            rules[state] = max(accepted, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                          options[key]["funded"]["n"]))
    fitted = price_fit.fit_designs(known, DESIGNS)
    validation, compact = {}, {}
    for name, fresh in held.groupby("calendar"):
        nominated = RAW.price_targets(RAW.lag.nominate(RAW.lag.admission.snapshot(origin, fresh)))
        validation[name] = evaluate(price_fit.forecast_designs(fitted, nominated, DESIGNS))
        states = compact[name] = {}
        for state, options in validation[name].items():
            control = options[f"{MODEL}/{TARGET:.3f}"]["funded"]
            expected = prior["by_calendar"][name][state][MODEL]["paid"]
            if any(not np.isclose(control[key], expected[key], atol=1.e-9, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("Use the published no-flow direction score as the exact-cost control")
            states[state] = {key: {**{field: item["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                  **{field: item[field] for field in ("gross_price_direction", "same_count_pooled_net_delta_pct_points",
                                                                     "same_count_pooled_losses_avoided", "passes")}}
                             for key, item in options.items() if key.endswith("/0.550") or key == rules.get(state)}
        print(name, {method: (row["wins"], row["n"], row["sum_net_pct"]) for method, row in states["all"].items()}, flush=True)
    selected = [state for state, key in rules.items() if all(results[state][key]["passes"] for results in validation.values())]
    report = {**{key: source[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "historical_validation",
              "observed_at_kst": kst_now().isoformat(), "sources": hashes, "fit": fit_receipt, "folds": folds,
              "rules_from_2025": rules, "prior_tests": before, "by_calendar": validation,
              "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": selected,
              "fit_with_earlier_taker_hours": int(known.taker_prior_hours_available.sum()),
              "scope": "Use closed traded-quote taker flow in the previous hour and four hours. Test whether its change from the preceding "
                       "20 hours, turnover and disagreement with closed returns improve the realized four-hour sign. "
                       "Freeze the nominated contracts and the original cost-probability calibration."}
    write_json(OUT, report)
    return fitted, rules


def main():
    expanded, baseline, registered = REF.registered_models()
    book, leaders, prior, hashes = calendar.sources()
    _, original = REF.verified_plan(book, registered, baseline)
    if not REPLAY.is_file():
        builder = partial(archive_features.inputs, extra_measurements=taker_measurements, extra_fields=FIELDS)
        settings, archive_hashes, _, earlier, held = RAW.lag.admission.archive.priced_books(feature_builder=builder)
        if (any(prior["sources"].get(key) != value for key, value in archive_hashes.items())
                or prior["prior_fit"] != registered["metadata"]["training"]):
            raise ValueError("Preserve the original price and funded training archive")
        fitted, rules = historical(settings, {**archive_hashes, **hashes}, earlier, held, prior)
        offered = calendar.closed_holdout(leaders, original, expanded, baseline, registered, extra_measurements=taker_measurements)
        draft = price_fit.forecast_designs(fitted, offered.reset_index(), DESIGNS)
        paired = original.set_index(REF.KEYS).sort_index()
        anchor = draft[MODEL].set_index(REF.KEYS)
        fields = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
        if (not anchor.index.equals(paired.index) or not anchor.verdict.eq(paired.verdict).all()
                or not np.allclose(anchor[fields], paired[fields], atol=1.e-9, rtol=0.)):
            raise ValueError("Reproduce the original prices and direction predictions on every separate test clock")
        for name in DESIGNS:
            proposed = draft[name].set_index(REF.KEYS)
            paired[f"{name}_verdict"] = proposed.verdict
            paired[f"{name}_probability"] = proposed.probability
        fields = [*REF.FIELDS, *(f"{name}_{key}" for name in DESIGNS for key in ("verdict", "probability"))]
        plan = STUDY.settlement.records(paired.reset_index().sort_values("signal_at"), fields)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "sealed_before_pricing",
                  "observed_at_kst": kst_now().isoformat(), "sources": {**hashes, "earlier_closed_taker_sha256": sha256(OUT.read_bytes()).hexdigest()},
                  "original_calendar_sha256": book["seal_sha256"], "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "earlier_rules": rules, "variants": tuple(DESIGNS)}
        write_json(REPLAY, report)
    else:
        report = json.loads(REPLAY.read_bytes())
    rebuilt = INDEPENDENT.verified_plan(report, original, {**hashes, "earlier_closed_taker_sha256": sha256(OUT.read_bytes()).hexdigest()})
    if report["status"] != "settled":
        INDEPENDENT.settle(report, rebuilt, book, output=REPLAY, receipts=RECEIPTS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
