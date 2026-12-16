"""Test market breadth excluding the nominated contract as a four-hour price input."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_direction_regime_interactions as validation
import score_entry_binance_candle_joint_price_and_win_replay as independent
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


RAW, REF, STUDY = validation.raw, independent.reference, independent.STUDY
OUT = RAW.OUT.with_stem("score_entry_binance_candle_funded_ex_contract_breadth")
REPLAY = RAW.OUT.with_stem("score_entry_binance_candle_ex_contract_breadth_replay")
RECEIPTS = OUT.parent / ".cache/binance_ex_contract_breadth_receipts.json"
MODEL = "price_only"
LEVELS, CHANGE = "ex_contract_breadth", "ex_contract_breadth_with_change"
VARIANTS = (LEVELS, CHANGE)
MIN_PEERS = 18
LAG = pd.Timedelta(hours=4)
MARKET_FIELDS = ("breadth1", "breadth4", "breadth24", "average_r4")
FEATURES = (*MARKET_FIELDS, "breadth4_change")


def breadth_context(market):
    panel = market[REF.KEYS].assign(breadth1=np.sign(market.r1), breadth4=np.sign(market.r4), breadth24=np.sign(market.r24),
                                    average_r4=np.clip(market.r4 / 6., -3., 3.))
    if panel.duplicated(REF.KEYS).any() or not np.isfinite(panel[list(MARKET_FIELDS)]).all(axis=None):
        raise ValueError("The breadth snapshot needs one finite observation per closed contract and clock")
    groups = panel.groupby("signal_at", sort=True)
    totals = groups[list(MARKET_FIELDS)].sum().assign(peers=groups.size())
    return totals, panel.set_index(REF.KEYS)


def attach(rows, breadth):
    totals, members = breadth

    def excluding_nominee(hours):
        keys = pd.MultiIndex.from_arrays([hours, rows.contract], names=REF.KEYS)
        own = members.reindex(keys).set_axis(rows.index)
        total = totals.reindex(hours).set_axis(rows.index)
        count = total.peers - own.breadth1.notna().astype(int)
        result = (total[list(MARKET_FIELDS)] - own.fillna(0.)).div(count, axis=0)
        return result.where(count.ge(MIN_PEERS), axis=0), count

    current, count = excluding_nominee(rows.signal_at)
    earlier, earlier_count = excluding_nominee(rows.signal_at - LAG)
    combined = current.assign(breadth4_change=current.breadth4 - earlier.breadth4)
    if not np.isfinite(combined).all(axis=None):
        raise ValueError("The retained market archive must cover the current and earlier breadth for every scored clock")
    return rows.join(combined, validate="one_to_one").assign(ex_contract_peers=count, ex_contract_earlier_peers=earlier_count)


def design(rows, method):
    base = RAW.price_features(rows, False)
    if method == MODEL:
        return base
    levels = rows[list(MARKET_FIELDS)].to_numpy(dtype=float)
    if method == LEVELS:
        return np.column_stack([base, levels])
    change = rows.breadth4_change.to_numpy(dtype=float) / 2.
    agreement = np.absolute(rows.breadth4.to_numpy(dtype=float)) * np.tanh(rows.r4.to_numpy(dtype=float) / 4.)
    return np.column_stack([base, levels, change, change * np.tanh(rows.btc_r4.to_numpy(dtype=float) / 3.), agreement])


def fit(known):
    base, *costs = RAW.fit(known, methods=(MODEL,))
    definite = known.loc[known.price_sign.ne(0.)]
    label, weights = definite.price_sign.gt(0.), weighted_windows(definite)
    models = {method: LogisticRegression(C=.10, max_iter=500).fit(design(definite, method), label, sample_weight=weights)
              for method in VARIANTS}
    return ({**base, **models}, *costs)


def forecast(fitted, rows, method):
    return RAW.forecast(fitted, rows, method, price_design=lambda offered, _: design(offered, method))


def compare_models(fitted, offered):
    result = {"fixed": RAW.FOUR.top(RAW.CAL.actions(offered), ["probability"])}
    for method in (MODEL, *VARIANTS):
        scored = forecast(fitted, offered, method)
        result[method] = scored.assign(net_pct=scored.long_net_pct.where(scored.verdict.eq("LONG"), scored.short_net_pct))
    return result


def audit(panel):
    return {state: {f"{method}/{cut:.3f}": validation.evaluate(RAW.lag.scope(panel, state), method, cut)
                    for method in (MODEL, *VARIANTS) for cut in RAW.lag.CUTS} for state in ("all", *RAW.SCORE.STATES)}


def closed_market(past, held, clocks):
    targets = pd.concat([past[REF.CLOCK], held[REF.CLOCK], clocks[REF.CLOCK]]).drop_duplicates()
    if not targets.signal_at.is_unique:
        raise ValueError("Each calibration and validation timestamp must have its own original regime and clock")
    earlier = targets.copy()
    for field in ("signal_at", "timestamp", "complete_at"):
        earlier[field] -= LAG
    earlier = earlier.assign(block_start=earlier.signal_at.dt.to_period("M").dt.start_time, market_regime="unknown")
    requested = pd.concat([targets, earlier], ignore_index=True).drop_duplicates("signal_at")
    return STUDY.FRESH.score_features(requested.iloc[:0].assign(contract=""), requested, since=targets.signal_at.min() - LAG,
                                     supplemental=lambda bars: REF.closed_inputs.measurements(bars)[["atr_pct"]])


def historical(source, hashes, past, held, original):
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    nominated, walked, folds = RAW.train_walk(past, predictor=lambda known, offered: compare_models(fit(known), offered))
    prior = audit(walked)
    rules = {}
    for state, options in prior.items():
        eligible = [key for key, item in options.items() if not key.startswith(f"{MODEL}/") and item["passes"]]
        if eligible:
            rules[state] = max(eligible, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                          options[key]["funded"]["n"]))
    known = nominated.loc[(nominated.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = past.loc[(past.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    fit_note = RAW.SCORE.fit_receipt(known, cutoff)
    if fit_note != original["prior_fit"]:
        raise ValueError("Breadth must be added to the same earlier nominated contracts and exact outcomes")
    frozen = fit(known)
    results, compact = {}, {}
    for calendar, fresh in held.groupby("calendar"):
        offered = RAW.price_targets(RAW.lag.nominate(RAW.lag.admission.snapshot(origin, fresh)))
        scored = compare_models(frozen, offered)
        results[calendar] = audit(scored)
        groups = compact[calendar] = {}
        for state, options in results[calendar].items():
            paid = options[f"{MODEL}/{TARGET:.3f}"]["funded"]
            expected = original["by_calendar"][calendar][state][MODEL]["paid"]
            if any(not np.isclose(paid[key], expected[key], atol=1.e-9, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The no-breadth comparator must reproduce its historical exact funded outcomes")
            groups[state] = {key: {**{field: value["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                  "direction_correct": value["gross_price_direction"]["correct"],
                                  **{field: value[field] for field in ("same_count_pooled_net_delta_pct_points",
                                                                     "same_count_pooled_losses_avoided", "passes")}}
                             for key, value in options.items() if key.endswith("/0.550") or key == rules.get(state)}
        print(calendar, groups["all"], flush=True)
    confirmed = [state for state, key in rules.items() if all(group[state][key]["passes"] for group in results.values())]
    report = {**{key: source[key] for key in ("revision", "expanded_revision", *REF.COST)},
              "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "scope": "Train four-hour price direction on pre-2026 funded clocks. Exclude the candidate from the closed USD-M breadth. "
                       "Retain its original contract, cost model, execution clocks and paid outcomes.",
              "fit": fit_note, "folds": folds, "rules_from_2025": rules, "prior": prior, "by_calendar": results,
              "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": confirmed}
    write_json(OUT, report)
    return frozen, rules


def additional_report(book, original, named, fitted, sources, rules):
    reference = original.set_index(REF.KEYS).sort_index()
    estimate = named.set_index(REF.KEYS).sort_index()
    anchor = forecast(fitted, estimate, MODEL)
    fields = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
    if (not anchor.index.equals(reference.index) or not anchor.verdict.eq(reference.verdict).all()
            or not np.allclose(anchor[fields], reference[fields], atol=1.e-9, rtol=0.)):
        raise ValueError("Independent breadth predictions must first reproduce the original closed price and contract scores")
    for method in VARIANTS:
        current = forecast(fitted, estimate, method)
        reference[f"{method}_verdict"] = current.verdict
        reference[f"{method}_probability"] = current.probability
    plan = STUDY.settlement.records(reference.reset_index().sort_values("signal_at"),
        [*REF.FIELDS, *(f"{method}_{field}" for method in VARIANTS for field in ("verdict", "probability"))])
    result = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)},
              "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "earlier_rules": rules, "variants": VARIANTS,
              "scope": "Compare both frozen ex-contract price heads at the independent reserved clocks. Funding and entry geometry are unchanged."}
    write_json(REPLAY, result)
    return result


def run():
    expanded, baseline, registered = REF.registered_models()
    original_bytes, replay_bytes = RAW.OUT.read_bytes(), REF.OUT.read_bytes()
    original, book = json.loads(original_bytes), json.loads(replay_bytes)
    if book["status"] != "settled" or original["prior_fit"] != registered["metadata"]["training"]:
        raise ValueError("Use the registered earlier price baseline and the separately settled calendar")
    clocks, original_scores = REF.verified_plan(book, registered, baseline)
    reference_sources = {"reference_quotes_sha256": sha256(replay_bytes).hexdigest()}
    if not REPLAY.is_file():
        source, hashes, _, past, held = RAW.lag.admission.archive.priced_books()
        if any(original["sources"].get(key) != value for key, value in hashes.items()):
            raise ValueError("The exact training and historical hold-out archives cannot change for this comparison")
        market = closed_market(past, held, clocks)
        breadth = breadth_context(market)
        early, later = (attach(part, breadth) for part in (past, held))
        frozen, rules = historical(source, {**hashes, "raw_price_report_sha256": sha256(original_bytes).hexdigest()}, early, later, original)
        reserved = market.loc[market.signal_at.isin(clocks.signal_at)]
        both = REF.leaders_from_features(reserved, expanded, baseline)
        named = attach(RAW.lag.nominate(both), breadth)
        sources = {**reference_sources, "earlier_breadth_report_sha256": sha256(OUT.read_bytes()).hexdigest()}
        report = additional_report(book, original_scores, named, frozen, sources, rules)
    else:
        report = json.loads(REPLAY.read_bytes())
        sources = {**reference_sources, "earlier_breadth_report_sha256": sha256(OUT.read_bytes()).hexdigest()}
    recovered = independent.verified_plan(report, original_scores, sources)
    if report["status"] != "settled":
        independent.settle(report, recovered, book, output=REPLAY, receipts=RECEIPTS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
