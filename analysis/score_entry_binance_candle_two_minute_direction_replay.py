"""Check whether early closed minute prices and flow improve fixed four-hour paper scores."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_severity_direction_replay as severity
from score_entry_binance_candle_funding_taker_response import MARKET, MINUTE
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


ARCHIVE = severity.archive
REF, STUDY, cross = ARCHIVE.REF, ARCHIVE.STUDY, ARCHIVE.cross
OUT = severity.OUT.with_stem("score_entry_binance_candle_two_minute_direction_replay")
MINUTES = 2
FEATURES = ("asset_move", "market_move", "asset_flow", "market_flow")
CONTROL = "hourly_move_size"
METHODS = ("first_two_minute_prices", "first_two_minute_prices_and_flow")
STRENGTH_FILTER = "require_minute_strength_confirmation"


def supplement(rows, terms):
    history = ARCHIVE.rank.BASE.history
    annual_bytes = history.OUT.read_bytes()
    range_file = OUT.with_name("score_entry_binance_candle_range_short_transfer.json")
    range_bytes = range_file.read_bytes()
    annual, range_short = map(json.loads, (annual_bytes, range_bytes))
    if (annual["status"] != "settled" or range_short["status"] != "historical_validation"
            or any(report["funding_coverage"]["missing_exact"] for report in (annual, range_short))
            or any(report[key] != value for report in (annual, range_short) for key, value in terms.items())
            or range_short["sources"]["cross_section_2025_exact_sha256"] != sha256(annual_bytes).hexdigest()
            or STUDY.proof_hash(range_short["plan_2025"]) != range_short["seal_sha256"]):
        raise ValueError("The supplemental year needs the published full 55-point receipts and the original range short sample")
    offers = pd.concat([*(group.loc[group.probability.ge(TARGET)] for group in history.check_plan(annual).values()),
                       REF.PARSE(pd.DataFrame(range_short["plan_2025"]))], ignore_index=True).drop_duplicates(REF.KEYS)
    new_keys = ~pd.MultiIndex.from_frame(offers[REF.KEYS]).isin(pd.MultiIndex.from_frame(rows[REF.KEYS]))
    new = offers.loc[new_keys]
    archives = ARCHIVE.rank.source_reports()[0]
    extra = []
    for path in (ARCHIVE.rank.OUT, ARCHIVE.extension.OUT, ARCHIVE.rank.nomination.receipts.OUT):
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != range_short["sources"][path.name]:
            raise ValueError("A reused supplemental minute receipt changed after verification")
        extra.append(json.loads(blob))
    known = ARCHIVE.rank.nomination.receipts.distinct_receipts(*archives, *extra, annual, range_short)
    exact = cross.depth.leaders.receipt_rows(known)
    paid = ARCHIVE.rank.nomination.settle_choices(new, exact)
    if (not (paid.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all()
            or paid[["price_sign", "long_net_pct", "short_net_pct", "long_funding_pct"]].isna().any(axis=None)):
        raise ValueError("Every supplemental quote must have both exact net outcomes and settle before 2026")
    features = STUDY.FRESH.score_features(paid, paid.iloc[:0][REF.CLOCK], since=cross.VALIDATION)
    columns = list(ARCHIVE.rank.BASE.TECHNICAL)
    recovered = paid.merge(features[[*REF.KEYS, *columns]], on=REF.KEYS, how="left", validate="one_to_one")
    measured = recovered.loc[np.isfinite(recovered[columns]).all(axis=1)]
    union = pd.concat([rows.assign(training_extension=False), severity.label_moves(measured, terms).assign(training_extension=True)], ignore_index=True)
    windows = union[["timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any() or union.duplicated(REF.KEYS).any():
        raise ValueError("The expanded year must use distinct contract receipts and separate four-hour market clocks")
    proof = {"additional_exact_positions": len(paid), "additional_positions_with_closed_inputs": len(measured),
             "expanded_year_positions": int(union.signal_at.lt(REF.START).sum()),
             "sources": {"exact_2025_sha256": sha256(annual_bytes).hexdigest(), "range_short_sha256": sha256(range_bytes).hexdigest()}}
    return union, proof


def measure(tape, signal):
    bars = tape.reindex(pd.date_range(signal, periods=MINUTES, freq="min"))
    quotes = bars.quote_volume.to_numpy()
    taker = bars.taker_buy_quote.to_numpy()
    price = [bars.open.iat[0], bars.close.iat[-1]]
    if (not np.isfinite([*price, *quotes, *taker]).all() or min(price) <= 0. or min(quotes) <= 0.
            or (taker < 0.).any() or (taker > quotes * (1. + 1.e-7) + 1.e-6).any()):
        return None
    return 100. * (price[-1] / price[0] - 1.), 2. * float(np.clip(taker.sum() / quotes.sum(), 0., 1.)) - 1.


def minute_inputs(rows, observed):
    assets = rows[["contract", "signal_at"]]
    market = rows[["signal_at"]].assign(contract=MARKET)
    union = pd.concat([assets, market]).drop_duplicates()
    days = (union.signal_at - MINUTE.KST).dt.strftime("%Y-%m-%d")
    endings = (union.signal_at + pd.Timedelta(minutes=MINUTES - 1) - MINUTE.KST).dt.strftime("%Y-%m-%d")
    if not days.equals(endings) or not rows.timestamp.gt(rows.signal_at + pd.Timedelta(minutes=MINUTES)).all():
        raise ValueError("The first two traded minutes must fully close before the modeled entry")
    tasks = union.groupby(["contract", days]).signal_at.agg(list).to_dict()

    def scan(task):
        key, signals = task
        _, tape, error, source = MINUTE.acquire_day(key, flow=True, observed=observed)
        values = []
        if tape is not None:
            for signal in signals:
                measured = measure(tape, signal)
                if measured is not None:
                    values.append((key[0], signal, *measured))
        return values, key, error, source

    values, failures, sources = [], [], Counter()
    print("Checking two early minutes across", len(tasks), "USD-M symbol-days", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for block, key, error, source in pool.map(scan, tasks.items()):
            values.extend(block)
            if error:
                failures.append({"contract": key[0], "utc_day": key[1], "error": error})
            else:
                sources[source] += 1
    tape = pd.DataFrame(values, columns=["contract", "signal_at", "move", "flow"]).set_index(["contract", "signal_at"])
    if not tape.index.is_unique:
        raise ValueError("Each contract and signal clock needs one closed-minute measurement")
    assets = tape.reindex(pd.MultiIndex.from_frame(rows[["contract", "signal_at"]])).set_axis(rows.index)
    btc = tape.reindex(pd.MultiIndex.from_arrays([[MARKET] * len(rows), rows.signal_at])).set_axis(rows.index)
    featured = rows.assign(asset_move=assets.move, market_move=btc.move, asset_flow=assets.flow, market_flow=btc.flow)
    covered = featured.loc[np.isfinite(featured[list(FEATURES)]).all(axis=1)]
    facts = {"required_symbol_days": len(tasks), "day_sources": dict(sources), "missing_days": failures,
             "by_cohort": {cohort: {"offered": len(group), "both_tapes_verified": int(group.index.isin(covered.index).sum())}
                           for cohort, group in rows.groupby("cohort")}}
    return covered, facts


def design(rows, method):
    delta = np.tanh((rows.asset_move - rows.market_move) / (.15 + .50 * rows.sd24))
    market = np.tanh(rows.market_move / .25)
    if method == METHODS[0]:
        return np.column_stack([delta, market])
    flow = .5 * (rows.asset_flow - rows.market_flow)
    shared = np.sign(delta) * np.minimum(delta.abs(), flow.abs())
    agrees = np.sign(delta) == np.sign(flow)
    return np.column_stack([delta, market, flow, shared.where(agrees, 0.), shared.where(~agrees, 0.)])


def forecast(earlier, offered, *, methods=METHODS, feature_design=design):
    fitted, _ = severity.fit_forecasts(earlier)
    anchor = severity.conditional_up(earlier, fitted)
    up = severity.conditional_up(offered, fitted)
    cost_model = (np.zeros_like(fitted["pooled"]), fitted["costs"])
    forecasts = {CONTROL: severity.paid.score(offered.assign(original_up_nonflat=up), cost_model, "hourly")}
    past = earlier.assign(hourly_probability=anchor).loc[earlier.price_sign.ne(0.)]
    for method in methods:
        beta = severity.paid.BASE.regularized_adjustment(past, past.price_sign.gt(0.), "hourly_probability", True,
                                                       design_matrix=lambda rows, _: feature_design(rows, method))
        adjusted = expit(logit(up.clip(1.e-4, 1. - 1.e-4)) + feature_design(offered, method) @ beta)
        forecasts[method] = severity.paid.score(offered.assign(original_up_nonflat=adjusted), cost_model, "hourly")
    return forecasts


def walk(rows, *, predictor=forecast):
    parts, evidence = {}, []
    eligible = rows.loc[rows.signal_at.ge(REF.START)]
    ready = rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for (cohort, month), offered in eligible.groupby(["cohort", "block_start"], sort=True):
        known = rows.loc[ready.lt(month) & rows.cohort.ne(cohort)]
        if known.empty or offered.signal_at.min() < month:
            raise ValueError("Use earlier settlements outside the evaluated cohort for every minute fit")
        for method, rated in predictor(known, offered).items():
            parts.setdefault(method, []).append(rated)
        evidence.append({"cohort": cohort, "frozen_at_kst": month.isoformat(), "fit_positions": len(known),
                         "latest_prior_settlement_kst": ready.loc[known.index].max().isoformat()})
    return {method: pd.concat(arms).sort_index() for method, arms in parts.items()}, evidence


def confirmation_filters(baseline, forecasts, *, methods=METHODS):
    price, flow = (forecasts[method] for method in methods)
    agrees = price.verdict.eq(baseline.verdict) & flow.verdict.eq(baseline.verdict)
    reference = baseline.signed_strength.abs()
    strengthens = agrees & price.signed_strength.abs().ge(reference) & flow.signed_strength.abs().ge(reference)
    return {name: baseline.assign(probability=baseline.probability.where(keep, -1.))
            for name, keep in (("require_minute_direction_agreement", agrees), (STRENGTH_FILTER, strengthens))}


def loss_attribution(rows):
    lost = rows.net_pct.le(0.)
    wrong = rows.price_sign.ne(0.) & ~rows.direction_hit
    return {"positions": len(rows), "net_wins": int((~lost).sum()), "actual_direction_hits": int(rows.direction_hit.sum()),
            "opposite_price_and_net_loss": int((wrong & lost).sum()), "right_direction_and_net_loss": int((rows.direction_hit & lost).sum()),
            "flat_and_net_loss": int((rows.price_sign.eq(0.) & lost).sum()), "opposite_price_but_net_win": int((wrong & ~lost).sum())}


def compare(fixed, alternative):
    if not fixed[REF.KEYS].equals(alternative[REF.KEYS]):
        raise ValueError("Compare the same sealed contract and minute fills in both directions")
    fixed_matched, trial_matched = severity.matched_entries(fixed, alternative, strata=severity.GROUPS)
    context = {"all": severity.robust_comparison(fixed_matched, trial_matched)}
    for state, side in alternative.groupby(["market_regime", "verdict"]).groups:
        scope = (rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)] for rows in (fixed_matched, trial_matched))
        context[f"{state}/{side}"] = severity.robust_comparison(*scope)
    paired = {cohort: {"fixed": severity.directions(fixed.loc[group.index]), "trial": severity.directions(group)}
              for cohort, group in alternative.groupby("cohort")}
    return {"direction_same_contract": {"fixed": severity.directions(fixed), "trial": severity.directions(alternative)},
            "direction_by_calendar": paired, "at_55_equal_month_regime_side_count": context,
            "available_scores": int(alternative.probability.ge(0.).sum()),
            "at_55_before_matching_loss_breakdown": {"fixed": loss_attribution(severity.entries(fixed)),
                                                     "trial": loss_attribution(severity.entries(alternative))}}


def expanded_transfer(covered, *, predictor=forecast, methods=METHODS):
    earlier = covered.loc[covered.signal_at.lt(REF.START)]
    held = covered.loc[covered.signal_at.ge(REF.START)]
    availability = earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    controls, filtered, training = [], [], []

    def score(known, offered, lock):
        last = availability.loc[known.index].max()
        if not last < lock <= offered.signal_at.min():
            raise ValueError("The added calibration year cannot use later settlements")
        estimates = predictor(known, offered)
        baseline = estimates.pop(CONTROL)
        trial = confirmation_filters(baseline, estimates, methods=methods)[STRENGTH_FILTER]
        training.append({"frozen_at_kst": lock.isoformat(), "latest_prior_settlement_kst": last.isoformat(),
                         "fit_contracts": len(known), "test_contracts": len(offered)})
        return baseline, trial

    for month, offered in earlier.groupby("block_start", sort=True):
        known = earlier.loc[availability.lt(month)]
        if min(known.price_sign.gt(0.).sum(), known.price_sign.lt(0.).sum()) < severity.MIN_CALIBRATION:
            continue
        baseline, filtered_rows = score(known, offered, month)
        controls.append(baseline)
        filtered.append(filtered_rows)
    if not controls:
        raise ValueError("The supplemental year does not provide enough prior direction labels")
    prior_fixed, prior_trial = (pd.concat(parts).sort_index() for parts in (controls, filtered))
    original_year = earlier.loc[~earlier.training_extension]
    original_fixed, original_trial = score(original_year, held, REF.START)
    later_fixed, later_trial = score(earlier, held, REF.START)
    fixed, trial = (pd.concat([before.assign(cohort="2025"), after.assign(cohort="2026")]).sort_index()
                    for before, after in ((prior_fixed, later_fixed), (prior_trial, later_trial)))
    causal = ARCHIVE.observe({STRENGTH_FILTER: severity.admission_frames(fixed, trial)}, "2026", cross_calendar=False)
    return {"training": training, "walk_2025": compare(prior_fixed, prior_trial),
            "original_prior_frozen_2026": compare(original_fixed, original_trial),
            "frozen_2026": compare(later_fixed, later_trial), "expanded_vs_original_prior": compare(original_trial, later_trial),
            "adaptive_2026": causal}


def main():
    rows, terms, hashes = severity.source_rows()
    rows, expanded = supplement(rows, terms)
    if (not rows.timestamp.eq(rows.signal_at + pd.Timedelta(minutes=terms["entry_delay_minutes"])).all()
            or not rows.complete_at.eq(rows.timestamp + pd.Timedelta(minutes=terms["hold_minutes"])).all()):
        raise ValueError("Reproduce the original entry and exit for every nominee")
    observed = kst_now()
    covered, coverage = minute_inputs(rows, observed)
    with threadpool_limits(limits=2):
        forecasts, evidence = walk(covered.loc[~covered.training_extension])
        transfer = expanded_transfer(covered)
    baseline = forecasts.pop(CONTROL)
    forecasts.update(confirmation_filters(baseline, forecasts))
    frames = {method: severity.admission_frames(baseline, rated) for method, rated in forecasts.items()}
    adaptive = {cohort: ARCHIVE.observe(frames, cohort, cross_calendar=False) for cohort in sorted(baseline.cohort.unique())}
    result = {"comparisons": {method: compare(baseline, rated) for method, rated in forecasts.items()},
              "training": evidence, "minute_coverage": coverage, "adaptive_six_hours": adaptive,
              "expanded_prior_year": {**expanded, **transfer},
              "prefill_input_sha256": STUDY.proof_hash(cross.RECORD(covered, [*REF.KEYS, *FEATURES]))}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": observed.isoformat(),
        "sources": {**hashes, "move_size_replay_sha256": sha256(severity.OUT.read_bytes()).hexdigest()},
        "evidence": result, "evidence_sha256": STUDY.proof_hash(result), "input_minutes": MINUTES,
        "scope": "Use only the first two completed minutes on the frozen nominee and BTC. Forecast at the same five-minute entry "
                 "and four-hour hold with unchanged fees, slippage and funding. Train outside the evaluated calendar and before each "
                 "month on already settled positions. Keep the hourly funded-cost model fixed and adjust price direction only. "
                 "Also test retaining the hourly score only when both minute forecasts agree with it or strengthen their direction. "
                 "Each fixed-55 comparison reserves one position per clock and matches counts by month, regime and predicted side. "
                 "The six-hour review selects only on prior exact settlements and requires a later confirmation. The strength filter "
                 "also compares the original and expanded exact 2025 fits at the same freeze time and on identical 2026 contracts."})
    for method, value in result["comparisons"].items():
        print(method, value["direction_same_contract"], value["at_55_before_matching_loss_breakdown"], flush=True)
    print("Six-hour paper admissions", {cohort: values["positions"]["paid"]["n"] for cohort, values in adaptive.items()}, flush=True)
    expanded_trial = transfer["frozen_2026"]["at_55_equal_month_regime_side_count"]["all"]
    print("Expanded 2025 fit", expanded["expanded_year_positions"], "matched 2026", expanded_trial["trial"],
          "admissions", transfer["adaptive_2026"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
