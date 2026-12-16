"""Test whether closed returns of large Binance contracts improve physical four-hour direction."""

from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direction_confidence as confidence
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


STUDY, REF, BASE = confidence.STUDY, confidence.REF, confidence.BASE
REPLAY, ARCHIVE = confidence.replay, confidence.ARCHIVE
OUTPUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_major_market_direction")
MAJORS = ("ETH", "SOL", "BNB")
MARKET_METHODS = ("btc_context", "major_coin_context", "major_coin_timing")
BASELINE = MARKET_METHODS[0]
DISAGREEMENT_MARGINS = (.05, .10)
HOUR = pd.Timedelta(hours=1)
LOCAL_FIELDS = ("r4", "relative4", "sd24", "log_turnover")
CONTEXT_FIELDS = ("btc_last_hour", "btc_four_hours", "major_excess_last_hour", "major_excess_four_hours", "major_breadth",
                  "early_excess", "late_vs_early_excess", "opposing_impulses")


def reference_moves(path):
    bars = BASE.cross.dense.market.bars(path)
    closed = bars.close.reindex(pd.date_range(bars.index[0], bars.index[-1], freq=HOUR))
    hourly = 100. * np.log(closed.where(closed.gt(0.))).diff()
    # Fix the return scale before the newest four-hour measurement window.
    scale = hourly.rolling(72, min_periods=60).std().shift(4).clip(lower=.12)
    features = pd.DataFrame({"last_hour": hourly / scale,
                            "four_hours": hourly.rolling(4).sum() / (2. * scale),
                            "prior_three_hours": hourly.shift().rolling(3).mean() / scale})
    return features.shift(freq=HOUR)


def major_context(rows, references):
    if any(not frame.index.is_unique for frame in references.values()):
        raise ValueError("Market reference bars need one closed observation per hour")
    btc, *aligned = (references[ticker].reindex(rows.signal_at).set_axis(rows.index) for ticker in ("BTC", *MAJORS))
    options = np.column_stack([rows.ticker.ne(ticker) for ticker in MAJORS])
    denominator = options.sum(axis=1)

    def average(field, *, direction=False):
        matrix = np.column_stack([peer[field] for peer in aligned])
        if direction:
            matrix = np.sign(matrix)
        return np.where(options, matrix, 0.).sum(axis=1) / denominator

    recent = average("last_hour") - btc.last_hour
    early = average("prior_three_hours") - btc.prior_three_hours
    return rows.assign(btc_last_hour=btc.last_hour, btc_four_hours=btc.four_hours,
                       major_excess_last_hour=recent, major_excess_four_hours=average("four_hours") - btc.four_hours,
                       major_breadth=average("four_hours", direction=True), early_excess=early,
                       late_vs_early_excess=recent - early, opposing_impulses=np.tanh(early) * np.tanh(btc.last_hour))


def calibrated_inputs(rows, references):
    identities = rows[[*REF.CLOCK, "contract", "ticker"]].drop_duplicates(REF.KEYS)
    feature_rows = STUDY.FRESH.score_features(identities, identities.iloc[:0][REF.CLOCK], since=rows.signal_at.min())
    inputs = feature_rows.set_index(REF.KEYS)[list(LOCAL_FIELDS)]
    original = rows.drop(columns=list(LOCAL_FIELDS), errors="ignore").join(inputs, on=REF.KEYS, validate="many_to_one")
    return major_context(original, references)


def direction_design(rows, method):
    direction = confidence.direction_design(rows, "learned_slope")
    local = np.column_stack([np.tanh(rows.r4 / 4.), np.tanh(rows.relative4 / 4.), np.tanh(rows.sd24 / 2.), np.tanh(rows.log_turnover)])
    btc = np.tanh(rows[["btc_last_hour", "btc_four_hours"]].to_numpy() / 2.)
    design = np.column_stack([direction, local, btc])
    if method != BASELINE:
        market = np.tanh(rows[["major_excess_last_hour", "major_excess_four_hours"]].to_numpy() / 2.)
        design = np.column_stack([design, market, rows.major_breadth])
    if method == MARKET_METHODS[2]:
        timing = np.tanh(rows[["early_excess", "late_vs_early_excess"]].to_numpy() / 2.)
        design = np.column_stack([design, timing, rows.opposing_impulses])
    return design


def fit(rows):
    nonflat = rows.loc[rows.price_sign.ne(0.)]
    direction = {name: BASE.regularized_adjustment(nonflat, nonflat.price_sign.gt(0.), "original_up_nonflat", True,
                 design_matrix=lambda subset, _: direction_design(subset, name)) for name in MARKET_METHODS}
    return direction, confidence.fit_costs(nonflat)


def rate(rows, fitted):
    scores = confidence.rate(rows, fitted, price_design=direction_design)
    for view in scores.values():
        strength = view.price_up_probability - view.price_down_probability
        if (not view.verdict.eq(np.where(strength.ge(0.), "LONG", "SHORT")).all()
                or not view.probability.le(view[["price_up_probability", "price_down_probability"]].max(axis=1) + 1.e-10).all()):
            raise ValueError("Every funded score must support the selected physical direction on its original contract")
    return scores


def compare(rows, forecasts):
    baseline = forecasts[BASELINE].loc[rows.index]
    metrics = {name: confidence.summarize(table.loc[rows.index], baseline, rows, baseline_name="btc")
               for name, table in forecasts.items()}
    anchors = REPLAY.entries(rows)
    before = baseline.loc[anchors.index]
    for name, row in metrics.items():
        recorded = row["matched_at_55_vs_btc"]
        candidate = forecasts[name].loc[rows.index]
        recorded["passes"] = bool(recorded["passes"] and recorded["price_hit_difference"] >= 0)
        old = row["same_registered_entries"]
        on_same = candidate.loc[anchors.index]
        flipped = on_same.verdict.ne(before.verdict)
        old["price_hits_using_btc"] = int(before.direction_hit.sum())
        old["paid_using_btc"] = observed_target(before.net_pct)
        old["different_sides_vs_btc"] = {"positions": int(flipped.sum()),
            "fixed_right_trial_wrong": int((flipped & before.direction_hit & ~on_same.direction_hit).sum()),
            "fixed_wrong_trial_right": int((flipped & ~before.direction_hit & on_same.direction_hit).sum()),
            "funded_comparison": REPLAY.outcome(before.loc[flipped], on_same.loc[flipped])}
    return metrics


def training_and_forecasts(known, held):
    walked, fit_timing = [], []
    availability = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    windows = [(when, rows) for when, rows in known.groupby("block_start", sort=True) if when.month >= 4]
    with threadpool_limits(limits=2):
        for cutoff, offered in [*windows, (REF.START, held)]:
            usable = known.loc[availability.lt(cutoff)]
            if usable.empty or not offered.signal_at.ge(cutoff).all():
                raise ValueError("Every held-out forecast must use only outcomes settled before its fit cutoff")
            fit_timing.append({"fit_before_kst": cutoff.isoformat(), "latest_receipt_kst": availability.loc[usable.index].max().isoformat(),
                               "training_contracts": len(usable), "scored_contracts": len(offered)})
            walked.append(rate(offered, fit(usable)))
    return walked[-1], {name: pd.concat([fold[name] for fold in walked]).sort_index() for name in walked[-1]}, fit_timing


def veto_frames(forecasts):
    registered, btc, majors = (forecasts[name] for name in ("registered", BASELINE, MARKET_METHODS[2]))
    long = registered.verdict.eq("LONG")
    major_strength = (majors.price_up_probability - majors.price_down_probability).where(long, majors.price_down_probability - majors.price_up_probability)
    btc_agrees = btc.verdict.eq(majors.verdict)
    gates = {}
    for margin in DISAGREEMENT_MARGINS:
        major_opposes = major_strength.le(-margin)
        for label, veto in (("majors", major_opposes), ("btc_and_majors", major_opposes & btc_agrees)):
            gates[f"{label}/{margin:.2f}"] = registered.assign(probability=registered.probability.where(~veto, 0.), veto=veto)
    return gates


def veto_outcome(registered, gated):
    before, after = REPLAY.matched_entries(registered, gated, strata=REPLAY.GROUPS)
    original, selected = (REPLAY.entries(rows) for rows in (registered, gated))
    paid = REPLAY.robust_comparison(before, after)
    hits = int(after.direction_hit.sum() - before.direction_hit.sum())
    return {"raw_at_55": observed_target(original.net_pct), "gated_at_55": observed_target(selected.net_pct),
            "raw_entries_vetoed": int(gated.loc[original.index, "veto"].sum()),
            "same_count_at_55": {**paid, "price_hit_difference": hits, "passes": bool(paid["passes"] and hits >= 0)}}


def validate_veto(forecasts, historical):
    prior = historical["registered"].loc[lambda rows: rows.signal_at.lt(REF.START)]
    known = {name: rows.loc[prior.index] for name, rows in veto_frames(historical).items()}
    rules = {}
    for (regime, side), rows in prior.groupby(["market_regime", "verdict"]):
        choices = []
        for name, candidate in known.items():
            comparison = veto_outcome(rows, candidate.loc[rows.index])["same_count_at_55"]
            if comparison["passes"]:
                min_gain = min(month["net_delta_pct_points"] for month in comparison["omit_each_month"].values())
                choices.append((min_gain, comparison["trial"]["n"], name))
        if choices:
            rules[f"{regime}/{side}"] = max(choices)[2]
    control = forecasts["registered"]
    variants = veto_frames(forecasts)
    policy = control.assign(veto=False)
    for (regime, side), rows in control.groupby(["market_regime", "verdict"]):
        name = rules.get(f"{regime}/{side}")
        if name:
            policy.loc[rows.index, ["probability", "veto"]] = variants[name].loc[rows.index, ["probability", "veto"]]
    scopes = {"all": control, **dict(tuple(control.groupby("cohort"))),
              **{f"{regime}/{side}": rows for (regime, side), rows in control.groupby(["market_regime", "verdict"])}}
    tests = {name: {gate: veto_outcome(rows, view.loc[rows.index]) for gate, view in {**variants, "prior_rules": policy}.items()}
             for name, rows in scopes.items()}
    return {"cuts_frozen_before_2026": rules, "independent": tests}


def main():
    known, sources = confidence.training_book()
    held, terms, _ = REPLAY.source_rows()
    held = held.loc[held.signal_at.ge(REF.START)].copy()
    if known.duplicated(REF.KEYS).any() or held.duplicated(REF.KEYS).any() or set(held.signal_at.dt.year) != {2026}:
        raise ValueError("Training and held-out prices must use the original distinct contract clocks")
    path = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    files = {name: path / f"binance_{name}_1h.csv" for name in ("BTC", *MAJORS)}
    official = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    sources.update({item.name: sha256(item.read_bytes()).hexdigest() for item in [*files.values(), *official]})
    references = {name: reference_moves(item) for name, item in files.items()}
    offered = pd.concat([known, held], ignore_index=True)
    offered["validation_calendar"] = np.where(offered.signal_at.lt(REF.START), "training_2025", offered.cohort)
    candidates = calibrated_inputs(offered, references)
    finite = np.isfinite(candidates[[*LOCAL_FIELDS, *CONTEXT_FIELDS]]).all(axis=1)
    coverage = {name: {"nominated": len(rows), "with_closed_inputs": int(finite.loc[rows.index].sum())}
                for name, rows in candidates.groupby("validation_calendar")}
    verified = candidates.loc[finite]
    prior = verified.loc[verified.signal_at.lt(REF.START)]
    validation = verified.loc[verified.signal_at.ge(REF.START)]
    if set(validation.cohort) != set(held.cohort):
        raise ValueError("Closed market inputs must support every originally reserved 2026 calendar")
    forecasts, chronological, fits = training_and_forecasts(prior, validation)
    slices = {"all": validation, **dict(tuple(validation.groupby("cohort")))}
    slices.update({f"regime/{state}": validation.loc[validation.market_regime.eq(state)] for state in confidence.REGIMES})
    slices.update({f"regime/{state}/{side}": validation.loc[validation.market_regime.eq(state) & validation.verdict.eq(side)]
                   for state in confidence.REGIMES for side in ("LONG", "SHORT")})
    outcomes = {key: compare(rows, forecasts) for key, rows in slices.items()}
    by_calendar_regime = {state: {calendar: compare(rows, forecasts) for calendar, rows in group.groupby("cohort")}
                          for state, group in validation.groupby("market_regime")}
    repeated = {name: [state for state, calendars in by_calendar_regime.items() if len(calendars) >= 2
                      and all(table[name]["matched_at_55_vs_btc"]["passes"] for table in calendars.values())]
                for name in MARKET_METHODS[1:]}
    fixed = chronological[BASELINE]
    historical = {name: rows.assign(cohort=np.where(rows.signal_at.lt(REF.START), "prior_2025_walk", "held_2026"))
                  for name, rows in chronological.items()}
    gates = ARCHIVE.observe({name: REPLAY.admission_frames(fixed if name in MARKET_METHODS else historical["registered"], rows)
                            for name, rows in {**historical, **veto_frames(historical)}.items() if name != "registered"},
                           "held_2026", cross_calendar=False)
    fields = [*REF.KEYS, *LOCAL_FIELDS, *CONTEXT_FIELDS]
    digest = STUDY.proof_hash(BASE.cross.RECORD(verified, fields))
    proof = {"coverage": coverage, "fit_timing": fits, "closed_candidate_inputs_sha256": digest,
             "independent": outcomes, "by_calendar_and_regime": by_calendar_regime,
             "passes_across_2026_calendars": repeated, "registered_direction_veto": validate_veto(forecasts, chronological),
             "adaptive_six_hours": gates}
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": sources, "major_contracts": list(MAJORS), "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Use the same Binance contract and exact paid 240-minute close for every forecast. Compare an earlier-trained BTC "
                 "and own-coin baseline with closed ETH, SOL and BNB moves relative to BTC. Exclude the nominated asset from the major-coin "
                 "basket. Compare the most recent hour with the preceding three at a scale fixed before that window. Change only the physical "
                 "direction head, preserving the exact cost model and both fitted conditional cost heads. Freeze the held-out model before 2026, "
                 "match 55-point position counts by month, regime and side, and replay six-hour thresholds from earlier settled trades. "
                 "Separately preserve the registered score and side and veto large direction conflicts. A regime and side may use a frozen veto "
                 "at 55 only if its prior out-of-time matched outcomes pass the existing cost and omission checks."})
    print("Coverage", coverage, flush=True)
    for name, row in outcomes["all"].items():
        same = row["same_registered_entries"]
        print(name, row["actual_direction_hits"], row["nominees"], same["trial"]["wins"], same["trial"]["mean_net_pct"],
              row["admitted_at_55"]["n"], row["admitted_at_55"]["wins"], flush=True)
    print("Six-hour entries", gates["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
