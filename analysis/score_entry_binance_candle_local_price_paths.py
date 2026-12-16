"""Test whether a contract's earlier four-hour price paths improve its next direction."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_direction_confidence as confidence
from score_entry_binance_candle_major_market_direction import validate_veto, veto_outcome
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, STUDY, REF = confidence.BASE, confidence.STUDY, confidence.REF
REPLAY, ARCHIVE = confidence.replay, confidence.ARCHIVE
OUTPUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_local_price_paths")
CONFIRMATION = OUTPUT.with_stem("score_entry_binance_candle_local_move_confirmation")
CANDLE = pd.Timedelta(hours=1)
SPAN, STEP, LOOKBACK = 4, 8, 42
SHRINKAGE = 24.
METHODS = ("closed_endpoints", "local_same_move", "local_same_path")
BASELINE = METHODS[0]
CORE = ("asset_move", "relative_move", "bitcoin_move", "asset_volatility")
ARCHIVE_FIELDS = ("past_sign_rate", "past_same_move_rate", "past_same_path_rate", "past_clocks", "same_move_clocks", "same_path_clocks")
STYLES = ("mixed", "persistent", "late_reversal", "concentrated")
SUPPORT_CUTS = (.45, .50, .55)


def realized_hours(source):
    bars = BASE.cross.dense.market.bars(source).asfreq("h")
    closes = bars.close.where(bars.close.gt(0.) & bars.volume.gt(0.))
    # Binance timestamps mark the open of an hour. Its close is usable one hour later.
    return (100. * np.log(closes).diff()).shift(freq=CANDLE)


def paths(asset, btc, *, is_btc=False):
    market = btc.reindex(asset.index)
    relative = asset if is_btc else asset - market
    move = relative.rolling(SPAN).sum()
    excursion = relative.abs().rolling(SPAN).sum()
    excursion = excursion.where(excursion.gt(1.e-10))
    share = relative.abs().rolling(SPAN).max().div(excursion)
    efficiency = move.abs().div(excursion)
    last_fraction = relative.abs().div(excursion)
    late_turn = (relative * (move - relative)).lt(0.) & last_fraction.ge(.30)
    persistent = efficiency.ge(.65) & (move * relative).gt(0.)
    shape = pd.Series(np.select([late_turn, share.ge(.65), persistent], [2, 3, 1], default=0), index=asset.index)
    absolute = asset.rolling(SPAN).sum()
    future = absolute.shift(-SPAN)
    known = (future.abs().gt(1.e-10) & future.notna())
    return pd.DataFrame({"asset_move": absolute, "relative_move": move, "bitcoin_move": market.rolling(SPAN).sum(),
                         "asset_volatility": asset.rolling(24, min_periods=18).std(),
                         "move_sign": np.sign(move).where(move.abs().gt(1.e-10), 0.).where(move.notna()),
                         "path_style": shape.where(move.notna()), "future_rises": future.gt(0.).where(known)})


def past_probabilities(tape, signal):
    current = tape.loc[signal]
    # Anchor each eight-hour pair to this clock, and leave the newest full input
    # window outside the previous input/outcome pairs.
    slots = pd.date_range(end=signal - STEP * CANDLE, periods=24 * LOOKBACK // STEP, freq=STEP * CANDLE)
    past = tape.reindex(slots).dropna(subset=["move_sign", "path_style", "future_rises"])
    signs = past.loc[past.move_sign.eq(current.move_sign)]
    same = signs.loc[signs.path_style.eq(current.path_style)]
    base = (float(past.future_rises.sum()) + 1.) / (len(past) + 2.)
    by_move = (float(signs.future_rises.sum()) + SHRINKAGE * base) / (len(signs) + SHRINKAGE)
    by_path = (float(same.future_rises.sum()) + SHRINKAGE * by_move) / (len(same) + SHRINKAGE)
    return base, by_move, by_path, len(past), len(signs), len(same)


def attach_prices(rows, directory):
    btc = realized_hours(directory / "binance_BTC_1h.csv")
    records = []
    for ticker, group in rows.groupby("ticker", sort=True):
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            continue
        tape = paths(btc if ticker == "BTC" else realized_hours(path), btc, is_btc=ticker == "BTC")
        values = tape.reindex(group.signal_at).set_axis(group.index)
        complete = values[[*CORE, "path_style"]].notna().all(axis=1)
        for index in values.index[complete]:
            context = values.loc[index, [*CORE, "path_style"]].to_list()
            records.append((index, *context, *past_probabilities(tape, group.at[index, "signal_at"])))
    features = pd.DataFrame.from_records(records, columns=["row", *CORE, "path_style", *ARCHIVE_FIELDS]).set_index("row")
    return rows.join(features, validate="one_to_one")


def design(rows, method):
    standard = confidence.direction_design(rows, "learned_slope")
    moves = np.tanh(rows[["asset_move", "relative_move", "bitcoin_move", "asset_volatility"]].to_numpy() / [4., 4., 4., 2.])
    endpoints = np.column_stack([standard, moves])
    if method == BASELINE:
        return endpoints
    local_trend = 3. * (rows.past_sign_rate - .5)
    move_effect = 6. * (rows.past_same_move_rate - rows.past_sign_rate)
    shared = np.column_stack([endpoints, local_trend, move_effect])
    if method == METHODS[1]:
        return shared
    path_effect = 8. * (rows.past_same_path_rate - rows.past_same_move_rate)
    segment = rows.path_style.eq(2)  # The most recent closed hour retraced the preceding move.
    return np.column_stack([shared, path_effect, path_effect * segment])


def predict(known, offered):
    nonflat = known.loc[known.price_sign.ne(0.)]
    direction = {name: BASE.regularized_adjustment(nonflat, nonflat.price_sign.gt(0.), "original_up_nonflat", True,
                 design_matrix=lambda rows, _: design(rows, name)) for name in METHODS}
    panels = confidence.rate(offered, (direction, confidence.fit_costs(nonflat)), price_design=design)
    for scored in panels.values():
        strength = scored.price_up_probability - scored.price_down_probability
        if not scored.verdict.eq(np.where(strength.ge(0.), "LONG", "SHORT")).all():
            raise ValueError("Price direction and published strength must use the same probability forecast")
    return panels


def summarize(offered, panels):
    reference = panels[BASELINE].loc[offered.index]
    raw_entries = REPLAY.entries(offered)
    fixed = reference.loc[raw_entries.index]
    measurements = {}
    for name, forecast in panels.items():
        scored = forecast.loc[offered.index]
        evidence = confidence.summarize(scored, reference, offered, baseline_name="closed_endpoints")
        equal = evidence["matched_at_55_vs_closed_endpoints"]
        equal["passes"] = bool(equal["passes"] and equal["price_hit_difference"] >= 0)
        on_same = scored.loc[raw_entries.index]
        evidence["closed_endpoint_result_on_original_entries"] = observed_target(fixed.net_pct)
        evidence["changed_side_from_closed_endpoints_on_original_entries"] = int(on_same.verdict.ne(fixed.verdict).sum())
        measurements[name] = evidence
    return measurements


def local_veto_frames(panels):
    registered = panels["registered"]
    long = registered.verdict.eq("LONG")
    variants = {}
    for name, field, coverage in (("same_move", "past_same_move_rate", "same_move_clocks"),
                                  ("same_path", "past_same_path_rate", "same_path_clocks")):
        support = registered[field].where(long, 1. - registered[field])
        for cut in SUPPORT_CUTS:
            veto = registered[coverage].gt(0) & support.lt(cut)
            variants[f"{name}/{cut:.2f}"] = registered.assign(probability=registered.probability.where(~veto, 0.), veto=veto)
    path_sets = {"exclude_persistent": ("persistent",), "exclude_concentrated": ("concentrated",),
                 "exclude_late_reversal": ("late_reversal",), "exclude_persistent_and_concentrated": ("persistent", "concentrated"),
                 "persistent_only": ("mixed", "late_reversal", "concentrated")}
    for name, rejected in path_sets.items():
        veto = registered.path_style.isin([STYLES.index(style) for style in rejected])
        variants[name] = registered.assign(probability=registered.probability.where(~veto, 0.), veto=veto)
    return variants


def main():
    known, sources = confidence.training_book()
    held, terms, _ = REPLAY.source_rows()
    held = held.loc[held.signal_at.ge(REF.START)].copy()
    if set(held.signal_at.dt.year) != {2026} or held.duplicated(REF.KEYS).any() or known.duplicated(REF.KEYS).any():
        raise ValueError("Use the distinct archived 2025 fit and 2026 candidate forecasts")
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    offered = pd.concat([known, held], ignore_index=True)
    measured = attach_prices(offered, directory)
    observed = measured.dropna(subset=[*CORE, "path_style"]).copy()
    earlier = observed.loc[observed.signal_at.lt(REF.START)]
    validation = observed.loc[observed.signal_at.ge(REF.START)]
    if set(validation.cohort) != set(held.cohort):
        raise ValueError("Every original 2026 evaluation calendar needs closed price paths")
    forecasts, chronological, fits = confidence.walk_2025_fit(earlier, validation, predict)
    scope = {"all": validation, **dict(tuple(validation.groupby("cohort")))}
    scope.update({f"regime/{state}": validation.loc[validation.market_regime.eq(state)] for state in confidence.REGIMES})
    scope.update({f"path/{name}": validation.loc[validation.path_style.eq(code)] for code, name in enumerate(STYLES)})
    results = {name: summarize(rows, forecasts) for name, rows in scope.items()}
    state_books = {state: {name: summarize(rows, forecasts) for name, rows in group.groupby("cohort")}
                   for state, group in validation.groupby("market_regime")}
    recurring = {name: [state for state, books in state_books.items() if len(books) >= 2
                        and all(item[name]["matched_at_55_vs_closed_endpoints"]["passes"] for item in books.values())]
                 for name in METHODS[1:]}
    coverage = {key: {"nominated": len(rows), "valid_closed_paths": int(rows.index.isin(observed.index).sum()),
                      "with_local_path_neighbors": int(rows.same_path_clocks.gt(0.).sum())}
                for key, rows in measured.groupby("cohort")}
    context = chronological[BASELINE]
    views = {**chronological, **local_veto_frames(chronological)}
    frames = {name: REPLAY.admission_frames(context if name in METHODS else chronological["registered"], table.assign(
                cohort=np.where(table.signal_at.lt(REF.START), "prior_2025_walk", "held_2026")))
              for name, table in views.items() if name != "registered"}
    inputs = BASE.cross.RECORD(observed, [*REF.KEYS, *CORE, "path_style", *ARCHIVE_FIELDS])
    evidence = {"coverage": coverage, "fit_timing": fits, "path_inputs_sha256": STUDY.proof_hash(inputs), "independent": results,
                "by_calendar_and_regime": state_books, "passes_across_2026_calendars": recurring,
                "registered_direction_veto": validate_veto(forecasts, chronological, build_vetoes=local_veto_frames),
                "adaptive_six_hours": ARCHIVE.observe(frames, "held_2026", cross_calendar=False)}
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT, directory / "binance_BTC_1h.csv")
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **{file.name: sha256(file.read_bytes()).hexdigest() for file in refs}},
        "lookback_days": LOOKBACK, "nonoverlapping_reference_hours": STEP,
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Compare the same archived Binance contracts and 240-minute entries after actual funding and the original costs. For each signal, "
            "retrieve only that asset's earlier eight-hour input/outcome pairs within six weeks. A trained direction head may use the earlier odds "
            "of a positive raw four-hour move given the same prior return direction, then additionally the same persistent, concentrated, late-reversal, "
            "or mixed path. Local odds shrink to larger samples and use closed hourly prices only. Both cost heads are identical across models. "
            "Freeze the 2026 holdout models before 2026 and compare equal monthly, state and side counts and six-hour reviews. A separate veto "
            "keeps the registered score and direction while comparing local probability cuts and exclusions of preclassified price paths. "
            "Use only earlier out-of-time results to freeze a veto for each context.")})
    print("Coverage", coverage, flush=True)
    for name, result in results["all"].items():
        same = result["same_registered_entries"]["trial"]
        selected = result["admitted_at_55"]
        print(name, result["actual_direction_hits"], result["nominees"], "on original clocks", same["wins"], same["mean_net_pct"],
              "at 55", selected["n"], selected["wins"], flush=True)


def confirm_same_move():
    """Apply the already measured 55% local cut to a separate paid vintage archive."""
    import score_entry_binance_candle_vintage_rank_transfer as vintage

    previous = OUTPUT.read_bytes()
    baseline = json.loads(previous)
    proof = baseline["evidence"]
    if (baseline["status"] != "historical_validation" or STUDY.proof_hash(proof) != baseline["evidence_sha256"]
            or "same_move/0.55" not in proof["registered_direction_veto"]["independent"]["all"]
            or any(baseline[key] != value for key, value in vintage.TERMS.items())):
        raise ValueError("Confirmation must freeze the already measured local cut and hold terms")
    base_actions, _, primary = REPLAY.source_rows()
    blocked = base_actions.loc[base_actions.signal_at.ge(REF.START), REF.WINDOW].drop_duplicates().sort_values("timestamp")
    archives, sources = vintage.source_books()
    vintages = vintage.historical_rows(archives)
    candidates = vintages.loc[vintages.signal_at.ge(REF.START) & vintages.exact & vintages.score_side_aligned]
    remaining = vintage.REF.TOP.balanced.without_overlap(candidates, blocked)
    # Candidates below both controls' original 55-point entry floor cannot enter either arm.
    eligible = remaining.loc[remaining.probability.ge(TARGET)]
    path = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    rates = attach_prices(eligible, path).dropna(subset=[*CORE, "path_style"])
    if len(rates) != len(vintage.REF.TOP.balanced.without_overlap(rates, blocked)):
        raise ValueError("A confirmation trade overlaps a reserved original validation window")
    gated = local_veto_frames({"registered": rates})["same_move/0.55"]
    scope = {"all": rates, **dict(tuple(rates.groupby("stream"))),
             **{f"{state}/{side}": rows for (state, side), rows in rates.groupby(["market_regime", "verdict"])}}
    outcomes = {name: veto_outcome(rows, gated.loc[rows.index]) for name, rows in scope.items()}
    evidence = {"candidate_cut": TARGET, "minimum_same_move_probability": .55, "lookback_days": LOOKBACK,
        "original_window_count": len(blocked), "original_window_sha256": STUDY.proof_hash(BASE.cross.RECORD(blocked, REF.WINDOW)),
        "nonoverlapping_nominees": len(remaining), "score_eligible_nominees": len(eligible), "valid_closed_paths": len(rates),
        "calendar_counts": rates.stream.value_counts().to_dict(), "outcomes": outcomes}
    write_json(CONFIRMATION, {**vintage.TERMS, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "primary_sha256": sha256(previous).hexdigest(), "sources": {**sources, **primary},
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Apply the fixed 55-point registered cutoff and 55% same-move support measured in the six weeks before each entry. "
            "Exclude every holding interval used in the discovery comparison. The other archived model vintage keeps its own published side and price, "
            "and uses the same entry delay, timed exit, fees, slippage and actual funding. The cohort has existing paid evidence for other hypotheses.")})
    print(evidence["calendar_counts"], "confirmation", outcomes["all"]["gated_at_55"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-same-move", action="store_true")
    if parser.parse_args().confirm_same_move:
        confirm_same_move()
    else:
        main()
