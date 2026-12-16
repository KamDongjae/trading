"""Test whether abnormal closed peer returns help the next four-hour direction."""

from hashlib import sha256

import numpy as np
import pandas as pd

import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_funded_breadth_recovery as breadth
from score_entry_binance_candle_major_market_direction import validate_veto
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


BASE, STUDY, REF = confidence.BASE, confidence.STUDY, confidence.REF
REPLAY, ARCHIVE = confidence.replay, confidence.ARCHIVE
OUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_peer_tail_direction")
UNIVERSE = tuple(breadth.UNIVERSE)
HOUR, MOVE_HOURS = pd.Timedelta(hours=1), 4
LOOKBACK_DAYS, MIN_PEERS, TAIL_MULTIPLE = 7, 18, 2.
MODES = ("regime_only", "peer_location", "peer_tails", "peer_tails_and_deviation")
VETO_CUTS = (.10, .20, .30)


def closed_four_hour_move(bars):
    close = bars.close
    change = 100. * np.log(close).diff(MOVE_HOURS).where(close.rolling(MOVE_HOURS + 1).count().eq(MOVE_HOURS + 1))
    # Shift the exchange's open timestamp to the time each hourly close is known.
    return change.shift(freq=HOUR).rename("candidate_move")


def peer_returns(bars):
    change = closed_four_hour_move(bars)
    windows = LOOKBACK_DAYS * 24 // MOVE_HOURS
    normal = change.abs().groupby(change.index.hour % MOVE_HOURS).transform(
        lambda phase: phase.shift().rolling(windows, min_periods=windows // 2).median())
    return pd.DataFrame({"move": change, "normal_move_units": change.div(normal.clip(lower=.25)).clip(-8., 8.)})


def closed_peer_tape(clocks, directory):
    tables = []
    for ticker in UNIVERSE:
        bars = BASE.cross.dense.market.bars(directory / f"binance_{ticker}_1h.csv")
        returns = peer_returns(bars).reindex(clocks).dropna().rename_axis("signal_at")
        tables.append(returns.assign(peer=ticker).reset_index())
    return pd.concat(tables, ignore_index=True)


def candidate_moves(book, directory):
    parts = []
    for ticker, group in book.groupby("ticker"):
        path = directory / f"binance_{ticker}_1h.csv"
        if path.is_file():
            bars = BASE.cross.dense.market.bars(path)
            samples = closed_four_hour_move(bars).reindex(group.signal_at.unique()).dropna().rename_axis("signal_at")
            parts.append(samples.reset_index().assign(ticker=ticker))
    return pd.concat(parts, ignore_index=True)


def peer_context(book, tape):
    if tape.duplicated(["signal_at", "peer"]).any() or not set(tape.peer).issubset(UNIVERSE):
        raise ValueError("Each peer must have at most one closed return for a candidate clock")
    keys = ["signal_at", "ticker"]
    rows = book[keys].drop_duplicates().merge(tape, on="signal_at", how="left", validate="many_to_many")
    rows = rows.loc[rows.peer.notna() & rows.ticker.ne(rows.peer)].copy()
    z = rows.normal_move_units
    rows = rows.assign(positive=rows.move.gt(0.), large_up=z.ge(TAIL_MULTIPLE), large_down=z.le(-TAIL_MULTIPLE),
                       excess=np.sign(z) * z.abs().sub(TAIL_MULTIPLE).clip(lower=0.))
    panel = rows.groupby(keys)
    spread = panel.move.quantile(.75) - panel.move.quantile(.25)
    summary = panel.agg(peer_count=("peer", "size"), peer_median=("move", "median"), peer_breadth=("positive", "mean"),
                        up_tail=("large_up", "mean"), down_tail=("large_down", "mean"), tail_excess=("excess", "mean"))
    joined = book.join(summary.assign(peer_spread=spread), on=keys, validate="many_to_one")
    supported = joined.peer_count.fillna(0).ge(MIN_PEERS)
    local = supported & joined.candidate_move.notna()
    neutral = {"peer_median": 0., "peer_spread": 0., "peer_breadth": .5, "up_tail": 0., "down_tail": 0., "tail_excess": 0.}
    for field, default in neutral.items():
        joined[field] = joined[field].where(supported, default)
    return joined.assign(peer_count=joined.peer_count.fillna(0).astype(int), peer_supported=supported, local_supported=local,
                         tail_balance=joined.up_tail - joined.down_tail, tail_share=joined.up_tail + joined.down_tail,
                         peer_deviation=np.tanh((joined.candidate_move - joined.peer_median)
                                                / joined.peer_spread.clip(lower=.5)).where(local, 0.))


def price_design(rows, mode):
    regime = confidence.direction_design(rows, "fixed_slope")
    if mode == "regime_only":
        return regime
    location = (rows.peer_supported.astype(float), np.tanh(rows.peer_median / 3.),
                np.tanh(rows.peer_spread / 4.), 2. * rows.peer_breadth - 1.)
    tails = (rows.tail_balance, rows.tail_share, np.tanh(rows.tail_excess),
             rows.tail_share * (2. * rows.original_up_nonflat - 1.))
    deviation = (rows.local_supported.astype(float), rows.peer_deviation, rows.peer_deviation * rows.tail_share,
                 rows.peer_deviation * rows.tail_balance)
    extras = {"peer_location": location, "peer_tails": (*location, *tails),
              "peer_tails_and_deviation": (*location, *tails, *deviation)}
    return np.column_stack([regime, *extras[mode]])


def preds(known, held):
    rows = known.loc[known.price_sign.ne(0.)]
    direction = {mode: BASE.regularized_adjustment(rows, rows.price_sign.gt(0.), "original_up_nonflat", False,
                 design_matrix=lambda data, _: price_design(data, mode)) for mode in MODES}
    return confidence.rate(held, (direction, confidence.fit_costs(rows)), price_design=price_design)


def veto_frames(forecasts):
    rows = forecasts["registered"]
    agrees = rows.tail_balance.where(rows.verdict.eq("LONG"), -rows.tail_balance)
    gates = {f"opposite_peer_tail/{cut:.2f}": agrees.le(-cut) for cut in VETO_CUTS}
    return {name: rows.assign(probability=rows.probability.mask(veto, 0.), veto=veto) for name, veto in gates.items()}


def compare(rows, forecasts):
    base, raw = (forecasts[key].loc[rows.index] for key in (MODES[0], "registered"))
    result = {mode: confidence.summarize(scored.loc[rows.index], base, raw, baseline_name=MODES[0])
              for mode, scored in forecasts.items()}
    for summary in result.values():
        matched = summary["matched_at_55_vs_regime_only"]
        matched["passes"] = bool(matched["passes"] and matched["price_hit_difference"] >= 0)
    return result


def profile(rows):
    registered = REPLAY.entries(rows)
    return {"nominees": len(rows), "actual_direction_hits": int(rows.direction_hit.sum()),
            "price_hits_at_55": int(registered.direction_hit.sum()), "admitted_at_55": observed_target(registered.net_pct)}


def main():
    training, sources = confidence.training_book()
    held, _, terms, _ = ARCHIVE.sources()
    offered = REPLAY.attach_prior(pd.concat([training, held], ignore_index=True))
    if offered.duplicated(REF.KEYS).any() or set(held.signal_at.dt.year) != {2026}:
        raise ValueError("Keep the early training book and distinct exact 2026 candidates")
    history = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    tape = closed_peer_tape(pd.DatetimeIndex(offered.signal_at.unique()), history)
    local = candidate_moves(offered, history)
    rows = peer_context(offered.merge(local, on=["signal_at", "ticker"], how="left", validate="many_to_one"), tape)
    earlier, held = rows.loc[rows.signal_at.lt(REF.START)], rows.loc[rows.signal_at.ge(REF.START)]
    models, walked, fit = confidence.walk_2025_fit(earlier, held, preds)
    scopes = {"all": held, **dict(tuple(held.groupby("cohort"))),
              **{f"regime/{state}": held.loc[held.market_regime.eq(state)] for state in confidence.REGIMES}}
    stress = {"under_15_pct": held.tail_share.lt(.15), "15_to_35_pct": held.tail_share.ge(.15) & held.tail_share.lt(.35),
              "at_least_35_pct": held.tail_share.ge(.35)}
    buckets = {name: held.loc[mask & held.peer_supported] for name, mask in stress.items()}
    sides = held.tail_balance.where(held.verdict.eq("LONG"), -held.tail_balance)
    bias = {"peer_tail_supports_signal": sides.ge(.20), "peer_tail_opposes_signal": sides.le(-.20),
            "peer_tail_neutral": sides.abs().lt(.20)}
    splits = {state: {calendar: compare(group, models) for calendar, group in part.groupby("cohort")}
              for state, part in held.groupby("market_regime")}
    repeated = {mode: [state for state, calendars in splits.items() if len(calendars) >= 2
                       and all(result[mode]["matched_at_55_vs_regime_only"]["passes"] for result in calendars.values())]
                for mode in MODES[1:]}
    gates = validate_veto(models, walked, build_vetoes=veto_frames)
    adaptive = ARCHIVE.observe({mode: REPLAY.admission_frames(walked["registered"], series.assign(
        cohort=np.where(series.signal_at.lt(REF.START), "prior_2025_walk", "held_2026")))
        for mode, series in {**walked, **veto_frames(walked)}.items()}, "held_2026", cross_calendar=False)
    market_hash = STUDY.proof_hash({name: frame.to_json(orient="records", date_format="iso", double_precision=15)
                                    for name, frame in (("peers", tape), ("candidates", local))})
    evidence = {"coverage": {"training_candidates": len(earlier), "training_supported": int(earlier.peer_supported.sum()),
                             "training_candidate_deviation_supported": int(earlier.local_supported.sum()),
                             "independent_candidates": len(held), "independent_supported": int(held.peer_supported.sum()),
                             "independent_candidate_deviation_supported": int(held.local_supported.sum())},
                "fit_timing": fit, "market_input_sha256": market_hash,
                "independent": {scope: compare(group, models) for scope, group in {**scopes, **buckets}.items() if len(group)},
                "by_calendar_and_regime": splits, "passes_across_2026_calendars": repeated,
                "direction_by_peer_stress": {name: profile(group) for name, group in buckets.items()},
                "direction_by_peer_tail_balance": {name: profile(held.loc[mask & held.peer_supported]) for name, mask in bias.items()},
                "registered_direction_veto": gates, "adaptive_six_hours": adaptive}
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in refs}},
        "lookback_days": LOOKBACK_DAYS, "minimum_peers": MIN_PEERS, "tail_multiple": TAIL_MULTIPLE,
        "universe": list(UNIVERSE), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Use four fully closed one-hour returns per peer and normalize by its preceding seven days of disjoint four-hour "
            "moves at the same clock phase. Exclude the candidate contract itself from the 23-peer basket. Compare location and breadth "
            "with above-normal upside and downside tail shares and the candidate's own departure from the peer distribution. "
            "Fit the price direction through 2025 and hold the conditional cost model, entry, 240-minute exit and verified costs constant. "
            "Test the current score decisions, matched counts by month, regime and side, and independent time calendars. "
            "Validate a separate veto with thresholds selected only from earlier 2025 walk results.")})
    print(evidence["coverage"], flush=True)
    for mode, result in evidence["independent"]["all"].items():
        paid = result["admitted_at_55"]
        print(mode, result["actual_direction_hits"], result["nominees"], paid["n"], paid["wins"], round(paid["sum_net_pct"], 3))
    print("Earlier-only vetoes", gates["cuts_frozen_before_2026"], "Six-hour positions", adaptive["positions"]["paid"]["n"])


if __name__ == "__main__":
    main()
