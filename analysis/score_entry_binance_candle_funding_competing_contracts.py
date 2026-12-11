"""Settle the other candidate contract on exact, already chosen USD-M clocks."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge

import score_entry_binance_candle_funding_break_even as breakeven
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_paired_direction as paired
import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as model
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_competing_contracts")


def alternatives(reference, directory, refs):
    source = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    selected = reference[["signal_at", "contract", "timestamp", "complete_at"]].rename(columns={
        "contract": "selected_contract", "timestamp": "selected_entry", "complete_at": "selected_exit"})
    frames = []
    for year in sorted(reference.signal_at.dt.year.unique()):
        quotes = paired.OVERLAP.cached_proposals(directory, year, source)["proposals"]
        candidates = quotes.merge(selected, on="signal_at", validate="many_to_one")
        other = candidates.loc[candidates.contract.ne(candidates.selected_contract)]
        if (len(other) != selected.signal_at.dt.year.eq(year).sum() or not other.signal_at.is_unique
                or not other.timestamp.eq(other.selected_entry).all() or not other.complete_at.eq(other.selected_exit).all()):
            raise ValueError("The verified two-origin archive needs one distinct opposing contract on each unchanged clock")
        is_long = other.verdict.eq("LONG")
        frames.append(other.assign(p_long=other.p_native.where(is_long, other.p_reverse),
                                   p_short=other.p_reverse.where(is_long, other.p_native), verdict="LONG"))
    return pd.concat(frames).set_index(audit.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"]).sort_index()


def settle_alternatives(rows, observed, cache):
    paths, coverage = audit.CASH.archive.BRACKETS.minute_paths(rows, observed=observed)
    quoted = rows.loc[rows.index.isin(paths)]
    prices = {key: (path[0, 0], path[-1, 3]) for key, (path, _) in paths.items()}
    endpoints = pd.DataFrame.from_dict(prices, orient="index", columns=["entry", "exit"]).reindex(quoted.index)
    _, short_price = entry_returns(pd.Series("SHORT", index=quoted.index), endpoints.entry, endpoints.exit)
    if not np.allclose(short_price, quoted.short_return, atol=1e-10, rtol=0.):
        raise ValueError("The alternate short prices disagree with the archived minute path")
    # The funding reconciler checks the alternate long price return before requesting its cashflows.
    audited = rotation.funded_receipts(quoted.assign(net_pct=quoted.long_return), prices, observed, cache)
    exact = audited.all_in_net_pct.notna() & audited.mark_open_estimates.eq(0)
    reverse_cash = -audited.funding_pct * (1. + audit.SLIP) / (1. - audit.SLIP)
    net = pd.DataFrame({"long_net": audited.all_in_net_pct, "short_net": audited.short_return + reverse_cash}).where(exact, axis=0)
    return rows.join(net, validate="one_to_one").assign(alternative=True), {
        "quoted": len(quoted), "exact_funding": int(exact.sum()), "minute_coverage": coverage,
        "funding_errors": audit.CASH.receipts(audited.loc[~exact])}


def original_tape(rows):
    side = rows.verdict.eq("LONG")
    return rows.assign(long_net=rows.net_pct.where(side, rows.opposite_net_pct),
                       short_net=rows.opposite_net_pct.where(side, rows.net_pct),
                       p_long=rows.original_score.where(side, rows.other_score),
                       p_short=rows.other_score.where(side, rows.original_score), alternative=False)


def forecast(tape):
    move = tape.p_long + tape.p_short
    book = tape.assign(movement_prior=move.clip(.025, .975), direction_prior=(tape.p_long / move).clip(.025, .975),
                       moved=tape.long_net.gt(0.) | tape.short_net.gt(0.), long_won=tape.long_net.gt(0.))
    if not move.gt(0.).all() or (book.long_net.gt(0.) & book.short_net.gt(0.)).any():
        raise ValueError("A candidate must have a valid prior and at most one profitable side")
    pieces, receipts = [], []
    for month, offers in book.groupby("block_start", sort=True):
        history = audit.recent(book, month).dropna(subset=["long_net", "short_net"])
        fitted, evidence = {}, {}
        for label, examples in (("moved", history), ("long_won", history.loc[history.moved])):
            params, evidence[label] = model.fit(examples, label, context=False)
            fitted[label] = pd.Series(expit(model.design(offers, label, context=False).to_numpy() @ params), index=offers.index)
        probabilities = model.combine(fitted["moved"], fitted["long_won"])
        pieces.append(offers.assign(predicted_long=probabilities.p_long, predicted_short=probabilities.p_short))
        receipts.append({"month_kst": month.isoformat(), "fits": evidence})
    return pd.concat(pieces), receipts


def view(rows, reference):
    control = reference.set_index("signal_at", drop=False).sort_index()
    test = rows.set_index("signal_at", drop=False).sort_index()
    same = control.loc[test.index]
    if not same.timestamp.equals(test.timestamp) or not same.complete_at.equals(test.complete_at):
        raise ValueError("A contract switch may not change its entry clock or hold duration")
    matched = test.net_pct.notna() & same.net_pct.notna()
    scope, result = same.loc[matched], test.loc[matched]
    delta = result.net_pct - scope.net_pct
    changed = scope.contract.ne(result.contract)
    return {"offers": len(test), "priced_pairs": int(matched.sum()), "different_contracts": int(changed.sum()),
            "fixed_reference": costs.robust(scope), "selected": costs.robust(result),
            "net_delta_pct": float(delta.sum()), "changed_contracts_previous": audit.quality(scope.loc[changed]),
            "changed_contracts_selected": audit.quality(result.loc[changed]),
            "net_delta_omit_each_month_pct": {month.isoformat(): float(delta.loc[result.block_start.ne(month)].sum())
                                              for month in sorted(result.block_start.unique())}}


def payoff_inputs(rows):
    side = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    return pd.DataFrame({"raw_probability": rows.raw_probability, "short": side.lt(0.).astype(float),
                         "alternate": rows.alternative.astype(float), "prefill_atr": (side * rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.),
                         **{state: rows.market_regime.eq(state).astype(float) for state in model.REGIMES}}, index=rows.index)


def forecast_payoff(actions):
    outputs, notes = [], []
    for month, upcoming in actions.groupby("block_start", sort=True):
        known = audit.recent(actions, month).dropna(subset=["net_pct"])
        clocks = known.signal_at.nunique()
        if clocks >= MIN_CALIBRATION:
            scale = known.atr_pct.clip(lower=.5)
            weights = known.groupby("signal_at").signal_at.transform("size").rdiv(1.)
            fit = Ridge(alpha=8.).fit(payoff_inputs(known), known.net_pct / scale, sample_weight=weights)
            forecast_net = fit.predict(payoff_inputs(upcoming)) * upcoming.atr_pct.clip(lower=.5)
        else:
            forecast_net = np.nan
        outputs.append(upcoming.assign(expected_net_pct=forecast_net))
        notes.append({"month_kst": month.isoformat(), "exact_training_clocks": clocks,
                      "latest_training_exit_kst": known.complete_at.max().isoformat() if len(known) else None})
    return pd.concat(outputs), notes


def reports(book, reference):
    evaluated = []
    for side in ("LONG", "SHORT"):
        p = book[f"predicted_{side.lower()}"]
        evaluated.append(book.assign(verdict=side, probability=p, raw_probability=book[f"p_{side.lower()}"], net_pct=book[f"{side.lower()}_net"]))
    actions, payoff_fits = forecast_payoff(pd.concat(evaluated, ignore_index=True))
    outcomes = {}
    for year, source in reference.groupby(reference.signal_at.dt.year):
        offered = actions.loc[actions.signal_at.dt.year.eq(year)]
        same = offered.merge(source[["signal_at", "verdict"]], on=["signal_at", "verdict"], validate="many_to_one")
        alt = offered.loc[offered.alternative]
        forced = model.allocate(offered)
        limit = forced.loc[forced.probability.ge(TARGET)]
        payoff_ranked = model.allocate(offered.assign(probability=offered.expected_net_pct.fillna(offered.probability)))
        positive = offered.loc[offered.probability.ge(TARGET) & offered.expected_net_pct.gt(0.)]
        payoff_limit = model.allocate(positive.assign(probability=positive.expected_net_pct))
        exact = offered.dropna(subset=["net_pct"])
        matched = exact.loc[exact.groupby("signal_at").contract.transform("nunique").eq(2)]
        best = matched.sort_values("net_pct", ascending=False).drop_duplicates("signal_at")
        outcomes[str(year)] = {"source": audit.quality(source), "alternate_same_side_diagnostic": view(same.loc[same.alternative], source),
                               "all_candidates_no_probability_floor": view(forced, source),
                               "calibrated_55": view(limit, source), "best_funded_action_in_hindsight": view(best, source),
                               "expected_net_rank_diagnostic": view(payoff_ranked, source),
                               "calibrated_55_and_positive_expected_net": view(payoff_limit, source),
                               "alternate_funding_coverage": int(alt.loc[alt.net_pct.notna(), "signal_at"].nunique()),
                               "new_55_by_regime_and_side": {f"{state}/{side}": costs.robust(rows)
                                   for (state, side), rows in limit.groupby(["market_regime", "verdict"])}}
    return outcomes, payoff_fits


def main(args):
    source = paired.OUT.read_bytes()
    previous = json.loads(source)
    ledger, refs, _ = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    fields = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != previous["references"] or tuple(previous[key] for key in fields) != (audit.FEE, audit.SLIP, 5, 240):
        raise ValueError("The alternate contract audit requires the original verified four-hour clock and cost basis")
    quotes = paired.pair_outcomes(paired.original_quotes(ledger, args.expanded_cache, refs))
    ratings, _ = audit.forecast(quotes, "probability")
    reference = audit.execute(ratings.loc[ratings.calibrated.ge(TARGET)], "calibrated")
    for year, expected in previous["results"]["calibrated_55"]["annual"].items():
        original = expected["original"]["result"]["verified"]
        booked = audit.quality(reference.loc[reference.signal_at.dt.year.eq(int(year))])["verified"]
        if (booked["n"], booked["wins"]) != (original["n"], original["wins"]) or not np.isclose(
                booked["sum_net_pct"], original["sum_net_pct"], rtol=0., atol=1e-10):
            raise ValueError("The earlier funded entry calendar must reproduce before alternate pricing")
    other = alternatives(reference, args.expanded_cache, refs)
    observed = min(kst_now(), audit.CASH.recent.movement.exchange_clock())
    verified, coverage = settle_alternatives(other, observed, args.alternate_funding_cache)
    tape, fits = forecast(pd.concat([original_tape(reference), verified], ignore_index=True))
    results, payoff_fits = reports(tape, reference)
    write_json(OUT, {"references": refs, "source_paired_direction_sha256": sha256(source).hexdigest(),
                     **{key: previous[key] for key in fields}, "alternative_settlement": coverage, "monthly_fits": fits,
                     "monthly_payoff_fits": payoff_fits,
                     "results": results, "protocol": ("Fix the previously booked calibrated-55 decision clocks, then price the other "
                         "original contract on each clock for LONG and SHORT with actual entry, exit and USD-M funding. Fit movement "
                         "and conditional side probabilities only from previous fully settled clocks with one total unit of weight "
                         "per clock. Test the winner of those paired scores for later clocks with a fixed 55% entry probability. "
                         "Separately rank by a regularized net payoff forecast and require positive expected net with the same win cutoff.")})
    print("Competing contract audit", coverage["exact_funding"], "of", len(other), "funded", flush=True)


if __name__ == "__main__":
    parser = audit.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--alternate-funding-cache", type=Path)
    main(parser.parse_args())
