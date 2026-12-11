"""Check and recalibrate opposite sides on already funded Binance contracts."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

import score_entry_binance_candle_funding_break_even as breakeven
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_rotation_cost_audit as costs
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_paired_direction")
OVERLAP = audit.realized.overlap
STATES = ("up", "down", "surge", "crash")


def original_quotes(ledger, directory, refs):
    source = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    records = []
    for year in sorted(ledger.signal_at.dt.year.unique()):
        saved = OVERLAP.cached_proposals(directory, year, source)
        available = saved["proposals"]
        for side in ("LONG", "SHORT"):
            native = available.verdict.eq(side)
            records.append(available[["signal_at", "contract", "atr_pct", "prefill_move_pct", "long_return", "short_return"]].assign(
                verdict=side, original_score=available.p_native.where(native, available.p_reverse),
                other_score=available.p_reverse.where(native, available.p_native)))
    quotes = pd.concat(records).sort_values("original_score", ascending=False, kind="stable").drop_duplicates(audit.ACTION)
    attached = ledger.join(quotes.set_index(audit.ACTION), on=audit.ACTION, validate="one_to_one")
    if not np.allclose(attached.original_score, ledger.probability, rtol=0., atol=1e-12):
        raise ValueError("The opposite score must come from the same ranked pre-entry proposal")
    return attached


def opposite_returns(rows):
    direction = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    price = rows.price_net_pct / 100.
    # Invert the verified price-only return to recover the underlying exit/open price ratio.
    ratio = (1. + direction * (price + audit.FEE)) / (1. - direction * audit.FEE)
    ratio *= (1. + direction * audit.SLIP) / (1. - direction * audit.SLIP)
    other = rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    _, other_price = entry_returns(other, 1., ratio)
    # Funding on the same underlying position changes sign and uses its own slipped entry denominator.
    other_funding = -rows.funding_pct * (1. + direction * audit.SLIP) / (1. - direction * audit.SLIP)
    if not ratio.gt(0.).all():
        raise ValueError("The original price return implies an invalid underlying price ratio")
    return other, other_price, other_funding


def pair_outcomes(rows):
    other, other_price, other_funding = opposite_returns(rows)
    quoted = rows.short_return.where(other.eq("SHORT"), rows.long_return)
    if not np.allclose(other_price, quoted, rtol=0., atol=1e-10):
        raise ValueError("The opposite price return must reproduce the archived same-contract quotes")
    paired = rows.assign(opposite_side=other, opposite_net_pct=other_price + other_funding,
                         move_probability=rows.original_score + rows.other_score)
    both = paired.net_pct.gt(0.) & paired.opposite_net_pct.gt(0.)
    if both.any() or not paired.move_probability.between(0., 1. + 1e-12).all():
        raise ValueError("Same-contract net winners must be mutually exclusive and conserve movement probability")
    return paired


def verify_shared_receipts(paired):
    amounts = paired.set_index(audit.ACTION).net_pct
    reverse = paired[["signal_at", "contract", "opposite_side"]].rename(columns={"opposite_side": "verdict"})
    opposite = amounts.reindex(pd.MultiIndex.from_frame(reverse)).set_axis(paired.index)
    compared = opposite.notna() & paired.opposite_net_pct.notna()
    if not np.allclose(opposite.loc[compared], paired.loc[compared, "opposite_net_pct"], rtol=0., atol=1e-10):
        raise ValueError("The reconstructed opposite side must agree with independently settled matching receipts")
    return int(compared.sum())


def design(rows):
    prefill = (rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.)
    return pd.DataFrame({"intercept": 1., "prefill_move_atr": prefill,
                         **{state: rows.market_regime.eq(state).astype(float) for state in STATES}}, index=rows.index)


def raw_direction(rows):
    return rows.original_score.where(rows.verdict.eq("LONG"), rows.other_score) / rows.move_probability


def direction_fit(prior):
    paired = prior.dropna(subset=["net_pct", "opposite_net_pct"])
    informative = paired.loc[paired.net_pct.gt(0.) | paired.opposite_net_pct.gt(0.)]
    long = informative.net_pct.where(informative.verdict.eq("LONG"), informative.opposite_net_pct).gt(0.).to_numpy(dtype=float)
    x = design(informative).to_numpy()
    p = logit(raw_direction(informative).clip(.001, .999)).to_numpy()
    zero = np.zeros(x.shape[1])
    receipt = {"exact_outcomes": len(paired), "informative_outcomes": len(informative), "long_wins": int(long.sum()),
               "latest_exact_exit_kst": paired.complete_at.max().isoformat() if len(paired) else None}
    if len(informative) < MIN_CALIBRATION or min(long.sum(), len(long) - long.sum()) < 4:
        return zero, {**receipt, "fit": "prior"}

    def objective(terms):
        z = p + x @ terms
        loss = (np.logaddexp(0., z) - long * z).sum() + 8. * (terms @ terms)
        gradient = x.T @ (expit(z) - long) + 16. * terms
        return float(loss), gradient

    fit = minimize(objective, zero, jac=True, method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"The exact direction calibration did not converge: {fit.message}")
    return fit.x, {**receipt, "fit": "conditional_direction", "coefficients": dict(zip(design(informative).columns, fit.x.tolist(), strict=True))}


def forecast(book, prior_choices):
    parts, receipts = [], []
    for month, offered in book.groupby("block_start", sort=True):
        prior = audit.recent(prior_choices, month)
        terms, receipt = direction_fit(prior)
        original = raw_direction(offered)
        q = expit(logit(original.clip(.001, .999)) + design(offered).to_numpy() @ terms)
        if receipt["fit"] == "prior":
            q = original
        long_share = pd.Series(q, index=offered.index)
        side = long_share.where(offered.verdict.eq("LONG"), 1. - long_share)
        p = offered.move_probability * side
        other = offered.move_probability - p
        parts.append(offered.assign(original_forecast=p, opposite_forecast=other))
        receipts.append({"month_kst": month.isoformat(), **receipt})
    return pd.concat(parts).sort_index(), receipts


def direction_summary(rows):
    settled = rows.dropna(subset=["net_pct", "opposite_net_pct"])
    selected = settled.net_pct.gt(0.)
    other = settled.opposite_net_pct.gt(0.)
    return {"selected_won": int(selected.sum()), "opposite_only_won": int(other.sum()),
            "neither_won": int((~selected & ~other).sum()), "unknown": len(rows) - len(settled),
            "same_contract_win_ceiling": audit.quality(settled.assign(net_pct=settled[["net_pct", "opposite_net_pct"]].max(axis=1)))}


def evaluate(book):
    result = {}
    for year, rows in book.loc[book.signal_at.ge(breakeven.FIRST_TEST)].groupby(book.signal_at.dt.year):
        preference = rows.opposite_forecast.gt(rows.original_forecast)
        choices = {"higher_probability_side": preference, "opposite_probability_at_least_55": preference & rows.opposite_forecast.ge(TARGET)}
        variants = {}
        for name, change in choices.items():
            picked = rows.assign(net_pct=rows.opposite_net_pct.where(change, rows.net_pct))
            switched = rows.loc[change]
            delta = picked.net_pct - rows.net_pct
            variants[name] = {"switched": int(change.sum()), "prior_on_switched": audit.quality(switched),
                              "opposite_on_switched": audit.quality(picked.loc[change]), "net_delta_pct": float(delta.sum()),
                              "all": costs.robust(picked), "each_month_omitted_net_delta_pct": {
                                  month.isoformat(): float(delta.loc[rows.block_start.ne(month)].sum()) for month in sorted(rows.block_start.unique())}}
        choose_side = rows.opposite_forecast.gt(rows.original_forecast)
        amount = rows.opposite_net_pct.where(choose_side, rows.net_pct)
        selected_score = rows[["original_forecast", "opposite_forecast"]].max(axis=1)
        above = rows.loc[selected_score.ge(TARGET)].assign(net_pct=amount)
        result[str(year)] = {"original": costs.robust(rows), "direction_outcomes": direction_summary(rows),
                             "by_regime_and_side": {f"{state}/{side}": direction_summary(group)
                                 for (state, side), group in rows.groupby(["market_regime", "verdict"])},
                             "fixed_contract_direction_switch": variants, "only_recalibrated_55": costs.robust(above),
                             "recalibrated_55_same_count_by_original_side": transition.same_count(rows, "recalibrated_55",
                                 filter_rule=lambda *_: above),
                             "recalibrated_55_by_regime_and_original_side": {f"{state}/{side}": costs.robust(group)
                                 for (state, side), group in above.groupby(["market_regime", "verdict"])}}
    return result


def main(args):
    source = breakeven.OUT.read_bytes()
    prior = json.loads(source)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != prior["references"] or tuple(prior[field] for field in settings) != (audit.FEE, audit.SLIP, 5, 240):
        raise ValueError("The exact paired audit must start from the previously verified funding ledger")
    paired = pair_outcomes(original_quotes(ledger, args.expanded_cache, refs))
    shared_receipts = verify_shared_receipts(paired)
    score, _ = audit.forecast(paired, "probability")
    rated, _ = breakeven.forecast(score)
    reference = rated.loc[rated.calibrated.ge(TARGET)]
    books = {"calibrated_55": audit.execute(reference, "calibrated"),
             "positive_local_edge": audit.execute(reference.loc[reference.local_edge.gt(0.)], "calibrated")}
    historical_choices = audit.execute(paired, "probability")
    reviews = {}
    for name, book in books.items():
        predicted, receipts = forecast(book, historical_choices)
        annual = evaluate(predicted)
        for year, values in annual.items():
            previous = prior["annual"][year]
            original = previous["fixed_calibrated_55"] if name == "calibrated_55" else previous["risk_gates"]["regime_side_payoffs"]["gate_at_calibrated_55"]
            expected = original["verified"]
            actual = values["original"]["result"]["verified"]
            if (actual["n"], actual["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
                    actual["sum_net_pct"], expected["sum_net_pct"], atol=1e-10, rtol=0.):
                raise ValueError("The original funded portfolio must match before switching directions")
        reviews[name] = {"monthly_fits": receipts, "annual": annual}
    write_json(OUT, {"references": refs, "source_break_even_sha256": sha256(source).hexdigest(),
                     "exact_funding_coverage": coverage, "opposite_returns_with_separate_receipts": shared_receipts,
                     **{field: prior[field] for field in settings}, "results": reviews,
                     "protocol": ("Use the original signal, contract, modeled prices and audited funding. Reconstruct the opposite "
                         "side from its archived price payoff and side-specific funding denominator. Use earlier settled nonoverlapping "
                         "actions to recalibrate the long-versus-short odds only when one side pays costs. Keep the original cost-sized "
                         "move probability and compare actual wins, exact net outcomes and each month's sensitivity.")})
    print("2026 selected and opposite only", {name: review["annual"]["2026"]["direction_outcomes"]
                                              for name, review in reviews.items()}, flush=True)


if __name__ == "__main__":
    main(audit.argument_parser(__doc__, include_audit_only=False).parse_args())
