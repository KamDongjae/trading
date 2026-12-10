"""Fit conditional payoffs to exact funded outcomes while retaining the frozen win scores."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_broader_calibration as audited
import score_entry_binance_candle_funding_downside as downside
from score_entry_binance_candle_prefill_loss_filter import matched_count
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


OUTPUT = audited.OUTPUT.with_stem("score_entry_binance_candle_funding_payoff_gate")
OVERLAP = audited.realized.overlap
MARGINS = (0., downside.payout.LOSS_MARGIN, .50)
BASE = "probability"
TAIL = -8.
PAYOFFS = ("gain", "loss")
MODELS = ("frozen", "regime_mean", "gamma")
FEATURES = ("log_atr", "log_volume", "range_to_atr", "adverse_wick", "adverse_prefill_atr", "funding_against_btc",
            *OVERLAP.plan.pair.STATES)


def add_features(ledger, expanded_cache, references):
    frames = []
    for year in sorted(ledger.signal_at.dt.year.unique()):
        archive = OVERLAP.cached_proposals(expanded_cache, year, references)
        if archive is None:
            raise ValueError(f"The verified payoff features for {year} are missing")
        proposals = archive["proposals"]
        for side in ("LONG", "SHORT"):
            native = proposals.verdict.eq(side)
            ranked = OVERLAP.rank.best(proposals.assign(
                verdict=side, reversed=~native, probability=proposals.p_native.where(native, proposals.p_reverse)), BASE)
            sign = 1 if side == "LONG" else -1
            ranked = ranked.loc[ranked.probability.ge(audited.LONG_FLOOR if side == "LONG" else audited.SHORT_FLOOR)]
            price = downside.reprice(ranked)
            frames.append(price.assign(
                prior_gain=((price.expected_net + price.expected_downside) / price.probability).clip(lower=.10),
                prior_loss=(price.expected_downside / (1 - price.probability)).clip(lower=.10),
                log_atr=np.log(price.atr_pct), log_volume=np.log1p(price.volume_ratio.clip(lower=0.)),
                adverse_wick=price.long_wick_to_atr if side == "LONG" else price.short_wick_to_atr,
                adverse_prefill_atr=-sign * (price.prefill_move_pct - price.prefill_market_pct) / price.atr_pct,
                funding_against_btc=price.signed_funding_vs_btc_bps.where(~price.reversed, -price.signed_funding_vs_btc_bps)))
    fields = ["probability", "timestamp", "complete_at", "market_regime", "prior_gain", "prior_loss", *FEATURES]
    keyed = audited.action_index(pd.concat(frames))
    if len(keyed) != len(ledger):
        raise ValueError("The payoff features must match every audited candidate and no other entry")
    matched = keyed[fields].reindex(pd.MultiIndex.from_frame(ledger[audited.ACTION])).set_axis(ledger.index)
    if not (np.allclose(matched.probability, ledger.probability, rtol=0., atol=1e-12)
            and matched.timestamp.eq(ledger.timestamp).all() and matched.complete_at.eq(ledger.complete_at).all()
            and matched.market_regime.eq(ledger.market_regime).all()):
        raise ValueError("The payoff features and settled entries use different sides or clocks")
    return ledger.join(matched[["prior_gain", "prior_loss", *FEATURES]], validate="one_to_one")


def fit_amount(prior, offered, kind):
    expected = f"prior_{kind}"
    wins = prior.net_pct.gt(0.)
    sample = prior.loc[wins if kind == "gain" else ~wins]
    if len(sample) < MIN_CALIBRATION:
        return offered[expected], offered[expected], {"settled": len(sample), "fit": "frozen"}
    amount = sample.net_pct.abs().clip(lower=.01)
    ratios = (amount / sample[expected]).clip(.05, 12.)
    global_ratio = float(ratios.mean())
    by_state = ratios.groupby(sample.market_regime).agg(["size", "sum"])
    pooled = (by_state["sum"] + audited.PRIOR_WEIGHT * global_ratio) / (by_state["size"] + audited.PRIOR_WEIGHT)
    context = offered[expected] * offered.market_regime.map(pooled).fillna(global_ratio)
    if len(sample) < 2 * MIN_CALIBRATION:
        return context, context, {"settled": len(sample), "fit": "regime_mean"}
    design = list(FEATURES)
    curve = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          GammaRegressor(alpha=2., max_iter=250))
    curve.fit(sample[design], ratios)
    predicted = curve.predict(offered[design]).clip(.05, 12.)
    modeled = offered[expected] * predicted
    return context, modeled, {"settled": len(sample), "fit": "gamma"}


def forecast(panel):
    parts, fits = [], []
    for month, offered in panel.groupby("block_start", sort=True):
        history = audited.recent(panel, month).dropna(subset=["net_pct"])
        details = {}
        for side, rows in offered.groupby("verdict"):
            prior = audited.execute(history.loc[history.verdict.eq(side)], BASE)
            modeled = {}
            receipt = {}
            for kind in PAYOFFS:
                pooled, gamma, receipt[kind] = fit_amount(prior, rows, kind)
                modeled[f"regime_mean_{kind}"] = pooled
                modeled[f"gamma_{kind}"] = gamma
                modeled[f"frozen_{kind}"] = rows[f"prior_{kind}"]
            if len(prior):
                receipt["last_prior_exit_kst"] = prior.complete_at.max().isoformat()
            parts.append(rows.assign(**modeled))
            details[side] = receipt
        fits.append({"month_kst": month.isoformat(), "fitted_amounts": details})
    scored = pd.concat(parts).sort_index()
    for model in MODELS:
        for margin in MARGINS:
            scored[risk_field(model, margin)] = expected_payoff(scored[BASE], scored[f"{model}_gain"],
                                                               scored[f"{model}_loss"], margin)
    return scored, fits


def expected_payoff(probability, gain, loss, margin):
    if (not probability.between(0., 1.).all() or not np.isfinite([gain, loss]).all()
            or not gain.gt(0.).all() or not loss.gt(0.).all()):
        raise ValueError("Expected net return requires a frozen probability and positive conditional payoff magnitudes")
    return probability * gain - (1. - probability) * (1. + margin) * loss


def risk_field(model, margin):
    return f"{model}_margin_{margin:g}"


def choose_field(prior):
    control = audited.execute(prior, BASE)
    if len(control) < MIN_CALIBRATION or control.block_start.nunique() < 3 or control.net_pct.isna().any():
        return None
    eligible = []
    for model in MODELS:
        for margin in MARGINS:
            field = risk_field(model, margin)
            offers = prior.loc[prior[field].gt(0.)]
            fills = audited.execute(offers, BASE)
            avoided = int(control.net_pct.le(TAIL).sum() - fills.net_pct.le(TAIL).sum())
            if len(fills) < MIN_CALIBRATION or avoided <= 0 or not audited.qualifies(audited.quality(fills)):
                continue
            proof = audited.compare(offers, BASE, prior)
            if proof["passed_vs_fixed_55"]:
                eligible.append({"field": field, "model": model, "margin": margin, "n": len(fills), "tail_losses_avoided": avoided,
                                 "net_delta_pct": proof["net_delta_vs_fixed_55_pct"],
                                 "worst_month_delta_pct": min(item["net_delta_pct"] for item in proof["omitting_each_month"].values())})
    return max(eligible, key=lambda rule: (rule["worst_month_delta_pct"], rule["tail_losses_avoided"], rule["n"]), default=None)


def adaptive(eligible):
    held = eligible.loc[eligible.signal_at.ge(audited.HOLDOUT)]
    admitted, decisions = [], []
    for month, offered in held.groupby("block_start", sort=True):
        prior = audited.recent(eligible, month)
        receipt = {}
        for side, sides in offered.groupby("verdict"):
            history = prior.loc[prior.verdict.eq(side)]
            pooled = choose_field(history)
            for regime, rows in sides.groupby("market_regime"):
                local = history.loc[history.market_regime.eq(regime)]
                booked = audited.execute(local, BASE)
                use_local = len(booked) >= MIN_CALIBRATION and booked.block_start.nunique() >= 3
                rule = choose_field(local) if use_local else pooled
                selected = rows if rule is None else rows.loc[rows[rule["field"]].gt(0.)]
                admitted.append(selected)
                receipt[f"{regime}/{side}"] = {"scope": "regime_and_side" if use_local else "side", "local_slots": len(booked),
                                                 "rule": rule, "offered": len(rows), "admitted": len(selected)}
        latest = prior.complete_at.max().isoformat() if len(prior) else None
        decisions.append({"month_kst": month.isoformat(), "last_prior_exit_kst": latest, "contexts": receipt})
    return (pd.concat(admitted) if admitted else held.iloc[:0]), decisions


def same_count(booked, field):
    contexts = ["block_start", "market_regime", "verdict"]
    groups = booked.groupby(contexts, sort=False)
    half = booked.loc[groups.cumcount().lt((groups.ticker.transform("size") + 1) // 2)]
    reference = matched_count(booked, half, BASE)
    alternative = matched_count(booked, half, field)
    before, after = audited.quality(reference), audited.quality(alternative)
    omissions = {}
    for month in sorted(booked.block_start.unique()):
        base = reference.loc[reference.block_start.ne(month)].net_pct
        test = alternative.loc[alternative.block_start.ne(month)].net_pct
        omissions[month.isoformat()] = {"net_delta_pct": float(test.sum() - base.sum()),
                                        "tail_loss_delta": int(test.le(TAIL).sum() - base.le(TAIL).sum())}
    return {"baseline": before, "alternative": after, "common_actions": len(alternative.index.intersection(reference.index)),
            "net_delta_pct": float(alternative.net_pct.sum() - reference.net_pct.sum()), "omitting_each_month": omissions}


def incumbent_checks(panel, references):
    raw = panel.loc[panel.probability.ge(TARGET)].assign(adverse_wick_to_atr=lambda rows: rows.adverse_wick)
    selected = raw.loc[expected_payoff(raw.probability, raw.prior_gain, raw.prior_loss, 0.).gt(0.)]
    yearly = {str(year): audited.compare(selected.loc[selected.signal_at.dt.year.eq(year)], BASE, rows)
              for year, rows in raw.groupby(raw.signal_at.dt.year)}
    weekly_bytes = OVERLAP.timing.OUTPUT.read_bytes()
    cash_bytes = audited.CASH.OUTPUT.read_bytes()
    weekly = json.loads(weekly_bytes)
    funded = json.loads(cash_bytes)
    if not weekly["reference_sha256"] == funded["references"]["funding_sha256"] == references["funding_sha256"]:
        raise ValueError("The weekly baseline and payoff gate need the same archived forecast")
    year = audited.HOLDOUT.year
    origin = raw.loc[raw.signal_at.dt.year.eq(year) & raw[OVERLAP.ORIGINAL]]
    incumbent = downside.weekly_choices(OVERLAP.rank.best(origin, BASE), weekly["results"][str(year)])
    booked = audited.execute(incumbent, BASE)
    current = audited.quality(booked)
    expected = funded["archived"]["original_weekly_regime_evidence"][str(year)]["all"]["with_funding"]
    if current["unverified"] or any(current["verified"][key] != value for key, value in expected.items()):
        raise ValueError("The original weekly funding settlements must reproduce exactly")
    available = selected.loc[selected.signal_at.dt.year.eq(year) & ~selected.signal_at.isin(incumbent.signal_at)]
    additions = {}
    for label, scope in (("original_clocks", available.loc[available[OVERLAP.ORIGINAL]]), ("original_and_restored_clocks", available)):
        extra = OVERLAP.rank.best(scope, BASE)
        combined = pd.concat([incumbent, extra])
        combined_book = audited.execute(combined, BASE)
        outcome = audited.compare(combined, BASE, incumbent)
        additions[label] = {"additional_offers": len(extra), "weekly_positions_displaced": len(booked.index.difference(combined_book.index)),
                            "new_booked_positions": len(combined_book.index.difference(booked.index)),
                            "outcome": outcome, "passed_vs_weekly": outcome["passed_vs_fixed_55"]}
    return {"payoff_gate_vs_fixed_55_by_year": yearly, "weekly_year": year, "weekly_baseline": current,
            "weekly_priority_with_positive_payoff_additions": additions,
            "references": {"weekly_sha256": sha256(weekly_bytes).hexdigest(), "funded_sha256": sha256(cash_bytes).hexdigest()}}


def main(proposals, expanded, funding_cache):
    ledger, refs, evidence = audited.load_outcomes(proposals, expanded, funding_cache)
    print("Exact four-hour funded outcomes", evidence["exact"], "of", evidence["offered"], flush=True)
    references = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = add_features(ledger, expanded, references)
    with threadpool_limits(limits=1):
        scored, fits = forecast(panel)
    print("Scored payoff estimates over", len(fits), "calendar months", flush=True)
    raw = scored.loc[scored.probability.ge(TARGET)]
    held = raw.loc[raw.signal_at.ge(audited.HOLDOUT)]
    booked = audited.execute(held, BASE)
    adapted, decisions = adaptive(raw)
    results = {"fixed_55": audited.quality(booked), "adaptive_55": audited.compare(adapted, BASE, held),
               "diagnostic": {risk_field(model, margin): audited.compare(
                   held.loc[held[risk_field(model, margin)].gt(0.)], BASE, held) for model in MODELS for margin in MARGINS},
               "equal_count": {field: same_count(booked, field) for field in (risk_field(model, 0.) for model in MODELS)},
               "on_same_actions": {field: score_win_order(booked, field, ("block_start", "market_regime", "verdict"))
                                   for field in (BASE, *(risk_field(model, 0.) for model in MODELS))}}
    for name in ("fixed_55", "adaptive_55"):
        print(name, results[name]["verified"], flush=True)
    write_json(OUTPUT, {"references": refs, "funding_coverage": evidence, "holdout_start_kst": audited.HOLDOUT.isoformat(),
                        "win_floor": TARGET, "severe_loss_threshold_pct": TAIL, "loss_margins": MARGINS,
                        "fee_per_side": audited.FEE, "slippage_per_side": audited.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                        "lookback_months": audited.LOOKBACK.kwds["months"],
                        "outcome_lag_hours": int(audited.SETTLEMENT_LAG / pd.Timedelta(hours=1)),
                        "monthly_payoff_fits": fits, "monthly_entry_decisions": decisions, "results": results,
                        "fixed_payoff_incumbent_checks": incumbent_checks(panel, refs),
                        "protocol": ("Predict the funded conditional gain and loss separately from the frozen win probability. "
                                     "Calibrate the price-based payoff forecast with trailing outcomes known before each KST month. "
                                     "For each regime and direction apply a positive pay-off screen only when its earlier "
                                     "out-of-time scores meet 55% wins, net profit, fewer severe losses and improved net "
                                     "after removing each month. The screen keeps the original score and never admits an "
                                     "action below 55%. Each accepted trade retains its original four-hour hold and costs.")})


if __name__ == "__main__":
    args = audited.arguments(__doc__, include_audit_only=False)
    main(args.proposal_cache, args.expanded_cache, args.funding_cache)
