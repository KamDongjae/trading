"""Train an independent LONG win score, calibrate it on exact funding, then hold out all 2026 fills."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_paired_dependence as paired
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


HOLDOUT, AUDIT = paired.holdout, paired.AUDIT
OUT = paired.OUT.with_stem("score_entry_binance_candle_funded_long_specialist")
CALIBRATION = pd.Timestamp("2025-07-01")
KEY = ["signal_at", "contract"]
CUTS = (.40, .45, .50, TARGET)
DIRECTIONAL = ("existing_long", "signed_strength")


def design(proposals):
    native = proposals.verdict.map({"LONG": 1., "SHORT": -1.})
    if native.isna().any() or not proposals.atr_pct.gt(0.).all():
        raise ValueError("LONG feature orientation requires a known origin and positive ATR")
    raw = proposals.p_native.where(native.gt(0.), proposals.p_reverse)
    return pd.DataFrame({"existing_long": raw, "signed_strength": native * (proposals.signal_strength / 5.).clip(0., 2.),
                         "signed_relative_four_atr": (native * proposals.relative4 / proposals.atr_pct).clip(-5., 5.),
                         "only_asset_prefill_atr": ((proposals.prefill_move_pct - proposals.prefill_market_pct) / proposals.atr_pct).clip(-3., 3.),
                         "long_adverse_wick": proposals.long_wick_to_atr.clip(0., 3.), "atr_risk": proposals.atr_pct,
                         "log_volume": np.log1p(proposals.volume_ratio.clip(0., 20.)),
                         **{state: proposals.market_regime.eq(state).astype(float) for state in paired.STATES}},
                        index=proposals.index)


def proxy_fit(rows):
    values = design(rows)
    weights = 1. / rows.groupby("signal_at").signal_at.transform("size")
    options = {"max_iter": 65, "max_leaf_nodes": 6, "min_samples_leaf": 40, "l2_regularization": 12.,
               "learning_rate": .05, "early_stopping": False, "random_state": 17}
    model = HistGradientBoostingClassifier(**options, monotonic_cst=[int(key in DIRECTIONAL) for key in values])
    return model.fit(values, rows.long_return.gt(0.), sample_weight=weights)


def proxy_score(rows, features, model):
    visible = features.merge(rows[KEY], on=KEY, how="inner", validate="many_to_one")
    joined = rows.merge(visible, on=KEY, how="left", validate="one_to_one")
    values = joined[features.columns.difference(KEY, sort=False)]
    if not np.allclose(joined.p_long, joined.existing_long, rtol=0., atol=1e-12):
        raise ValueError("The exact outcome must attach to its original LONG score and contract")
    predicted = model.predict_proba(values)[:, 1]
    for key in DIRECTIONAL:
        raised = values.assign(**{key: values[key] + .01})
        if (model.predict_proba(raised)[:, 1] < predicted - 1e-12).any():
            raise ValueError(f"A stronger {key} cannot lower the LONG win score")
    return joined.assign(proxy_long=predicted)


def money_adjusted(history, offers):
    model = HOLDOUT.model
    earlier = history.assign(direction_prior=history.proxy_long.clip(.025, .975), long_won=history.long_net.gt(0.))
    fitted, receipt = model.fit(earlier, "long_won", context=False)
    current = offers.assign(direction_prior=offers.proxy_long.clip(.025, .975))
    before = model.design(current, "long_won", context=False).to_numpy()
    return offers.assign(funded_long=expit(before @ fitted)), receipt


def evidence(rows, score):
    actions = rows.assign(verdict="LONG", probability=rows[score], net_pct=rows.long_net)
    exact = actions.dropna(subset=["net_pct"])
    booked = HOLDOUT.model.allocate(actions)
    return {"highest_score_per_clock": HOLDOUT.costs.robust(booked),
            "funded_win_score_order": score_win_order(exact, "probability", ("block_start", "market_regime")),
            "brier": float((exact.probability - exact.net_pct.gt(0.)).pow(2).mean()),
            "cutoff_arms": {str(cut): HOLDOUT.costs.robust(booked.loc[booked.probability.ge(cut)]) for cut in CUTS},
            "highest_score_by_regime": {state: HOLDOUT.costs.robust(part) for state, part in booked.groupby("market_regime")}}


def long_opportunity(scored):
    complete = scored.long_net.notna().groupby(scored.signal_at).transform("all")
    priced = scored.loc[complete]
    clocks = priced.groupby(["market_regime", "signal_at"], as_index=False).long_net.max()
    groups = {**{state: rows for state, rows in clocks.groupby("market_regime")}, "all": clocks}
    return {state: {"exact_paired_clocks": len(rows), "either_long_won": int(rows.long_net.gt(0.).sum()),
                    "best_of_two_clock_win_pct": float(100. * rows.long_net.gt(0.).mean()) if len(rows) else None}
            for state, rows in groups.items()}


def main(args):
    training, validation, refs, pricing = paired.load_panels(args)
    source = json.loads(paired.OUT.read_bytes())
    if refs != source["references"]:
        raise ValueError("The score test must use the same verified funded panel")
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    archive = pd.concat([HOLDOUT.paired.OVERLAP.cached_proposals(args.expanded_cache, year, checksums)["proposals"]
                         for year in range(2023, 2027)], ignore_index=True)
    train = archive.loc[(archive.complete_at + AUDIT.SETTLEMENT_LAG).lt(CALIBRATION)]
    exact = training.loc[training.signal_at.ge(CALIBRATION)].dropna(subset=["long_net"])
    if not train.signal_at.lt(CALIBRATION).all() or not exact.signal_at.ge(CALIBRATION).all():
        raise ValueError("Price-proxy training and exact money calibration must occupy different dates")
    if exact.empty:
        raise ValueError("The independent funding calibration requires priced outcomes before 2026")
    feature_frame = pd.concat([archive[KEY], design(archive)], axis=1)
    with threadpool_limits(limits=2):
        model = proxy_fit(train)
        calibration = proxy_score(exact, feature_frame, model)
        results, receipts, opportunity = {}, {}, {}
        for name, tape in validation.items():
            estimated = proxy_score(tape, feature_frame, model)
            scored, receipts[name] = money_adjusted(calibration, estimated)
            results[name] = {field: evidence(scored, field) for field in ("p_long", "proxy_long", "funded_long")}
            opportunity[name] = long_opportunity(scored)
    write_json(OUT, {"references": refs, **pricing, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "price_proxy_before_kst": CALIBRATION.isoformat(), "price_proxy_candidates": len(train),
                     "price_proxy_latest_exit_kst": train.complete_at.max().isoformat(),
                     "exact_calibration_before_kst": HOLDOUT.HOLDOUT.isoformat(), "funded_calibration_candidates": len(exact),
                     "funded_calibration_receipts": receipts, "results": results, "long_opportunity_in_hindsight": opportunity,
                     "protocol": ("Fit a LONG-specific price-cost outcome classifier on both contract origins before July 2025. "
                         "Check that stronger LONG evidence never reduces the score while keeping other features fixed. Calibrate separately "
                         "on exact USD-M funding from the following months without fitting on any 2026 outcome. Reserve one four-hour position "
                         "per clock. Compare the old LONG score, the new independent rank and its funded calibration on both untouched-by-training calendars.")})
    print("LONG proxy training and separate funded calibration", len(train), len(exact), flush=True)


if __name__ == "__main__":
    main(paired.argument_parser(__doc__).parse_args())
