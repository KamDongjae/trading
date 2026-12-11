"""Estimate conditional payoff sizes on the verified Bitcoin-adjusted entry score."""
from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_asymmetric_payoff as payoff
import score_entry_binance_candle_funded_btc_asymmetry as btc
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


JOINT, ORIGIN, AUDIT = btc.JOINT, btc.ORIGIN, btc.JOINT.AUDIT
OUT = btc.OUT.with_stem("score_entry_binance_candle_funded_btc_payoff")
ARMS = {"volatility": (False, False), "hourly_tails": (True, False), "tails_and_btc_residual": (True, True)}
RANK_CONTEXT = ("cohort", "market_regime", "verdict")
BTC_SCORE = partial(btc.design, fields=btc.MODES["pooled_beta"])
SIZE_CONTROL = "tails_and_btc_residual"
BIAS_ADJUSTED = "prior_magnitude_calibration"


def inputs():
    published = btc.OUT.read_bytes()
    report = json.loads(published)
    exact, settings, sources = payoff.inputs()
    if sources != report["sources"] or any(report[key] != value for key, value in settings.items()):
        raise ValueError("The Bitcoin scores and payoff sizes must refer to the same funded settlements")
    features = pd.DataFrame(report["hourly_features"])
    for key in ("signal_at", "latest_beta_hour", "latest_signal_hour"):
        features[key] = pd.to_datetime(features[key], format="ISO8601")
    joined = exact.merge(features, on=["signal_at", "contract"], validate="one_to_one")
    if (len(joined) != len(features) or not joined.latest_beta_hour.le(joined.signal_at - 4 * btc.HOUR).all()
            or not joined.latest_signal_hour.eq(joined.signal_at).all()):
        raise ValueError("The payoff model needs the originally verified pre-entry Bitcoin features")
    return joined, settings, sources, report, sha256(published).hexdigest()


def sizes_design(rows, use_tails, *, use_btc):
    controls = payoff.design(rows, use_tails)
    if not use_btc:
        return controls
    direction = np.where(rows.direction.eq("LONG"), 1., -1.)
    residual = rows.pooled_residual.clip(-4., 4.).to_numpy() / 4.
    acceleration = rows.split_acceleration.clip(-4., 4.).to_numpy() / 4.
    return np.column_stack([controls, direction * residual, np.abs(residual), direction * acceleration, np.abs(acceleration)])


def fit(tape, cutoff):
    previous = AUDIT.recent(tape.loc[tape.cohort.isin(ORIGIN.TRAIN)], cutoff)
    probability, _ = btc.ordered.fit(previous, 0., design_fn=BTC_SCORE)
    both_sides = payoff.directions(previous)
    sizes = {arm: payoff.fit(both_sides, "side_specific_tails" if with_tails else "symmetric_volatility",
                            design_fn=partial(sizes_design, use_btc=with_btc))
             for arm, (with_tails, with_btc) in ARMS.items()}
    last = previous.complete_at.max()
    return probability, sizes, {"prior_distinct_clocks": len(previous),
                                "last_settled_fit_kst": last.isoformat() if pd.notna(last) else None}


def predict(offers, probability_fit, size_fits):
    probabilistic = btc.ordered.score(offers, probability_fit, "pooled_beta", design_fn=BTC_SCORE)
    same_side_probability = probabilistic.p_calibrated_long.where(offers.verdict.eq("LONG"), probabilistic.p_calibrated_short)
    # Size features use the same original probability head in training and prediction.
    source = payoff.directions(offers)
    source = source.loc[source.direction.eq(source.verdict)].sort_values("timestamp")
    source = source.set_index("timestamp", drop=False).rename_axis("clock_key")
    scores = pd.Series(same_side_probability.to_numpy(), index=offers.timestamp).reindex(source.index)
    heads = probabilistic.set_index("timestamp")[["p_calibrated_long", "p_calibrated_short"]].rename(
        columns={"p_calibrated_long": "btc_long_probability", "p_calibrated_short": "btc_short_probability"})
    source = source.join(heads, validate="one_to_one")
    arms = {}
    for arm, (with_tails, with_btc) in ARMS.items():
        models = size_fits[arm]
        gain, loss = np.full(len(source), np.nan), np.full(len(source), np.nan)
        if models is not None:
            matrix = sizes_design(source, with_tails, use_btc=with_btc)
            gain, loss = (model.predict(matrix) * source.scale.to_numpy() for model in models)
        expected = scores * gain - (1. - scores) * loss
        arms[arm] = source.assign(probability=scores, expected_gain=gain, expected_loss=loss, expected_net=expected)
    return arms


def forecasts(tape, monthly_windows, frozen_windows):
    fitted = {cutoff: fit(tape, cutoff) for cutoff in sorted(set(monthly_windows) | set(frozen_windows))}

    def collect(windows):
        batches = [predict(offers, *fitted[cutoff][:2]) for cutoff, offers in windows.items()]
        return {arm: pd.concat([batch[arm] for batch in batches]).sort_index() for arm in ARMS}

    return collect(monthly_windows), collect(frozen_windows), {key.isoformat(): item[2] for key, item in fitted.items()}


def size_multipliers(history):
    ratios = {}
    for sign, field in (("gain", "expected_gain"), ("loss", "expected_loss")):
        usable = history.loc[history.net_pct.gt(0.).eq(sign == "gain")].dropna(subset=[field])
        for state in JOINT.CALIBRATION.STATES:
            for side in ("LONG", "SHORT"):
                same = usable.verdict.eq(side)
                local = usable.loc[same & usable.market_regime.eq(state)]
                peers = usable.loc[same & usable.market_regime.ne(state)]
                if peers.empty:
                    peers = usable
                multiplier = 1.
                if len(peers):
                    actual = local.net_pct.abs().sum() + MIN_CALIBRATION * peers.net_pct.abs().mean()
                    modeled = local[field].sum() + MIN_CALIBRATION * peers[field].mean()
                    multiplier = float(actual / modeled)
                ratios[state, side, sign] = {"factor": multiplier, "local_clocks": len(local), "peer_clocks": len(peers)}
    return ratios


def calibrate_sizes(history, forecasts, windows):
    eligible = history.loc[history.cohort.isin(ORIGIN.TRAIN) & history.probability.ge(TARGET)]
    rated, receipts = [], {}
    for cutoff, offers in windows.items():
        prior = AUDIT.recent(eligible, cutoff)
        ratios = size_multipliers(prior)
        forecast = forecasts.loc[offers.timestamp].copy()
        context = list(forecast[["market_regime", "verdict"]].itertuples(index=False, name=None))
        gain = forecast.expected_gain * [ratios[state, side, "gain"]["factor"] for state, side in context]
        loss = forecast.expected_loss * [ratios[state, side, "loss"]["factor"] for state, side in context]
        rated.append(forecast.assign(expected_gain=gain, expected_loss=loss,
                                     expected_net=forecast.probability * gain - (1. - forecast.probability) * loss))
        last = prior.complete_at.max()
        receipts[cutoff.isoformat()] = {"last_settled_fit_kst": last.isoformat() if pd.notna(last) else None,
                                        "ratios": {"/".join(key): value for key, value in ratios.items()}}
    return pd.concat(rated).sort_index(), receipts


def expectancy_error(rows):
    if rows.empty:
        return None
    labeled_sizes = rows.expected_gain.where(rows.net_pct.gt(0.), -rows.expected_loss)
    return {"forecast_mean_net_pct": float(rows.expected_net.mean()), "realized_mean_net_pct": float(rows.net_pct.mean()),
            "win_probability_error_pct": float((rows.expected_net - labeled_sizes).mean()),
            "conditional_size_error_pct": float((labeled_sizes - rows.net_pct).mean())}


def assess(rows):
    eligible = rows.loc[rows.probability.ge(TARGET)]
    rated = eligible.dropna(subset=["expected_net"])
    stopped = rated.loc[rated.net_pct.le(0.)]
    retained = payoff.liquidity.matched_rank(rated, "expected_net", .75)
    positive = rated.loc[rated.expected_net.gt(0.)]
    return {"btc_55_baseline": AUDIT.quality(eligible), "scored_at_55": len(rated),
            "conditional_loss_error_pct": float((stopped.expected_loss + stopped.net_pct).abs().mean()) if len(stopped) else None,
            "positive_expectation_error": expectancy_error(positive), "all_above_55_expectation_error": expectancy_error(rated),
            "fixed_btc_score_order": JOINT.concordance(eligible, RANK_CONTEXT),
            "expected_net_score_order": JOINT.concordance(rated.assign(probability=rated.expected_net), RANK_CONTEXT),
            "positive_expectation": payoff.compare(eligible, positive),
            "retain_75_pct_per_context": payoff.compare(eligible, retained)}


def prior_rules(monthly, test):
    positions, chronology = [], {}
    for month, offered in test.groupby("block_start", sort=True):
        before = {name: AUDIT.recent(frame.loc[frame.cohort.isin(ORIGIN.TRAIN) & frame.probability.ge(TARGET)], month)
                  for name, frame in monthly.items()}
        context_rules = {}
        for (state, side), rows in offered.groupby(["market_regime", "verdict"]):
            approved = []
            for name, history in before.items():
                pool = history.loc[history.market_regime.eq(state) & history.verdict.eq(side)]
                selected = pool.loc[pool.expected_net.gt(0.)]
                if len(selected) < MIN_CALIBRATION or selected.block_start.nunique() < 3:
                    continue
                result = payoff.compare(pool, selected)
                if (result["passes_profit_win_floor_and_month_omissions"] and result["net_improves_after_each_month_omission"]
                        and JOINT.concordance(pool.assign(probability=pool.expected_net), RANK_CONTEXT)["ordering_supported"]):
                    lowest = min(metric["net_delta_pct"] for metric in result["omit_each_month"].values())
                    approved.append((lowest, len(selected), name))
            rule = max(approved)[-1] if approved else None
            if rule is not None:
                candidates = monthly[rule].reindex(rows.index)
                positions.append(candidates.loc[candidates.probability.ge(TARGET) & candidates.expected_net.gt(0.)])
            context_rules[f"{state}/{side}"] = rule
        last = before["volatility"].complete_at.max()
        chronology[month.isoformat()] = {"latest_eligible_exit_kst": last.isoformat() if pd.notna(last) else None,
                                        "rules": context_rules}
    return (pd.concat(positions) if positions else test.iloc[:0]), chronology


def run():
    tape, settings, refs, original, digest = inputs()
    cutoff = ORIGIN.BEFORE_2026
    windows = {ORIGIN.BEFORE_2025: tape.loc[tape.cohort.isin(ORIGIN.new_year.NEW.values())],
               cutoff: tape.loc[tape.signal_at.ge(cutoff)]}
    monthly_windows = dict(iter(tape.groupby("block_start")))
    with threadpool_limits(limits=1, user_api="blas"):
        monthly, frozen, fit_clocks = forecasts(tape, monthly_windows, windows)
    frozen[BIAS_ADJUSTED], frozen_size_fits = calibrate_sizes(monthly[SIZE_CONTROL], frozen[SIZE_CONTROL], windows)
    monthly[BIAS_ADJUSTED], monthly_size_fits = calibrate_sizes(monthly[SIZE_CONTROL], monthly[SIZE_CONTROL], monthly_windows)
    sample = frozen["volatility"]
    after = sample.signal_at.ge(cutoff)
    primary = after & sample.cohort.isin(btc.SELECT.frontier.INDEPENDENT)
    extension = sample.cohort.str.startswith("new_quote_")
    scopes = {"independent_2025": ~after, "independent_2026": primary, "quote_extension_2026": extension,
              "combined_independent_2026": primary | extension}
    combined = sample.loc[scopes["combined_independent_2026"] & sample.probability.ge(TARGET)]
    declared = original["results"]["combined_independent_2026"]["methods"]["pooled_beta"]["same_original_direction_above_55"]["selected"]["verified"]
    actual = AUDIT.quality(combined)["verified"]
    if not all(np.isclose(actual[k], declared[k], atol=1e-10, rtol=0.) for k in ("n", "wins", "sum_net_pct")):
        raise ValueError("The published 2026 Bitcoin-score positions must reproduce before applying payoff filters")
    results = {scope: {arm: assess(rows.loc[mask]) for arm, rows in frozen.items()} for scope, mask in scopes.items()}
    for scope, trials in results.items():
        print(scope, {arm: (stats["positive_expectation"]["selected"]["verified"]["n"],
                            stats["positive_expectation"]["selected"]["verified"]["wins"],
                            round(stats["positive_expectation"]["selected"]["verified"]["sum_net_pct"], 3))
                      for arm, stats in trials.items()}, flush=True)
    observed = monthly["volatility"].loc[sample.loc[scopes["combined_independent_2026"]].index]
    adapted, decisions = prior_rules(monthly, observed)
    fields = ["signal_at", "timestamp", "complete_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
              "expected_gain", "expected_loss", "expected_net"]
    details = {arm: JOINT.transfer.settlement.records(rows.loc[rows.probability.ge(TARGET)], fields) for arm, rows in frozen.items()}
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": refs, "btc_report_sha256": digest,
                     "score_floor": TARGET, "fit_clocks": fit_clocks, "results": results,
                     "prior_magnitude_fit": {"frozen": frozen_size_fits, "monthly": monthly_size_fits},
                     "combined_2026_by_regime": {state: {arm: assess(rows.loc[rows.market_regime.eq(state) & scopes["combined_independent_2026"]])
                                                            for arm, rows in frozen.items()} for state in JOINT.CALIBRATION.STATES},
                     "monthly_policy": payoff.compare(observed.loc[observed.probability.ge(TARGET)], adapted),
                     "monthly_rules": decisions, "predictions_at_or_above_55": details,
                     "protocol": ("Freeze the Bitcoin-adjusted win probability and existing directions before changing payoff estimates. "
                                  "Use the original score heads, closed volatility, historical tails and the pre-entry Bitcoin residual as "
                                  "conditional size inputs. Estimate gains and losses separately using prior paid outcomes. Test a correction "
                                  "based on earlier out-of-time size forecasts, with sparse contexts shrunk toward peer ratios. Preserve the 55% "
                                  "score floor, original costs and fixed four-hour outcomes. Compare positive expectancy and fixed retention "
                                  "at matched month, regime, side and cohort counts. Monthly selection can use earlier non-test settlements only.")})


if __name__ == "__main__":
    run()
