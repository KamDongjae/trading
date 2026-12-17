"""Prioritize larger hourly direction errors and test on exact funded positions."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from register_binance_wide_vintage_consensus_paper import match
import score_entry_binance_candle_wide_horizon_vintage as vintage
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


WIDE, REF, STUDY, CROSS, REPLAY = vintage.WIDE, vintage.REF, vintage.STUDY, vintage.CROSS, vintage.REPLAY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_payoff_direction")
BASE = vintage.CURRENT
CONTROL = "unweighted_direction_only_calibrated"
PAID = "payoff_weighted_direction_only_calibrated"


def regret_weights(rows):
    gap = rows.net_LONG.sub(rows.net_SHORT).abs()
    scale = float(gap.quantile(.90))
    if not np.isfinite(gap).all() or not np.isfinite(scale) or scale <= 0.:
        raise ValueError("Earlier training requires finite paid outcomes and a positive payoff-gap scale")
    attributable = rows.move4.ne(0.)
    bonus = (gap / scale).clip(upper=1.).where(attributable, 0.)
    clock_weight = 1. / rows.groupby("clock").ticker.transform("size")
    weight = clock_weight * (1. + 2. * bonus)
    # Match the existing classifier's total effective weight while keeping large errors influential.
    return weight / weight.mean(), scale


def nonflat(up, down):
    mass = up + down
    if not np.isfinite(mass).all() or not mass.gt(0.).all():
        raise ValueError("The price forecast must support a finite non-flat outcome")
    return up / mass


def calibrate(history, side_up):
    if (history.empty or not history.signal_at.ge(WIDE.WIDE_END).all()
            or not (history.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(WIDE.replay.START).all()):
        raise ValueError("Restore physical probabilities only on 2025 labels ready before held-out forecasts")
    moved = history.price_sign.ne(0.)
    return WIDE.temperature(history.loc[moved].assign(probability=side_up.loc[moved], logged_net=history.loc[moved, "price_sign"]))


def forecast(rows, control, conditional_up, fitted):
    moving_mass = control.up + control.down
    up = moving_mass * WIDE.adjust(conditional_up, fitted)
    down = moving_mass - up
    hurdle_up = control.long_net_win.div(control.up.where(control.up.gt(0.))).fillna(0.)
    hurdle_down = control.short_net_win.div(control.down.where(control.down.gt(0.))).fillna(0.)
    return vintage.choose(rows, pd.DataFrame({"up": up, "down": down, "long_net_win": up * hurdle_up,
                                               "short_net_win": down * hurdle_down}, index=rows.index))


def fit(source, baseline, original_fit):
    panel, training_hashes, _ = WIDE.build_panel(WIDE.replay.HISTORY)
    end = (panel.clock.max() + 24 * WIDE.HOUR).isoformat()
    if len(panel) != original_fit["rows"] or end != original_fit["latest_24h_label_kst"]:
        raise ValueError("The larger-payoff direction fit must preserve the original training population")
    relevant = source.loc[source.signal_at.ge(WIDE.WIDE_END)].copy()
    featured, input_hashes = WIDE.replay.attach(relevant)
    if not relevant.index.equals(featured.index):
        raise ValueError("All eligible earlier and held contracts require the same closed inputs")
    old = featured.loc[featured.signal_at.lt(WIDE.replay.START)
                       & (featured.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(WIDE.replay.START)]
    held = featured.loc[featured.signal_at.ge(WIDE.replay.START)]
    weight, scale = regret_weights(panel)
    direction = np.sign(panel.move4)
    if set(direction) != {-1., 0., 1.}:
        raise ValueError("The full training grid must include all price-direction labels")
    with threadpool_limits(limits=2):
        model = WIDE.cross.model().fit(panel[WIDE.INPUTS].astype("float32"), direction, sample_weight=weight)
        control = vintage.directional_prices(baseline, featured)
        down, _, up = model.predict_proba(featured[WIDE.INPUTS].astype("float32")).T
    unweighted = nonflat(control.up, control.down)
    weighted = nonflat(pd.Series(up, index=featured.index), pd.Series(down, index=featured.index))
    estimates = {BASE: vintage.choose(held, control.loc[held.index])}
    restored = {}
    for method, signal in ((CONTROL, unweighted), (PAID, weighted)):
        adjusted = calibrate(old, signal.loc[old.index])
        estimates[method] = forecast(held, control.loc[held.index], signal.loc[held.index], adjusted)
        restored[method] = adjusted
    fit_info = {**original_fit, "proxy_payoff_gap_90_pct_points": scale, "calibration_positions": len(old),
                "last_calibration_receipt_kst": (old.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "price_calibrations": restored}
    return estimates, fit_info, training_hashes, input_hashes


def main():
    source, baseline, terms, hashes, _ = vintage.sources()
    past_bytes = vintage.OUT.read_bytes()
    past = json.loads(past_bytes)
    panel = json.loads(WIDE.OUT.read_bytes())
    if (past["status"] != "historical_validation" or past["sources"] != hashes
            or past["current_model_revision"] != baseline["metadata"]["revision"]
            or STUDY.proof_hash(past["plan"]) != past["seal_sha256"]
            or STUDY.proof_hash(past["evidence"]) != past["evidence_sha256"]
            or STUDY.proof_hash(panel["plan"]) != panel["seal_sha256"]
            or any(past[key] != value or panel[key] != value for key, value in terms.items())):
        raise ValueError("Weight the original hourly training and settle the same previously verified exact validation contracts")
    manifest = {**hashes, vintage.OUT.name: sha256(past_bytes).hexdigest()}
    held = source.loc[source.signal_at.ge(WIDE.replay.START)]
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != manifest or any(report[key] != value for key, value in terms.items())
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
            raise ValueError("Use the same frozen direction predictions and exact source receipts when refreshing evidence")
        estimates = {name: WIDE.rate_plan(rows, held, REF.KEYS) for name, rows in report["plan"].items()}
    else:
        estimates, info, training, features = fit(source, baseline, panel["wide_fit"])
        fields = [*REF.KEYS, "market_regime", "cohort", "verdict", "price_up_probability", "price_down_probability",
                  "signed_strength", "probability", "passes_loss_gate"]
        forecasts = {name: CROSS.RECORD(rows, fields) for name, rows in estimates.items()}
        report = {**terms, "sources": manifest, "baseline_revision": baseline["metadata"]["revision"], "fit": info,
                  "training_hourly_sha256": training, "offer_hourly_sha256": features,
                  "plan": forecasts, "seal_sha256": STUDY.proof_hash(forecasts)}
    match(estimates[BASE], past["plan"][BASE])
    phase = held.signal_at.dt.hour % 4
    groups = {"all": held, **dict(tuple(held.groupby("cohort"))), "paper_clock_offset": held.loc[phase.eq(3)],
              "extension_paper_clock_offset": held.loc[phase.eq(3) & held.cohort.eq("unused_extension")]}
    payoff_gap = held.long_net_pct.sub(held.short_net_pct).abs()
    high = payoff_gap.ge(report["fit"]["proxy_payoff_gap_90_pct_points"])
    evidence = {}
    for name, rows in groups.items():
        forecasts = {arm: entries.loc[rows.index] for arm, entries in estimates.items()}
        fixed = forecasts[BASE]
        selected = REPLAY.entries(fixed)
        reference = fixed.direction_hit
        summaries = vintage.summarize(rows, forecasts, separate=BASE)
        for arm, summary in summaries.items():
            offers = forecasts[arm]
            actual_direction = offers.direction_hit
            mistakes = ~actual_direction & high.loc[rows.index]
            sample = offers.loc[selected.index]
            summary.update(price_misses_corrected_vs_base=int((actual_direction & ~reference).sum()),
                           price_hits_lost_vs_base=int((~actual_direction & reference).sum()),
                           large_payoff_gap_wrong_directions=int(mistakes.sum()),
                           payoff_gap_on_those_wrong_directions_pct_points=float(payoff_gap.loc[rows.index][mistakes].sum()),
                           original_admitted_clocks={"settled": observed_target(sample.net_pct),
                               "direction_changes": int(sample.verdict.ne(selected.verdict).sum()),
                               "net_delta_pct_points": float((sample.net_pct - selected.net_pct).sum())})
        evidence[name] = summaries
    frames = {name: REPLAY.admission_frames(held, rows) for name, rows in estimates.items()}
    adaptive = {calendar: WIDE.replay.archive.PARENT.walk.observe(frames, calendar, cross_calendar=True,
                                                                   cuts=WIDE.replay.archive.PARENT.policy.CUTS)
                for calendar in ("reserved_followup", "unused_extension")}
    result = {"outcomes": evidence, "six_hour_rules": adaptive}
    write_json(OUT, {**report, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": result, "evidence_sha256": STUDY.proof_hash(result)})
    for label in ("all", "unused_extension", "extension_paper_clock_offset"):
        for arm, row in evidence[label].items():
            counts = row["admitted_at_55"]
            print(label, arm, row["price_hits"], "direction hits;", row["large_payoff_gap_wrong_directions"], "large mistakes;",
                  counts["wins"], "/", counts["n"], "paid wins;", round(counts["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
