"""Replay monthly four-hour recalibration using only earlier, separately settled contracts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_joint_price_and_win_replay as independent
import score_entry_binance_candle_two_leader_replay as leaders
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


RAW, REF, STUDY = independent.RAW, independent.reference, independent.STUDY
OUT = RAW.OUT.with_stem("score_entry_binance_candle_monthly_price_refresh_replay")
RECEIPTS = OUT.parent / ".cache/binance_monthly_price_refresh_receipts.json"
MODEL = "price_only"
VARIANTS = ("expanding_monthly_refresh", "six_month_price_and_cost_refresh")
CUTOFF = RAW.SCORE.REPLAY.BEFORE_2026
WINDOW = pd.DateOffset(months=6)
FIELDS = [*REF.FIELDS, *(f"{method}_{key}" for method in VARIANTS for key in ("verdict", "probability"))]


def sources():
    paths = {"reference_quotes_sha256": REF.OUT, "frozen_leaders_sha256": leaders.OUT, "raw_price_report_sha256": RAW.OUT}
    material = {key: path.read_bytes() for key, path in paths.items()}
    hashes = {key: sha256(blob).hexdigest() for key, blob in material.items()}
    book, identities, price = (json.loads(material[key]) for key in paths)
    if book["status"] != "settled" or identities["status"] != "settled" or price["status"] != "historical_validation":
        raise ValueError("The independent forecasts and original exact-price training must already be settled")
    if (identities["sources"]["reference_quotes_sha256"] != hashes["reference_quotes_sha256"]
            or any(price[key] != book[key] or identities[key] != book[key] for key in ("revision", "expanded_revision", *REF.COST))):
        raise ValueError("Use the same reserved identities, costs and original model training evidence")
    return book, identities, price, hashes


def update_archive(earlier_report, holdout):
    _, hashes, _, earlier, available = RAW.lag.admission.archive.priced_books()
    if any(earlier_report["sources"].get(key) != value for key, value in hashes.items()):
        raise ValueError("The confirmed exact paid archive must match the original raw price study")
    first = RAW.nomination_history(earlier)
    first = first.loc[(first.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(CUTOFF)]
    if RAW.SCORE.fit_receipt(first, CUTOFF) != earlier_report["prior_fit"]:
        raise ValueError("Preserve the original out-of-time 2025 nomination history")
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(CUTOFF)]
    update = RAW.price_targets(RAW.lag.nominate(RAW.lag.admission.snapshot(origin, available)))
    embargo = REF.inventory.prior.EXCLUSION.merge_windows(holdout[REF.WINDOW])
    eligible = REF.TOP.balanced.without_overlap(update, embargo)
    archive = pd.concat([first, eligible], ignore_index=True).sort_values("timestamp")
    if not archive.signal_at.is_unique or archive.timestamp.shift(-1).lt(archive.complete_at).any():
        raise ValueError("Each monthly fit must use distinct, non-overlapping paid windows")
    print("Available monthly updates", len(first), "earlier and", len(eligible), "later funded contracts", flush=True)
    return archive, {"prior_2025": len(first), "update_2026": len(eligible), "excluded_overlapping_holdout": len(update) - len(eligible)}, hashes


def closed_leader_inputs(identities, original, expanded, baseline, *, extra_measurements=None):
    frozen = leaders.verified_plan(identities, original, identities["sources"])
    use = frozen[[*REF.CLOCK, "contract", "ticker", "cohort"]]

    def supplemental(bars):
        base = REF.closed_inputs.measurements(bars)[["atr_pct"]]
        return base if extra_measurements is None else base.join(extra_measurements(bars), validate="one_to_one")

    features = STUDY.FRESH.score_features(use, use.iloc[:0][REF.CLOCK], since=REF.START, supplemental=supplemental)
    if (len(use) != len(features) or features.duplicated(REF.KEYS).any()
            or not pd.MultiIndex.from_frame(use[REF.KEYS]).isin(pd.MultiIndex.from_frame(features[REF.KEYS])).all()):
        raise ValueError("Rebuild exactly the two already sealed leaders without collecting future bars")
    return REF.leaders_from_features(features, expanded, baseline)


def closed_holdout(identities, original, expanded, baseline, price, *, extra_measurements=None):
    leaders = closed_leader_inputs(identities, original, expanded, baseline, extra_measurements=extra_measurements)
    offered = RAW.lag.nominate(leaders).set_index(REF.KEYS).sort_index()
    existing = original.set_index(REF.KEYS).sort_index()
    anchor = RAW.forecast(price["model"], offered, MODEL)
    components = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
    if (not anchor.index.equals(existing.index) or not anchor.verdict.eq(existing.verdict).all()
            or not np.allclose(anchor[components], existing[components], atol=1.e-9, rtol=0.)):
        raise ValueError("The tested contracts and original price probabilities must reproduce before monthly refitting")
    return offered


def monthly_input(archive, boundary):
    eligible = archive.loc[(archive.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(boundary)]
    return {VARIANTS[0]: eligible, VARIANTS[1]: eligible.loc[eligible.signal_at.ge(boundary - WINDOW)]}


def refit(archive, held, original):
    stamps, predictions = [], []
    for month, current in held.groupby("block_start", sort=True):
        if not month <= current.index.get_level_values("signal_at").min():
            raise ValueError("A monthly model must be available before the first reserved entry")
        note = {"fit_cutoff_kst": month.isoformat()}
        combined = original.loc[current.index].copy()
        for method, known in monthly_input(archive, month).items():
            sizes = known.price_sign.value_counts()
            if min(sizes.get(-1., 0), sizes.get(1., 0)) < MIN_CALIBRATION:
                raise ValueError("Both funded price directions need enough earlier observations for this refresh")
            fitted = RAW.fit(known, methods=(MODEL,))
            outcome = RAW.forecast(fitted, current, MODEL)
            combined[f"{method}_verdict"] = outcome.verdict
            combined[f"{method}_probability"] = outcome.probability
            note[method] = {**RAW.SCORE.fit_receipt(known, month), "settled_2026": int(known.signal_at.ge(CUTOFF).sum()),
                            "price_up": int(sizes.get(1., 0)), "price_down": int(sizes.get(-1., 0))}
        predictions.append(combined)
        stamps.append(note)
        print("Sealed", month.date(), ", later fit observations", note[VARIANTS[0]]["settled_2026"], flush=True)
    return pd.concat(predictions).sort_index().reset_index(), stamps


def seal(book, identities, earlier, forecasts, clocks, expanded, baseline, registered, hashes):
    archive, coverage, archive_hashes = update_archive(earlier, clocks)
    closed = closed_holdout(identities, forecasts, expanded, baseline, registered)
    predicted, updates = refit(archive, closed, forecasts.set_index(REF.KEYS))
    plan = STUDY.settlement.records(predicted, FIELDS)
    result = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)},
              "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "training_sources": archive_hashes, "training_coverage": coverage, "model_updates_by_month": updates,
              "original_calendar_sha256": book["seal_sha256"], "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "earlier_rules": {}, "variants": VARIANTS, "scope": (
                  "Freeze the same contract and four-hour timing. Refit its price sign and conditional funded score at each month start. "
                  "The two predeclared training windows compare all earlier settlements with the last six months. "
                  "None of the independent test windows can supply training labels, including later updates. "
                  "Use the original fixed 55-point floor and exact funding, fee and slippage for all outcomes.")}
    write_json(OUT, result)
    return result


def main():
    expanded, baseline, registered = REF.registered_models()
    book, identities, earlier, hashes = sources()
    if earlier["prior_fit"] != registered["metadata"]["training"]:
        raise ValueError("The earlier nomination training receipt differs from the registered control")
    clocks, forecasts = REF.verified_plan(book, registered, baseline)
    result = (json.loads(OUT.read_bytes()) if OUT.is_file() else
              seal(book, identities, earlier, forecasts, clocks, expanded, baseline, registered, hashes))
    recovered = independent.verified_plan(result, forecasts, hashes)
    if result["status"] != "settled":
        independent.settle(result, recovered, book, output=OUT, receipts=RECEIPTS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
