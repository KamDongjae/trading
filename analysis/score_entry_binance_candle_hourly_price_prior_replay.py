"""Test the broad hourly price prior on a separate exact-cost calendar."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_hourly_price_prior as hourly
import score_entry_binance_candle_joint_price_and_win_replay as replay
import score_entry_binance_candle_raw_direction_independent_calendar as reference
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


OUT = hourly.OUT.with_stem("score_entry_binance_candle_hourly_price_prior_replay")
RECEIPTS = OUT.parent / ".cache/binance_hourly_price_prior_replay_receipts.json"
VARIANTS = (hourly.PRIOR, hourly.ADAPTED)
FIELDS = [*reference.FIELDS, *(f"{name}_{field}" for name in VARIANTS for field in ("verdict", "probability"))]


def load_inputs():
    expanded, baseline, price = reference.registered_models()
    replay_bytes, model_bytes = reference.OUT.read_bytes(), hourly.OUT.read_bytes()
    book, training = json.loads(replay_bytes), json.loads(model_bytes)
    frozen = joblib.load(hourly.MODEL_PATH)
    if (book["status"] != "settled" or training["status"] != "historical_validation"
            or any(book[key] != training[key] for key in reference.COST)
            or training["exact_fit"] != price["metadata"]["training"] or frozen["evidence"]["exact_fit"] != training["exact_fit"]
            or sha256(frozen["model_bytes"]).hexdigest() != training["frozen_model_sha256"]):
        raise ValueError("The additional replay must use the verified cashflows and the same frozen earlier-only model")
    clocks, scores = reference.verified_plan(book, price, baseline)
    provenance = {"earlier_hourly_report_sha256": sha256(model_bytes).hexdigest(),
                  "reference_quotes_sha256": sha256(replay_bytes).hexdigest()}
    return book, training, expanded, baseline, price, clocks, scores, joblib.load(BytesIO(frozen["model_bytes"])), provenance


def seal(book, training, expanded, baseline, price, clocks, scores, fitted, provenance):
    keys = reference.KEYS
    named = reference.frozen_nominations(clocks, expanded, baseline).set_index(keys)
    archived = scores.set_index(keys)
    if not named.index.is_unique or not archived.index.is_unique or len(named) != len(archived) or not named.index.isin(archived.index).all():
        raise ValueError("Every replayed nomination must preserve the sealed clock and instrument")
    aligned = archived.reindex(named.index)
    existing = hourly.raw.forecast(price["model"], named, reference.paper.METHOD)
    predictions = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
    if (not existing.verdict.eq(aligned.verdict).all()
            or not np.allclose(existing[predictions], aligned[predictions], rtol=0., atol=1.e-9)):
        raise ValueError("The original pre-entry forecasts must reproduce before testing the new prior")
    for name in VARIANTS:
        estimate = hourly.score(fitted, named, name)
        aligned[f"{name}_verdict"] = estimate.verdict
        aligned[f"{name}_probability"] = estimate.probability
    plan = reference.STUDY.settlement.records(aligned.reset_index().sort_values("signal_at"), FIELDS)
    result = {**{key: book[key] for key in ("revision", "expanded_revision", *reference.COST)},
              "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": provenance,
              "original_calendar_sha256": book["seal_sha256"], "expanded_price_fit_sha256": training["frozen_model_sha256"],
              "plan": plan, "seal_sha256": reference.STUDY.proof_hash(plan), "earlier_rules": training["rules_from_2025"],
              "variants": VARIANTS,
              "scope": "Frozen hourly prior and earlier-only exact cost model. Test the same contract and clock as the existing price score. "
                       "Forecasts were sealed before requesting any additional quotes. Only earlier criteria are used for confirmation."}
    write_json(OUT, result)
    print("Sealed hourly-price estimates on unchanged clocks", len(aligned), flush=True)
    return result


def check_hourly_proxy(scored, book):
    exact = pd.DataFrame(book["new_exact_receipts"])
    exact["signal_at"] = pd.to_datetime(exact.signal_at, format="ISO8601")
    quoted = scored[[*reference.KEYS, "ticker"]].merge(exact[[*reference.KEYS, "price_sign"]],
                                                       on=reference.KEYS, validate="one_to_one")
    root = reference.CATALOG.parent

    def compare(item):
        ticker, rows = item
        bars = hourly.dense.market.bars(root / f"binance_{ticker}_1h.csv")
        start = rows.signal_at
        end = start + 3 * hourly.dense.HOUR
        hourly_move = bars.close.reindex(end).to_numpy() / bars.open.reindex(start).to_numpy() - 1.
        contiguous = np.isfinite([bars.close.reindex(start + offset * hourly.dense.HOUR).to_numpy() for offset in range(4)]).all(axis=0)
        usable = contiguous & np.isfinite(hourly_move) & (np.abs(hourly_move) > hourly.raw.FLAT_TOLERANCE) & rows.price_sign.ne(0).to_numpy()
        same = np.sign(hourly_move[usable]) == rows.price_sign.to_numpy()[usable]
        return int(usable.sum()), int(same.sum())

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(compare, quoted.groupby("ticker", sort=False)))
    compared, agreed = (sum(count[index] for count in counts) for index in (0, 1))
    return {"exact_quotes": len(quoted), "nonflat_comparable": compared, "direction_agreement": agreed,
            "direction_agreement_pct": 100. * agreed / compared if compared else None}


def main():
    book, training, expanded, baseline, price, clocks, scores, fitted, provenance = load_inputs()
    result = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(book, training, expanded, baseline, price, clocks, scores, fitted, provenance)
    scored = replay.verified_plan(result, scores, provenance)
    if result["status"] != "settled":
        result["hourly_proxy_agreement"] = check_hourly_proxy(scored, book)
        replay.settle(result, scored, book, output=OUT, receipts=RECEIPTS)


if __name__ == "__main__":
    main()
