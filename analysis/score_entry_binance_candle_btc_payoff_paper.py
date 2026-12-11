"""Observe BTC-adjusted scores on the same sealed and funded paper positions."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_btc_direction_paper as direction
import score_entry_binance_candle_funded_btc_payoff as model
import score_entry_binance_candle_funding_paper_costs as funding
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, score_win_order


PLAN = ROOT / "results/.cache/binance_btc_payoff_paper.joblib"
COSTS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
HOURS = model.btc.LOOKBACK + 5
MIN_HOURS = model.btc.MIN_HOURS + 5
RULE = "btc_adjusted_probability_and_past_calibrated_payoff"
SCHEMA = """
CREATE TABLE IF NOT EXISTS btc_payoff_paper_forecast (
    revision TEXT NOT NULL,
    baseline_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('LONG', 'SHORT')),
    btc_probability REAL NOT NULL CHECK (btc_probability BETWEEN 0 AND 1),
    expected_gain REAL NOT NULL CHECK (expected_gain >= 0),
    expected_loss REAL NOT NULL CHECK (expected_loss >= 0),
    expected_net REAL NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (baseline_revision, signal_at) REFERENCES calibrated_paper_signal(revision, signal_at),
    CHECK (sealed_at >= signal_at)
);
""" + direction.SCHEMA


def load(base, path=PLAN):
    if not path.is_file():
        return None
    plan = joblib.load(path)
    metadata = plan["metadata"]
    if (metadata["baseline_revision"] != base["revision"] or metadata["score_floor"] != base["score_floor"]
            or metadata["rule"] != RULE or any(metadata[key] != base[key] for key in COSTS)):
        raise ValueError("The BTC paper trial must use the original paper model and identical costs")
    return plan


def register(base, path=PLAN):
    if path.is_file():
        return load(base, path)
    from score_entry_binance_candle_funded_btc_payoff_holdout import OUT as holdout_report

    historical = model.OUT.read_bytes()
    replay = json.loads(historical)
    independent = holdout_report.read_bytes()
    evidence = json.loads(independent)
    if (evidence["status"] != "settled" or evidence["prior_btc_payoff_report_sha256"] != sha256(historical).hexdigest()
            or base["score_floor"] != TARGET or any(replay[key] != base[key] for key in COSTS)):
        raise ValueError("The paper trial requires the sealed replay, original probability floor and original fees")
    tape, costs, refs, _, source = model.inputs()
    if (source != replay["btc_report_sha256"] or refs != replay["sources"]
            or any(costs[key] != base[key] for key in COSTS)):
        raise ValueError("The BTC paper fit must reproduce the original research archive")
    before = model.ORIGIN.BEFORE_2026
    with threadpool_limits(limits=1, user_api="blas"):
        probability, sizes, proof = model.fit(tape, before)
    frozen = replay["prior_magnitude_fit"]["frozen"][before.isoformat()]
    if (proof != replay["fit_clocks"][before.isoformat()] or model.SIZE_CONTROL not in sizes or sizes[model.SIZE_CONTROL] is None
            or frozen["last_settled_fit_kst"] is None or frozen["last_settled_fit_kst"] >= before.isoformat()):
        raise ValueError("The previous funded training and magnitude calibration must reproduce before registration")
    multipliers = {key: data["factor"] for key, data in frozen["ratios"].items()}
    metadata = {**{key: base[key] for key in COSTS}, "baseline_revision": base["revision"], "score_floor": TARGET,
                "rule": RULE, "btc_payoff_sha256": sha256(historical).hexdigest(), "holdout_sha256": sha256(independent).hexdigest(),
                "trained_before_kst": before.isoformat(), **proof}
    metadata["revision"] = joblib.hash((metadata, probability, sizes, multipliers))
    metadata["registered_at_kst"] = kst_now().isoformat()
    storage.save_once(path, {"metadata": metadata, "probability": probability, "sizes": sizes, "multipliers": multipliers})
    return load(base, path)


def predict(plan, parent, signal, read_hours):
    asset = read_hours(parent.contract, signal)
    market = asset if parent.contract == "BTCUSDT" else read_hours("BTCUSDT", signal)
    btc = model.btc
    aligned = btc.conjoined(btc.residual.close_returns(asset), btc.residual.close_returns(market))
    features = btc.inputs_at(aligned, signal)
    if features is None or features["latest_signal_hour"] != signal or features["latest_beta_hour"] > signal - 4 * btc.HOUR:
        raise ValueError("The comparison needs the same closed Bitcoin and contract history as the historical fit")
    tails = model.payoff.tails(asset).loc[signal - btc.HOUR]
    fill = signal + pd.Timedelta(minutes=plan["metadata"]["entry_delay_minutes"])
    orders = pd.DataFrame([{**parent.to_dict(), **tails.to_dict(), **features, "signal_at": signal, "timestamp": fill,
                            "long_net": np.nan, "short_net": np.nan, "net_pct": np.nan}])
    forecast = model.predict(orders, plan["probability"], plan["sizes"])[model.SIZE_CONTROL].iloc[0]
    context = f"{forecast.market_regime}/{forecast.verdict}"
    p = float(forecast.probability)
    gain = float(forecast.expected_gain * plan["multipliers"][f"{context}/gain"])
    loss = float(forecast.expected_loss * plan["multipliers"][f"{context}/loss"])
    heads = {field: float(forecast[field]) for field in direction.HEADS}
    if not (np.isfinite([p, gain, loss, *heads.values()]).all() and 0. <= p <= 1. and min(gain, loss, *heads.values()) >= 0.
            and sum(heads.values()) <= 1. + 1e-12 and abs(heads[f"btc_{forecast.verdict.lower()}_probability"] - p) <= 1e-12):
        raise ValueError("The registered comparison produced invalid scores")
    return {"btc_probability": p, "expected_gain": gain, "expected_loss": loss, "expected_net": p * gain - (1. - p) * loss, **heads}


def publish(db, plan, choice, signal, now, exchange_clock, read_hours):
    metadata = plan["metadata"]
    key = metadata["revision"], signal.isoformat()
    base = db.execute("SELECT * FROM calibrated_paper_signal WHERE revision=? AND signal_at=? AND sealed_at IS NOT NULL",
                      (metadata["baseline_revision"], key[1])).fetchone()
    if (base is None or not pd.Timestamp(metadata["registered_at_kst"]) < signal
            or (choice.contract, choice.verdict, choice.market_regime) != (base["contract"], base["verdict"], base["market_regime"])
            or not np.allclose([choice.probability, choice.p_calibrated_long, choice.p_calibrated_short],
                               [base["probability"], base["p_long"], base["p_short"]], rtol=0., atol=1e-12)):
        return {"status": "no_matching_parent_signal"}
    saved_query = """SELECT f.btc_probability,f.expected_net,d.btc_long_probability,d.btc_short_probability
                       FROM btc_payoff_paper_forecast f LEFT JOIN btc_payoff_paper_direction_score d
                         ON f.revision=d.revision AND f.signal_at=d.signal_at WHERE f.revision=? AND f.signal_at=?"""
    previous = db.execute(saved_query, key).fetchone()
    if previous is not None:
        return {"status": "sealed_before_fill", **dict(previous)}
    fill = pd.Timestamp(base["fill_at"])
    if not signal <= now() < fill:
        return {"status": "outside_publication_window"}
    forecast = predict(plan, choice, signal, read_hours)
    sealed = max(now(), exchange_clock(), pd.Timestamp(base["sealed_at"]))
    if sealed >= fill:
        return {"status": "missed_paper_fill"}
    with db:
        inserted = db.execute("""INSERT OR IGNORE INTO btc_payoff_paper_forecast
                     (revision, signal_at, baseline_revision, sealed_at, contract, verdict,
                      btc_probability, expected_gain, expected_loss, expected_net)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                   (*key, metadata["baseline_revision"], sealed.isoformat(), base["contract"], base["verdict"],
                    *(forecast[field] for field in ("btc_probability", "expected_gain", "expected_loss", "expected_net"))))
        if inserted.rowcount:
            db.execute("INSERT INTO btc_payoff_paper_direction_score VALUES (?, ?, ?, ?)",
                       (*key, *(forecast[field] for field in direction.HEADS)))
        saved = db.execute(saved_query, key).fetchone()
    return {"status": "sealed_before_fill", **dict(saved)}


def paired_book(db, plan, baseline):
    metadata = plan["metadata"]
    forecasts = pd.read_sql_query("""SELECT f.signal_at, f.sealed_at AS btc_sealed_at, f.contract, f.verdict, f.btc_probability, f.expected_net,
                                             d.btc_long_probability,d.btc_short_probability
                                    FROM btc_payoff_paper_forecast f LEFT JOIN btc_payoff_paper_direction_score d
                                      ON f.revision=d.revision AND f.signal_at=d.signal_at WHERE f.revision=? AND f.baseline_revision=?""",
                                  db, params=(metadata["revision"], metadata["baseline_revision"]))
    for field in ("signal_at", "btc_sealed_at"):
        forecasts[field] = pd.to_datetime(forecasts[field], format="ISO8601")
    prospective = baseline.loc[baseline.signal_at.gt(pd.Timestamp(metadata["registered_at_kst"]))]
    paired = prospective.merge(forecasts, on=["signal_at", "contract", "verdict"], validate="one_to_one")
    if (not paired.btc_sealed_at.lt(paired.timestamp).all() or not paired.btc_sealed_at.ge(paired.sealed_at).all()
            or len(paired) != len(forecasts)):
        raise ValueError("Every BTC observation must point to the same pre-fill sealed position")
    return prospective, paired


def summarize(plan, prospective, paired, observed):
    metadata = plan["metadata"]
    eligible = paired.btc_probability.ge(TARGET)
    books = {"original_55": paired.loc[paired.probability.ge(TARGET)], "btc_55": paired.loc[eligible],
             "btc_55_and_positive_payoff": paired.loc[eligible & paired.expected_net.gt(0.)]}
    arms = {name: model.AUDIT.BOOK(rows) for name, rows in books.items()}
    ordered = model.AUDIT.BOOK(paired).dropna(subset=["net_pct"])
    context = ("block_start", "market_regime", "verdict")
    try:
        audit = {"status": "observing", **direction.evaluate(paired)}
    except (ValueError, TypeError, KeyError) as error:
        audit = {"status": "unavailable", "detail": str(error)}
    return {**metadata, "status": "registered", "original_published": len(prospective), "paired_before_fill": len(paired),
            "paired_funded_count": int(paired.net_pct.notna().sum()),
            "direction_audit": audit,
            "score_order": {field: score_win_order(ordered, field, context) for field in ("probability", "btc_probability", "expected_net")},
            "by_regime": {state: {name: funding.paper_position_sample(book.loc[book.market_regime.eq(state)], observed, True)
                                  for name, book in arms.items()} for state in model.JOINT.CALIBRATION.STATES}}


if __name__ == "__main__":
    import score_entry_binance_candle_calibrated_paper as paper

    plan = register(joblib.load(paper.PLAN)["metadata"])
    print("Registered BTC paper comparison", plan["metadata"]["revision"], plan["metadata"]["registered_at_kst"], flush=True)
