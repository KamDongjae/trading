"""Freeze the earlier-tested relative ATR score for a forward-only comparison."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_shadow as online
import score_entry_binance_hourly_state_slopes as slope
import score_entry_binance_hourly_transfer as transfer
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from score_entry_relative_strength import RELATIVE, relative_features


def freeze():
    if online.ATR_BUNDLE.is_file():
        saved = joblib.load(online.ATR_BUNDLE)
        print("Already frozen", saved["revision"], saved["frozen_at"], flush=True)
        return
    original = joblib.load(online.BUNDLE)
    report = json.loads(slope.OUTPUT.read_text(encoding="utf-8-sig"))
    if report["reference_score_revision"] != original["revision"]:
        raise ValueError("Archived validation and original score revisions differ")
    with threadpool_limits(limits=4):
        training, ledger, _ = data.read_ledger(original)
        assert training.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        assert ledger[2023].complete_at.lt(pd.Timestamp("2024-01-01")).all()
        models = {}
        for side, rows in relative_features(training).groupby("verdict"):
            weight = weighted_windows(rows)
            models[side], columns = slope.fit_relative_additive(rows, weight / weight.mean(), RELATIVE[2:])
        if set(models) != {"LONG", "SHORT"}:
            raise ValueError("Both archive directions must have a fitted relative ATR model")
        calibration = relative_features(ledger[2023]).assign(probability=np.nan)
        for side, rows in calibration.groupby("verdict"):
            calibration.loc[rows.index, "probability"] = models[side].predict_proba(rows[columns])[:, 1]
        shifts = transfer.transfer_calibration(calibration)
        earlier = report["variants"]["relative_per_atr_only"]
        if shifts != earlier["entry_log_odds_shift_2023"]:
            raise ValueError("Relative ATR probability adjustment differs from the archive evaluation")
        candidate = {"features": tuple(columns), "models": models, "log_odds_shift": shifts,
                     "latest_calibration_outcome": calibration.complete_at.max()}
        check = online.score_inputs(relative_features(ledger[2026]), candidate)
        realized = observed_target(check.loc[check.probability.ge(TARGET), "net_pct"])
        expected = earlier["annual"]["2026"]["frozen_2023_calibration"]["historical_score_check"]["policies"]["fixed_55"]["all"]
        if realized != expected:
            raise ValueError("Relative ATR model does not reproduce the validated 2026 trial")
    candidate["revision"] = joblib.hash((candidate["features"], models, shifts, "binance_hourly_relative_atr_v1"))
    candidate["frozen_at"] = kst_now()
    online.ATR_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    path = online.ATR_BUNDLE.with_name(f"{online.ATR_BUNDLE.name}.{os.getpid()}.tmp")
    joblib.dump(candidate, path, compress=3)
    path.replace(online.ATR_BUNDLE)
    print("Frozen", candidate["revision"], candidate["frozen_at"], realized, flush=True)


if __name__ == "__main__":
    freeze()
