"""Freeze the archived hourly Binance score for its forward-only shadow trial."""
import os

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
from score_entry_binance_hourly_shadow import BUNDLE
import score_entry_binance_hourly_transfer as transfer
from score_entry_net_policy_audit import kst_now


def freeze():
    if BUNDLE.is_file():
        saved = joblib.load(BUNDLE)
        print("Already frozen", saved["revision"], saved["frozen_at"], flush=True)
        return
    with threadpool_limits(limits=4):
        samples = []
        for year in (2021, 2022):
            panel = archive.archive_panel(year)
            samples.append(transfer.eligible_hours(panel[1], year))
            del panel
        training = pd.concat(samples, ignore_index=True)
        calibration, _ = archive.year_events(2023)
        assert training.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        assert calibration.complete_at.lt(pd.Timestamp("2024-01-01")).all()
        fitted = {side: transfer.weight_fit(training.loc[training.verdict.eq(side)]) for side in transfer.SIDES}
        models = {side: value[0] for side, value in fitted.items()}
        if any(model is None for model in models.values()):
            raise ValueError("Both archived score directions must be fitted")
        shifts = transfer.transfer_calibration(archive.predict(calibration, models))
        if shifts.keys() != models.keys():
            raise ValueError("Both directions require earlier strict-entry calibration")
    signature = joblib.hash((archive.FIELDS, models, shifts, "binance_hourly_live_input_v1"))
    bundle = {"revision": signature, "frozen_at": kst_now(), "features": archive.FIELDS, "models": models,
              "log_odds_shift": shifts, "latest_calibration_outcome": calibration.complete_at.max(),
              "training": {side: value[1] for side, value in fitted.items()}}
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    temporary = BUNDLE.with_name(f"{BUNDLE.name}.{os.getpid()}.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(BUNDLE)
    print("Frozen", signature, bundle["frozen_at"], bundle["training"], flush=True)


if __name__ == "__main__":
    freeze()
