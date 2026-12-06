"""Shared feature transform for Collector-trained Binance ranking."""
import numpy as np


FEATURES = (
    "atr_pct", "vol_z", "flow", "rsi", "rsi_delta", "bb_percent", "ls_ratio",
    "oi_change_pct", "funding", "chg_30m_pct", "ema_gap", "trend", "oi_price", "vol_price",
)
FEATURE_TRANSFORM = "within-snapshot percentile minus 0.5; missing is 0"


def make_features(data):
    indicators = data.assign(
        flow=np.sign(data.cvd_1h) * np.log1p(data.cvd_1h.abs()),
        oi_price=data.oi_change_pct * data.chg_30m_pct,
        vol_price=data.vol_z * data.chg_30m_pct,
    )
    return (indicators.replace([np.inf, -np.inf], np.nan).groupby("timestamp")[list(FEATURES)]
            .rank(pct=True).fillna(.5) - .5)
