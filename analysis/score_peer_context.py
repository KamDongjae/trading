"""Attach previously observed price returns from peer exchanges."""
import pandas as pd

from binance_score_walkforward import PAST_RETURN_FEATURES


def attach_peer_context(target, exchanges):
    result = target.copy()
    for exchange, samples in exchanges.items():
        source = samples[["timestamp", "ticker", *PAST_RETURN_FEATURES]].rename(
            columns={"timestamp": "peer_time", **{name: f"peer_{exchange}_{name}" for name in PAST_RETURN_FEATURES}}
        )
        anchors = result[["timestamp", "ticker"]].assign(row_index=result.index)
        matched = pd.merge_asof(
            anchors.sort_values("timestamp"), source.sort_values("peer_time"),
            left_on="timestamp", right_on="peer_time", by="ticker", direction="backward",
            tolerance=pd.Timedelta(minutes=90),
        ).set_index("row_index")
        for horizon in PAST_RETURN_FEATURES:
            feature = f"peer_{exchange}_{horizon}"
            result[feature] = matched[feature]
            result[f"{feature}_gap"] = result[horizon] - result[feature]
    return result
