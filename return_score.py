import json
import math
from pathlib import Path


def load_model():
    try:
        model = json.loads(Path(__file__).with_name("return_score_bithumb.json").read_text(encoding="utf-8"))
        if model["version"] != 1 or not model["features"] or not math.isfinite(model["intercept"]):
            raise ValueError("invalid model schema")
        if not math.isfinite(model["cost_pct"]) or model["cost_pct"] < 0:
            raise ValueError("invalid model cost")
        for lower, upper, median, mean, scale, weight in model["features"].values():
            if not all(map(math.isfinite, (lower, upper, median, mean, scale, weight))) or lower > upper or scale <= 0:
                raise ValueError("invalid model feature parameters")
        return model
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"4h return model unavailable: {exc}")
        return None


def _number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def predict(row, model):
    if not model:
        return None, None
    values = {key: _number(row.get(key)) for key in model["features"]}
    price = _number(row.get("price"))
    ema20, ema60 = _number(row.get("ema20")), _number(row.get("ema60"))
    volume = _number(row.get("vol_24h_m"))
    rsi, extension = _number(row.get("rsi")), _number(row.get("extension_pct"))
    if price is None or price <= 0 or rsi is None:
        return None, None
    values.update(
        chg_30m_pct=_number(row.get("chg_30m")),
        ema_gap=100 * (ema20 / ema60 - 1) if ema20 is not None and ema60 else None,
        price_ema_gap=100 * (price / ema20 - 1) if ema20 else None,
        log_volume=math.log1p(volume) if volume is not None and volume >= 0 else None,
        rsi_extreme=abs(rsi - 50),
        extension_magnitude=abs(extension) if extension is not None else None,
    )
    gross = model["intercept"]
    for key, (lower, upper, median, mean, scale, weight) in model["features"].items():
        value = values.get(key)
        value = median if value is None else min(max(value, lower), upper)
        gross += (value - mean) / scale * weight
    cost = model["cost_pct"]
    return gross - cost, -gross - cost
