# -*- coding: utf-8 -*-
"""[2026-12-07 사용자 요청] 자동진입 손실 케이스 분석 — 5배 기준 손실 30% 넘는 거래의 특징.

simulation_review.py 토론(Claude·GPT)에 넘길 요약을 만든다. 백테스트(bt16)는 3배로 계산하므로
같은 거래를 5배(클라 AUTO_ENTRY_LEVERAGE=5)로 환산한다:
  - 48h 동안 최대 역행이 5배 청산선(1/5 - 2% = 18%) 이상이면 5배에선 강제청산(-90%)
  - 아니면 5배 ROI = 5 × 숏 가격수익 - 비용(진입·정리 0.7%씩 × 5배 = 7%)
손실 케이스 = 5배 ROI ≤ -30%. 끝에 회복했어도 보유 중 -30%를 넘은 거래(touch)도 따로 집계.
거래 순서·7일 차단은 3배 결과를 그대로 쓴 근사이고, 필터 효과(filters)도 '그 거래만 뺐을 때'의 근사다.
진입식 변경은 반드시 rule_trial(실제 재시뮬레이션)로 확인할 것.
"""

import numpy as np
import pandas as pd

LEV5 = 5
LOSS_ROI = -0.30
LEV3_COST = 0.042
LEV5_COST = 0.07
LIQ5_MOVE = 1.0 / LEV5 - 0.02
TOUCH_ADVERSE_PCT = (-LOSS_ROI - LEV5 * 0.007) / LEV5 * 100  # 5.3%: 진입비용 3.5% + 역행×5 ≥ 30%
FEATURES = ("exp4", "p_up", "rsi", "atr_pct", "r24", "r168", "mkt_r4", "mkt_r24", "age_d")
QUANTILES = (0.2, 0.4, 0.6, 0.8)


def _num(value, digits=3):
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def with_5x(trades):
    t = trades.copy()
    price_ret = (t["roi"] + LEV3_COST) / 3.0          # 숏 기준 가격수익(3배 비청산 거래)
    roi5 = LEV5 * price_ret - LEV5_COST
    liq5 = t["liq"].astype(bool) | (t["max_adverse_pct"] / 100.0 >= LIQ5_MOVE)
    t["roi5"] = np.where(liq5, -0.9, roi5)
    t["liq5"] = liq5
    t["pnl5"] = t["roi5"] * t["amount"]
    t["loss"] = t["roi5"] <= LOSS_ROI
    # [사용자 요청] 끝에 회복했더라도 보유 중 5배 -30%를 넘었던 거래도 검토 대상
    t["touch"] = t["loss"] | liq5 | (t["max_adverse_pct"] >= TOUCH_ADVERSE_PCT)
    return t


def summarize(trades, preds, split, top=12):
    """trades: run_side_exit 결과, preds: ts·ticker·특성 열이 있는 예측 표."""
    if trades is None or trades.empty:
        return {"definition": "5배 ROI ≤ -30%", "n": 0}
    extra = [c for c in FEATURES if c not in trades.columns and c in preds.columns]
    t = trades
    if extra:
        t = t.merge(preds[["ts", "ticker", *extra]].drop_duplicates(["ts", "ticker"]),
                    on=["ts", "ticker"], how="left")
    t = with_5x(t)
    loss = t[t["loss"]]
    rest = t[~t["loss"]]
    touched = t[t["touch"]]
    calm = t[~t["touch"]]
    feats = [c for c in FEATURES if c in t.columns]

    def part(g):
        return {"n": int(len(g)), "loss_n": int(g["loss"].sum()),
                "loss_rate_pct": _num(g["loss"].mean() * 100 if len(g) else np.nan, 1),
                "touch_n": int(g["touch"].sum()),
                "touch_rate_pct": _num(g["touch"].mean() * 100 if len(g) else np.nan, 1),
                "liq5_n": int(g["liq5"].sum()), "pnl5": _num(g["pnl5"].sum(), 2),
                "loss_pnl5": _num(g.loc[g["loss"], "pnl5"].sum(), 2)}

    out = {
        "definition": ("loss=5배 최종 ROI ≤ -30% (최대역행 ≥18%면 5배 청산 -90%, 비용 7%) · "
                       "touch=보유 중 한 번이라도 5배 -30% 아래로 간 거래(역행 ≥5.3%, 회복한 것 포함). "
                       "12개월 전체 거래 대상, 3배 거래를 5배로 환산한 근사"),
        "leverage": LEV5, "threshold_roi": LOSS_ROI,
        "all": part(t),
        "halves": {"h1": part(t[t["ts"] < split]), "h2": part(t[t["ts"] >= split])},
        "pnl3_of_loss_cases": _num(loss["pnl"].sum(), 2),
        "feature_medians": {c: {"loss": _num(loss[c].median()), "not_loss": _num(rest[c].median()),
                                "touch": _num(touched[c].median()), "never_touch": _num(calm[c].median())}
                            for c in feats},
    }
    buckets = {}
    filters = []
    base_pnl3 = float(t["pnl"].sum())
    for c in feats:
        s = t[c].astype(float)
        if s.notna().sum() < 10 or s.nunique() < 5:
            continue
        edges = sorted(set(float(x) for x in s.quantile(QUANTILES).values))
        bins = [-np.inf, *edges, np.inf]
        cat = pd.cut(s, bins=bins, include_lowest=True)
        rows = []
        for interval, g in t.groupby(cat, observed=True):
            rows.append({"range": f"{interval.left:.3g}~{interval.right:.3g}", "n": int(len(g)),
                         "loss_n": int(g["loss"].sum()),
                         "loss_rate_pct": _num(g["loss"].mean() * 100, 1),
                         "touch_rate_pct": _num(g["touch"].mean() * 100, 1),
                         "avg_roi5_pct": _num(g["roi5"].mean() * 100, 1)})
        buckets[c] = rows
        for edge in edges:
            for op, mask in ((">", s > edge), ("<", s < edge)):
                removed = t[mask.fillna(False)]
                if len(removed) < max(5, 0.05 * len(t)) or len(removed) > 0.5 * len(t):
                    continue
                keep_op = "<=" if op == ">" else ">="
                filters.append({
                    "exclude": f"{c} {op} {edge:.4g}", "rule": f"({c} {keep_op} {edge:.4g})",
                    "removed_n": int(len(removed)), "removed_loss_n": int(removed["loss"].sum()),
                    "removed_loss_rate_pct": _num(removed["loss"].mean() * 100, 1),
                    "removed_touch_n": int(removed["touch"].sum()),
                    "pnl3_change": _num(-removed["pnl"].sum(), 2),
                    "pnl5_change": _num(-removed["pnl5"].sum(), 2),
                    "h1_pnl3_change": _num(-removed.loc[removed["ts"] < split, "pnl"].sum(), 2),
                    "h2_pnl3_change": _num(-removed.loc[removed["ts"] >= split, "pnl"].sum(), 2),
                })
    base_rate = t["loss"].mean() if len(t) else 0
    filters = [f for f in filters if (f["removed_loss_rate_pct"] or 0) > base_rate * 100]
    filters.sort(key=lambda f: (-(f["removed_loss_rate_pct"] or 0), -(f["pnl3_change"] or 0)))
    out["feature_buckets"] = buckets
    out["filter_candidates"] = filters[:10]
    out["filter_note"] = (f"한 조건으로 거래를 뺐을 때 근사(순서 효과 무시). 기준 3배 손익 {base_pnl3:.2f}. "
                          "rule 열은 entry_rule에 그대로 쓸 수 있는 '남길 조건'.")
    cols = ["ts", "ticker", "roi5", "max_adverse_pct", *feats]
    worst = loss.sort_values("roi5").head(top)[[c for c in cols if c in loss.columns]]
    out["worst_cases"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else
             (_num(v) if isinstance(v, (float, np.floating)) else
              (int(v) if isinstance(v, (np.integer,)) else v)))
         for k, v in row.items()}
        for row in worst.to_dict("records")]
    recovered = t[t["touch"] & ~t["loss"]].sort_values("max_adverse_pct", ascending=False).head(8)
    out["touch_recovered_worst"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else
             (_num(v) if isinstance(v, (float, np.floating)) else
              (int(v) if isinstance(v, (np.integer,)) else v)))
         for k, v in row.items()}
        for row in recovered[[c for c in cols if c in recovered.columns]].to_dict("records")]
    if len(loss):
        out["by_month"] = {str(m): int(n) for m, n in loss.groupby(loss["ts"].dt.to_period("M")).size().items()}
        out["by_hour_kst"] = {int(h): int(n) for h, n in loss.groupby(loss["ts"].dt.hour).size().items()}
        repeat = loss["ticker"].value_counts()
        out["repeat_tickers"] = {k: int(v) for k, v in repeat[repeat >= 2].head(10).items()}
    return out
