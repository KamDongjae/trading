"""Auto-published entry rule for the Binance V3 short simulation."""


def entry_filter(rsi, atr_pct, r24, r168, mkt_r4, mkt_r24, p_up, exp4, age_d):
    return (mkt_r24 <= 2.302) & (mkt_r24 <= 1.433) & (mkt_r4 <= 0.5413)
