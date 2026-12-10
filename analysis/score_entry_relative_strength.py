"""Direction-aligned relative returns shared by archive and forward scoring."""

RELATIVE = ("relative_r4", "relative_r24", "relative_r4_per_atr", "relative_r24_per_atr")


def relative_features(rows):
    fast = rows.signed_r4 - rows.signed_market4
    slow = rows.signed_r24 - rows.signed_market24
    atr = rows.atr_pct.clip(lower=.2)
    return rows.assign(relative_r4=fast, relative_r24=slow, relative_r4_per_atr=fast / atr, relative_r24_per_atr=slow / atr)
