"""Register and audit a same-clock paper comparison for the near-score liquidity rule."""
from hashlib import sha256
import json

import joblib
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_funded_calibrated_transfer as study
import score_entry_binance_candle_rotation_candidate_pool as paired
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, score_win_order


REGISTRATION = ROOT / "results/.cache/binance_calibrated_liquidity_paper.joblib"
SOURCE = study.OUT.with_stem("score_entry_binance_candle_funded_calibrated_pair_selection")
RULE = "near_score_liquidity"
COST_FIELDS = ("fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes")


def load(base, path=REGISTRATION):
    if not path.is_file():
        return None
    record = joblib.load(path)
    if (record["baseline_revision"] != base["revision"] or record["score_floor"] != TARGET
            or record["score_band_width"] != study.LIQUIDITY_SCORE_BAND or record["rule"] != RULE
            or any(record[key] != base[key] for key in COST_FIELDS)):
        raise ValueError("The liquidity comparison registration differs from its original score model or execution costs")
    return record


def register(base, *, path=REGISTRATION, source=SOURCE, now=kst_now):
    if path.is_file():
        return load(base, path)
    raw = source.read_bytes()
    replay = json.loads(raw)
    baseline = study.OUT.read_bytes()
    earlier = json.loads(baseline)
    measurement = replay["results"][RULE]["all"]
    if (replay["status"] != "settled" or replay["baseline_sha256"] != sha256(baseline).hexdigest()
            or base["prior_model"] != earlier["prior_model"] or base["payoff_proof"] != earlier["prior_payoff_fit"]
            or replay["score_floor"] != TARGET or replay["score_band_width"] != study.LIQUIDITY_SCORE_BAND
            or any(replay[key] != base[key] for key in COST_FIELDS)
            or measurement["matched_funded_count"] != replay["matched_top_score_clocks"]):
        raise ValueError("The liquidity rule requires the settled same-clock replay of the registered score model")
    receipt = {key: base[key] for key in COST_FIELDS}
    receipt.update(baseline_revision=base["revision"], rule=RULE, score_floor=TARGET, score_band_width=study.LIQUIDITY_SCORE_BAND,
                   source_sha256=sha256(raw).hexdigest())
    receipt["revision"] = joblib.hash(receipt)
    receipt["registered_at_kst"] = now().isoformat()
    storage.save_once(path, receipt)
    return load(base, path)


def match(before, after):
    shared = before.signal_at.isin(after.signal_at)
    matched = before.loc[shared]
    # Empty journals can have different timestamp resolutions even though neither contains an entry or exit.
    tested = matched.iloc[:0] if after.empty else after
    tests = paired.matched_comparison(tested, matched)
    ordered = score_win_order(pd.concat([matched, tested], ignore_index=True), "probability", ("signal_at", "verdict"))
    verified = matched.set_index("signal_at").net_pct.notna()
    exact = after.loc[after.signal_at.isin(verified.index[verified])].dropna(subset=["net_pct"])
    return {**tests, "baseline_admissions": len(before), "paired_before_entry": len(after), "unpaired_baseline": int((~shared).sum()),
            "score_order": ordered, "passes_realized_55_and_positive_net_after_omissions": (
                tests["matched_funded_count"] == len(before) and study.frontier.robust_at_cost(exact))}


def summarize(registration, baseline, challenger):
    eligible = baseline.loc[baseline.admitted.eq(1) & baseline.signal_at.gt(pd.Timestamp(registration["registered_at_kst"]))]
    paired_book = challenger.loc[challenger.admitted.eq(1)]
    if not paired_book.signal_at.isin(eligible.signal_at).all():
        raise ValueError("A liquidity admission needs an original admission after registration at the same clock")
    return {**registration, "status": "registered", "all": match(eligible, paired_book),
            "by_regime": {state: match(eligible.loc[eligible.market_regime.eq(state)], paired_book.loc[paired_book.market_regime.eq(state)])
                          for state in study.CALIBRATION.STATES}}
