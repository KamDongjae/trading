"""Evaluate broad peer-market pressure on funded four-hour Binance additions."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_market_participation as participation
import score_entry_binance_candle_funding_market_transition as transition
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = transition.AUDIT
PAYOFF = transition.payoff
OVERLAP = transition.OVERLAP
OUTPUT = PAYOFF.OUTPUT.with_stem("score_entry_binance_candle_funding_peer_pressure")
HOUR = pd.Timedelta(hours=1)
BLOCK_SHARE = .60
PRIOR_AGREEMENT_SHARE = .55
TURNOVER_MULTIPLE = 1.5
MIN_PEERS = participation.MIN_PEERS
COUNT_FIELDS = ("peers", "recent_up", "recent_down", "prior_up", "prior_down", "volume_peers", "volume_up", "volume_down")
FEATURES = ("peer_count", "against_now", "aligned_before", "high_volume_peer_count", "high_volume_against")
POLICIES = ("positive_payoff", "block_contract_reversal", "block_broad_pressure", "block_broad_reversal",
            "block_high_turnover_pressure", "contract_and_broad_reversal")


def votes(bars, clocks):
    moves = participation.closed_returns(bars)
    recent, prior = moves.reindex(clocks), moves.shift(4).reindex(clocks)
    observed = recent.notna() & prior.notna()
    notional = (bars.volume * bars.close).where(bars.volume.gt(0.) & bars.close.gt(0.))
    typical = 4 * notional.rolling(24).median().shift(4)
    ratio = notional.rolling(4).sum() / typical.where(typical.gt(0.))
    active = observed & ratio.reindex(clocks).ge(TURNOVER_MULTIPLE)
    return np.column_stack((observed, observed & recent.gt(0.), observed & recent.lt(0.),
                            observed & prior.gt(0.), observed & prior.lt(0.), active,
                            active & recent.gt(0.), active & recent.lt(0.))).astype(np.int64)


def context_for(rows, clocks, totals, own):
    chunks = []
    for ticker, group in rows.groupby("ticker", sort=False):
        indices = clocks.get_indexer(group.signal_at - HOUR)
        if (indices < 0).any():
            raise ValueError("Each entry must reference a verified closed-hour peer clock")
        counts = totals[indices] - own[ticker][indices] if ticker in own else totals[indices]
        stats = pd.DataFrame(counts, columns=COUNT_FIELDS, index=group.index)
        size = stats.peers.where(stats.peers.ge(MIN_PEERS))
        volume = stats.volume_peers.where(stats.volume_peers.ge(MIN_PEERS))
        short = group.verdict.eq("SHORT")
        chunks.append(pd.DataFrame({"peer_count": stats.peers, "against_now": stats.recent_up.where(short, stats.recent_down) / size,
                                    "aligned_before": stats.prior_down.where(short, stats.prior_up) / size,
                                    "high_volume_peer_count": stats.volume_peers,
                                    "high_volume_against": stats.volume_up.where(short, stats.volume_down) / volume}))
    return rows.join(pd.concat(chunks), validate="one_to_one")


def peer_context(rows):
    archive = participation.ARCHIVE
    legacy, modern = archive.ARCHIVES[2023], archive.ROOT / "history_binance"
    older = {path.stem: path for path in legacy.glob("*.pkl") if path.name != archive.FORECASTS[2023].name}
    recent = {path.name.removeprefix("binance_").removesuffix("_1h.csv"): path for path in modern.glob("binance_*_1h.csv")}
    peers = sorted((older.keys() | recent.keys()) - set(transition.MARKETS))
    clocks = pd.DatetimeIndex(rows.signal_at.unique()).sort_values() - HOUR
    totals = np.zeros((len(clocks), len(COUNT_FIELDS)), dtype=np.int64)
    own = {}
    targets = set(rows.ticker)

    def score(ticker):
        bars = participation.load_hourly(older.get(ticker, legacy / f"{ticker}.pkl"),
                                         recent.get(ticker, modern / f"binance_{ticker}_1h.csv"))
        return votes(bars, clocks)

    print("Checking peer pressure across", len(peers), "archived contracts at", len(clocks), "clocks", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, (ticker, counts) in enumerate(zip(peers, pool.map(score, peers), strict=True), start=1):
            totals += counts
            if ticker in targets:
                own[ticker] = counts
            if number % 100 == 0:
                print("Closed-hour peer contracts checked", number, "of", len(peers), flush=True)
    return context_for(rows, clocks, totals, own), len(peers)


def apply_rule(rows, rule):
    if rule == "unfiltered":
        return rows
    if rule in ("positive_payoff", "block_contract_reversal"):
        return transition.apply_rule(rows, rule)
    known = rows.against_now.notna()
    broad = rows.against_now.ge(BLOCK_SHARE)
    reversal = broad & rows.aligned_before.ge(PRIOR_AGREEMENT_SHARE)
    if rule == "block_broad_pressure":
        return rows.loc[known & ~broad]
    if rule == "block_broad_reversal":
        return rows.loc[known & ~reversal]
    if rule == "block_high_turnover_pressure":
        return rows.loc[known & ~rows.high_volume_against.ge(BLOCK_SHARE)]
    if rule == "contract_and_broad_reversal":
        return transition.apply_rule(rows.loc[known & ~reversal], "block_contract_reversal")
    raise ValueError(f"Unknown peer pressure rule: {rule}")


def compare(weekly, featured, policies=POLICIES):
    dynamic, decisions = transition.adaptive(weekly, featured, policies, filter_rule=apply_rule)
    years = {}
    for year, group in featured.groupby(featured.signal_at.dt.year):
        base = weekly.loc[weekly.signal_at.dt.year.eq(year)]
        _, added, _ = transition.net_additions(base, group)
        years[str(year)] = {"peer_coverage": {"offers": len(group), "available": int(group.against_now.notna().sum()),
                                               "minimum": int(group.peer_count.min()), "median": float(group.peer_count.median()),
                                               "available_high_turnover": int(group.high_volume_against.notna().sum())},
                            "weekly_only": AUDIT.quality(AUDIT.execute(base, PAYOFF.BASE)),
                            "fixed_policies": {name: transition.assessment(base, apply_rule(group, name)) for name in policies},
                            "equal_count": {name: transition.same_count(added, name, filter_rule=apply_rule)
                                            for name in policies[1:]},
                            "same_context_score_order": score_win_order(added, "probability", ("block_start", "market_regime", "verdict"))}
        if year == AUDIT.HOLDOUT.year:
            years[str(year)]["monthly_adaptive"] = transition.assessment(base, dynamic)
    return years, decisions


def main(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    model_refs = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = PAYOFF.add_features(ledger, args.expanded_cache, model_refs)
    weekly, weekly_refs = transition.weekly_source(panel, refs)
    raw = panel.loc[panel.probability.ge(TARGET) & ~panel.signal_at.isin(weekly.signal_at)]
    years = sorted({int(ledger.signal_at.dt.year.min()), int(ledger.signal_at.dt.year.max())})
    markets = {ticker: transition.hourly_archive(ticker, years) for ticker in transition.MARKETS}
    equipped = transition.contract_context(transition.phases(raw, markets), years)
    featured, count = peer_context(equipped)
    positive_payoff = PAYOFF.expected_payoff(featured.probability, featured.prior_gain, featured.prior_loss, 0.).gt(0.)
    results, decisions = compare(weekly, featured.loc[positive_payoff])
    wider, wider_decisions = compare(weekly, featured, ("unfiltered", *POLICIES[1:]))
    feature_hash = sha256(featured[list(FEATURES)].to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()
    print("2026 additions", {key: (a["added_only"]["verified"]["n"], a["added_only"]["verified"]["wins"],
                                  round(a["added_only"]["verified"]["sum_net_pct"], 2))
                              for key, a in results["2026"]["fixed_policies"].items()}, flush=True)
    write_json(OUTPUT, {"references": {**refs, **weekly_refs, "closed_hour_peer_features_sha256": feature_hash},
                        "funding_coverage": funding, "archived_peer_contracts": count, "minimum_peers": MIN_PEERS,
                        "asset_exclusions": [*transition.MARKETS, "candidate_contract"], "recent_hours": 4, "preceding_hours": 4,
                        "against_share_threshold": BLOCK_SHARE, "preceding_aligned_share_threshold": PRIOR_AGREEMENT_SHARE,
                        "recent_turnover_multiple": TURNOVER_MULTIPLE, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                        "entry_delay_minutes": 5, "hold_minutes": 240, "monthly_decisions": decisions, "annual": results,
                        "raw_55_without_payoff_filter": {"monthly_decisions": wider_decisions, "annual": wider},
                        "protocol": ("On every archived opportunity count the same peers with consecutive traded prices in both "
                                     "four-hour windows. Exclude the candidate, BTC and ETH. Evaluate broad opposing moves and reversals, "
                                     "including separately among peers whose recent turnover is at least 1.5 times their earlier "
                                     "24-hour typical turnover. Compare the positive payoff screen with the complete raw 55% cohort. "
                                     "Keep the sealed prices and exact actual funding. "
                                     "Give the original weekly strategy priority at its own clock. Learn monthly regime and side choices "
                                     "from earlier exact outcomes only. Rebook after omitting each traded month and compare the same count "
                                     "in each month, regime and side.")})


if __name__ == "__main__":
    main(AUDIT.arguments(__doc__, include_audit_only=False))
