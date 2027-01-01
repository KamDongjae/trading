"""Print a mail subject and body (JSON) summarising the latest simulation review run.

Reads reports/simulation_review/{runs,candidates,decisions}.json, which simulation_review.py
exports on the Windows PC and auto_git_push.bat pushes to GitHub. Used by the cloud scheduled
task that refreshes the dashboard (every 6 hours, after each review run).

    python simulation_mail_summary.py [--since RUN_ID]

Prints {"latest_run": ..., "new": bool, "subject": ..., "body": ...}. "new" is false when
there is no run newer than --since.
"""

import argparse
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent / "reports" / "simulation_review"


def load(name):
    path = DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def usd(value):
    return "–" if value is None else f"{'-' if value < 0 else '+'}${abs(value):,.0f}"


def pct(value):
    return "–" if value is None else f"{value:.1f}%"


def cut(value):
    return "–" if value is None else f"{value:+.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default="")
    args = parser.parse_args()
    runs = sorted(load("runs"), key=lambda row: row["run_id"])
    if not runs:
        print(json.dumps({"latest_run": None, "new": False, "subject": "", "body": ""}, ensure_ascii=False))
        return
    latest = runs[-1]
    new_runs = [row for row in runs if row["run_id"] > args.since]
    decisions = {row["run_id"]: row for row in load("decisions")}
    candidates = sorted(load("candidates"), key=lambda row: row["cut"])
    warn = []
    if latest.get("liqp") is not None and latest["liqp"] > 6:
        warn.append("청산율 6% 초과")
    if (latest.get("h1") or 0) <= 0 or (latest.get("h2") or 0) <= 0:
        warn.append("전·후반기 중 손실 구간")
    changes = [decisions[row["run_id"]] for row in new_runs
               if row["run_id"] in decisions and decisions[row["run_id"]].get("changed")]
    tag = "전략 변경" if changes else ("주의" if warn else "정상")
    subject = (f"[시뮬레이션 검토·{tag}] {latest['run_id'][:16]} cut {cut(latest['active_cut'])} "
               f"12개월 {usd(latest.get('pnl'))}")
    lines = [
        f"최근 회차: {latest['run_id']} (데이터 끝 {latest.get('data_end') or '–'})",
        f"활성 cut {cut(latest['active_cut'])} · 진입식 {latest.get('entry_rule')}",
        f"12개월 손익 {usd(latest.get('pnl'))} (전반기 {usd(latest.get('h1'))} / 후반기 {usd(latest.get('h2'))})",
        f"거래 {latest.get('n')}건 · 건당 {pct(latest.get('roi'))} · 승률 {pct(latest.get('win'))} · "
        f"청산율 {pct(latest.get('liqp'))} · 최대 낙폭 {usd(latest.get('max_drawdown_usd'))}",
    ]
    if warn:
        lines.append("주의: " + ", ".join(warn))
    lines.append(f"이번 알림에 포함된 새 회차: {len(new_runs)}개")
    if candidates:
        lines += ["", "cut 후보 (최근 회차):"]
        lines += [f"  {cut(row['cut'])}{' ●활성' if row.get('active') else ''}: {usd(row.get('pnl'))}, "
                  f"{row.get('n')}건, 청산 {pct(row.get('liqp'))}" for row in candidates]
    decision = decisions.get(latest["run_id"])
    if decision:
        lines += ["", f"검토 결정: Claude {cut(decision.get('claude_cut'))} / GPT {cut(decision.get('gpt_cut'))} "
                      f"→ 최종 {cut(decision.get('final_cut'))} ({'변경' if decision.get('changed') else '유지'})",
                  f"근거: {decision.get('rationale') or '–'}"]
    for change in changes:
        if change is not decision:
            lines.append(f"{change['run_id']}: cut {cut(change.get('previous_cut'))} → {cut(change.get('final_cut'))}")
    chart = load("chart_48h_daily")
    if isinstance(chart, dict) and chart.get("summary"):
        lines += ["", f"48시간 차트 성능: {chart['summary']}"]
    print(json.dumps({"latest_run": latest["run_id"], "new": bool(new_runs),
                      "subject": subject, "body": "\n".join(lines)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
