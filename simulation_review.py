"""Daily Binance V3 short simulation and Claude/Codex review (Windows)."""

import argparse
import ast
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone


ROOT = Path(__file__).resolve().parent
KST = timezone(timedelta(hours=9))
COMPARISON_CUTS = (-0.5, -0.45, -0.4, -0.35, -0.3, -0.2)
INTERVAL_HOURS = 6
STRATEGY_FILE = "strategies/binance_v3_short.json"
PUBLISH_REF = "refs/heads/automation/simulation-strategies"


def server_profile(root):
    names = {
        "BINANCE_V3_MIN_LISTING_D": "min_listing_days",
        "BINANCE_V3_ATR_MAX": "atr_max",
        "BINANCE_V3_SHORT_EXP4_MAX": "baseline_cut",
    }
    profile = {}
    source = ast.parse((root / "trading_server.py").read_text(encoding="utf-8-sig"))
    for node in source.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    profile[names[target.id]] = ast.literal_eval(node.value)
    if profile.keys() != set(names.values()):
        raise ValueError("Missing server settings for the Binance V3 short backtest")
    days, atr, cut = (profile[key] for key in ("min_listing_days", "atr_max", "baseline_cut"))
    if type(days) is not int or days <= 0 or type(atr) not in (int, float) or not 0 < atr < math.inf:
        raise ValueError("Invalid Binance V3 server guard settings")
    if type(cut) not in (int, float) or not -math.inf < cut < 0:
        raise ValueError("Invalid Binance V3 server short threshold")
    return profile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def executable(name):
    command = shutil.which(os.environ.get(f"SIM_REVIEW_{name.upper()}", name))
    if command is None:
        raise RuntimeError(f"{name} CLI is missing. Set SIM_REVIEW_{name.upper()} to its path.")
    return command


def ask(name, instruction, payload, fields):
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {key: {"type": kind} for key, kind in fields.items()},
        "required": list(fields),
    }
    prompt = instruction + "\n아래 JSON을 분석 자료로 사용하세요. 한국어로 답하세요.\n" + json.dumps(
        payload, ensure_ascii=False
    )
    with tempfile.TemporaryDirectory() as scratch:
        if name == "claude":
            command = [executable(name), "-p", "--tools", "", "--strict-mcp-config",
                       "--no-session-persistence",
                       "--output-format", "json", "--json-schema", json.dumps(schema)]
        else:
            schema_path = Path(scratch, "schema.json")
            output_path = Path(scratch, "answer.json")
            write_json(schema_path, schema)
            command = [executable(name), "exec", "--sandbox", "read-only", "--ephemeral",
                       "--skip-git-repo-check", "--output-schema", str(schema_path),
                       "--output-last-message", str(output_path), "-"]
        stdout_path = Path(scratch, "stdout.log")
        stderr_path = Path(scratch, "stderr.log")
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.run(
                command, input=prompt, stdout=stdout, stderr=stderr,
                encoding="utf-8", cwd=scratch, timeout=240,
            )
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        if name == "claude":
            try:
                response = json.loads(stdout)
            except json.JSONDecodeError:
                response = {}
            if process.returncode or response.get("is_error"):
                detail = response.get("result") or stderr or stdout
                raise RuntimeError(f"{name} failed: {str(detail)[-1500:]}")
            answer = response.get("structured_output")
        else:
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}: {stderr[-1500:]}")
            answer = read_json(output_path)
    if not isinstance(answer, dict) or answer.keys() != fields.keys():
        raise ValueError(f"{name} response does not match the requested fields")
    for key, kind in fields.items():
        value = answer[key]
        if kind == "string" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} returned an empty or invalid {key}")
        if kind == "number" and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"{name} returned an invalid {key}")
    return answer


def git(directory, *arguments, input_text=None):
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    response = subprocess.run(
        ["git", "-C", str(directory), *arguments], input=input_text, capture_output=True,
        env=environment, encoding="utf-8", errors="replace", timeout=90,
    )
    if response.returncode:
        raise RuntimeError(f"git {arguments[0]} failed: {response.stderr.strip()[-1500:]}")
    return response.stdout.strip()


def publish_strategy(root, strategy):
    repository = root / "results" / ".strategy-git"
    if not (repository / "HEAD").exists():
        repository.mkdir(parents=True, exist_ok=True)
        git(repository, "init", "--bare")
    remote = git(root, "remote", "get-url", "--push", "origin")
    published = git(repository, "ls-remote", "--heads", remote, PUBLISH_REF)
    base_ref = PUBLISH_REF if published else "refs/heads/main"
    git(repository, "fetch", "--depth", "1", "--no-tags", remote, base_ref)
    base = git(repository, "rev-parse", "FETCH_HEAD")
    config = {"cut": strategy["cut"], "server_profile": strategy.get("server_profile")}
    content = json.dumps(config, indent=2) + "\n"
    blob = git(repository, "hash-object", "-w", "--stdin", input_text=content)
    git(repository, "read-tree", base)
    git(repository, "update-index", "--add", "--cacheinfo", f"100644,{blob},{STRATEGY_FILE}")
    tree = git(repository, "write-tree")
    if published and tree == git(repository, "rev-parse", f"{base}^{{tree}}"):
        return base
    author = git(root, "config", "--get", "user.name")
    email = git(root, "config", "--get", "user.email")
    commit = git(
        repository, "-c", f"user.name={author}", "-c", f"user.email={email}",
        "commit-tree", tree, "-p", base, "-m",
        f"Update simulation strategy to {strategy['cut']} ({strategy['source_run']})",
    )
    git(repository, "push", remote, f"{commit}:{PUBLISH_REF}")
    return commit


def apply_pending(root, strategy_path, pending_path):
    strategy = read_json(pending_path)
    commit = publish_strategy(root, strategy)
    write_json(strategy_path, {**strategy, "git_commit": commit})
    pending_path.unlink()
    print(f"Published {STRATEGY_FILE} to {PUBLISH_REF} at {commit}", flush=True)


def review(root, result, strategy_path, pending_path):
    date = result["date"]
    run_id = result["run_id"]
    discussion = root / "discussion"
    proposal_path = discussion / "claude_to_gpt.json"
    reply_path = discussion / "gpt_to_claude.json"
    previous = read_json(strategy_path) if strategy_path.exists() else {}
    candidates = [candidate["cut"] for candidate in result["candidates"]]
    active_cut = candidates[0]
    profile = result.get("server_profile")
    if previous.get("source_run", "") >= run_id:
        return
    if previous.get("server_profile") == profile and previous.get("cut", active_cut) != active_cut:
        return
    proposal = read_json(proposal_path) if proposal_path.exists() else {}
    if proposal.get("run_id") != run_id or proposal.get("cut") not in candidates:
        proposal = ask("claude",
                       "활성 기준은 첫 후보입니다. 분할 손익, 거래 수, 청산율, 낙폭을 비교해 "
                       "개선안을 제시하세요. 과거 성과의 한계와 데이터 종료일도 고려하세요. "
                       "metrics의 pnl, h1, h2, worst는 달러 손익(총합, 전반기, 후반기, 최악월), "
                       "n은 거래 수, roi와 liqp는 각각 건당 수익률과 청산율(%)입니다. "
                       "halves에 반기별 거래 수, 손익, 청산율, 최대 낙폭이 있습니다. "
                       "server_profile의 baseline_cut은 서버의 비교 기준입니다. "
                       "변경안 또는 유지할 cut을 실험 후보에서 하나 고르세요.",
                       result, {"analysis": "string", "proposal": "string", "cut": "number"})
        if proposal["cut"] not in candidates:
            raise ValueError("Claude proposed a cut outside the simulation candidates")
        proposal = {"date": date, "run_id": run_id, **proposal}
        write_json(proposal_path, proposal)
    reply = read_json(reply_path) if reply_path.exists() else {}
    if reply.get("run_id") != run_id or reply.get("cut") not in candidates:
        reply = ask("codex",
                    "Claude 제안에 동의하거나 반박하고 추가 개선안을 제시하세요. "
                    "전반기와 후반기의 일관성과 과최적화 가능성을 점검하세요. "
                    "승인할 cut을 실험 후보에서 하나 고르세요. 변경을 승인하지 않으면 "
                    "첫 후보의 cut을 반환하세요.",
                    {"result": result, "claude": proposal},
                    {"assessment": "string", "improvements": "string", "cut": "number"})
        if reply["cut"] not in candidates:
            raise ValueError("Codex selected a cut outside the simulation candidates")
        reply = {"date": date, "run_id": run_id, **reply}
        write_json(reply_path, reply)
    final = ask("claude",
                "GPT 검토를 반영해 다음 숏 시뮬레이션의 exp4 상한을 결정하세요. "
                "실험된 후보 중 하나를 그대로 고르세요. 변경 근거가 약하면 첫 후보를 유지하세요.",
                {"result": result, "claude": proposal, "gpt": reply},
                {"cut": "number", "rationale": "string"})
    if final["cut"] not in candidates:
        raise ValueError("Claude selected a cut outside the simulation candidates")
    strategy = {"source_date": date, "source_run": run_id, "server_profile": profile, **final}
    if final["cut"] == proposal["cut"] == reply["cut"] and final["cut"] != active_cut:
        write_json(pending_path, strategy)
        apply_pending(root, strategy_path, pending_path)
    else:
        if final["cut"] != active_cut:
            strategy["rationale"] = "두 모델의 변경 합의 미확정. " + strategy["rationale"]
        if previous.get("cut") == active_cut and previous.get("git_commit"):
            strategy["git_commit"] = previous["git_commit"]
        write_json(strategy_path, {**strategy, "cut": active_cut})


def run(root, now, simulate_only):
    results = root / "results"
    strategy_path = root / STRATEGY_FILE
    pending_path = results / ".pending-strategy.json"
    publish_deferred = False
    if not simulate_only and pending_path.exists():
        try:
            apply_pending(root, strategy_path, pending_path)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"Strategy publication is pending: {error}", file=sys.stderr, flush=True)
            publish_deferred = True
    day = now.date().isoformat()
    slot = now.replace(hour=now.hour // INTERVAL_HOURS * INTERVAL_HOURS,
                       minute=0, second=0, microsecond=0)
    run_id = slot.isoformat(timespec="minutes")
    result_path = results / f"{day}.json"
    daily = read_json(result_path) if result_path.exists() else {"date": day, "runs": {}}
    if "runs" not in daily:
        saved = datetime.fromtimestamp(result_path.stat().st_mtime, KST)
        prior_slot = slot.replace(hour=saved.hour // INTERVAL_HOURS * INTERVAL_HOURS)
        prior_id = prior_slot.isoformat(timespec="minutes")
        daily = {"date": day, "runs": {prior_id: {**daily, "run_id": prior_id}}}
        write_json(result_path, daily)
    if run_id not in daily["runs"]:
        profile = server_profile(root)
        strategy = read_json(strategy_path) if strategy_path.exists() else {}
        baseline = profile["baseline_cut"]
        allowed_cuts = (*COMPARISON_CUTS, baseline)
        cut = strategy["cut"] if strategy.get("server_profile") == profile else baseline
        if cut not in allowed_cuts:
            raise ValueError("Active strategy cut is outside the simulation candidates")
        cuts = dict.fromkeys((cut, baseline, *COMPARISON_CUTS))
        pending = results / f".{day}-pending.json"
        try:
            subprocess.run(
                [sys.executable, str(root / "binance_backtest16.py"), "--months", "12",
                 "--result-json", str(pending), "--min-listing-days", str(profile["min_listing_days"]),
                 "--atr-max", str(profile["atr_max"]), "--server-baseline-cut", str(baseline),
                 "--cuts", *map(str, cuts)],
                cwd=root, check=True, timeout=5400,
            )
            result = {**read_json(pending), "date": day, "run_id": run_id}
            daily["runs"][run_id] = result
            write_json(result_path, daily)
        finally:
            pending.unlink(missing_ok=True)
    if not simulate_only and not publish_deferred:
        review(root, daily["runs"][run_id], strategy_path, pending_path)


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with (results / ".review.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return
        run(ROOT, datetime.now(KST), args.simulate_only)


if __name__ == "__main__":
    main()
