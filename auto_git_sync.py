"""Synchronize auto-push without stashing live model, log or account files."""

import json
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args]).strip()


def run(*args):
    subprocess.run(["git", *args], check=True)


def ancestor(first, second):
    result = subprocess.run(["git", "merge-base", "--is-ancestor", first, second])
    if result.returncode not in (0, 1):
        raise subprocess.CalledProcessError(result.returncode, result.args)
    return result.returncode == 0


def matches_published_files(target, paths):
    changed = git("diff", "--name-only", target, "--", *paths)
    if not changed:
        return True
    strategy = "strategies/binance_v3_short.json"
    if changed != strategy.encode():
        return False
    # The review writes the returned commit ID locally after publishing the strategy.
    # Keep this receipt only when the complete strategy matches the incoming commit.
    try:
        local = json.loads(Path(strategy).read_bytes())
        published = json.loads(git("show", f"{target}:{strategy}"))
    except (OSError, ValueError, subprocess.CalledProcessError):
        return False
    return (isinstance(local, dict) and isinstance(published, dict)
            and "git_commit" not in published and local.pop("git_commit", None) == target
            and local == published)


def sync():
    branch = git("symbolic-ref", "--short", "HEAD").decode()
    remote = git("config", "--get", f"branch.{branch}.remote").decode()
    upstream = git("rev-parse", "--symbolic-full-name", "@{upstream}").decode()
    run("fetch", "--no-tags", remote)
    head = git("rev-parse", "HEAD").decode()
    target = git("rev-parse", upstream).decode()
    if ancestor(target, head):
        return
    if git("ls-files", "-u") or git("diff", "--cached", "--name-only"):
        raise SystemExit("Finish the staged or conflicted changes before synchronization.")
    if not ancestor(head, target):
        run("rebase", "--no-autostash", target)
        return

    # A reviewed change may have already been published and written locally.
    # When every incoming path matches, advance the index and ref without rewriting files.
    paths = git("diff", "--name-only", "-z", head, target).split(b"\0")
    paths = [p.decode() for p in paths if p]
    if not paths or not matches_published_files(target, paths):
        run("merge", "--ff-only", "--no-autostash", target)
        return

    if git("write-tree") != git("rev-parse", head + "^{tree}"):
        raise SystemExit("Index changed during synchronization.")
    run("restore", "--staged", "--source=" + target, "--", *paths)
    try:
        if git("write-tree") != git("rev-parse", target + "^{tree}"):
            raise SystemExit("Unexpected index contents after fast-forward.")
        run("update-ref", "-m", "Auto push: fast-forward published files", "HEAD", target, head)
    except (subprocess.CalledProcessError, SystemExit):
        if git("rev-parse", "HEAD").decode() == head and git("write-tree") == git("rev-parse", target + "^{tree}"):
            run("restore", "--staged", "--source=" + head, "--", *paths)
        raise
    print("Fast-forwarded existing reviewed files to", target)


if __name__ == "__main__":
    try:
        sync()
    except subprocess.CalledProcessError as failure:
        sys.exit(failure.returncode)
