#!/usr/bin/env python3
"""Report whether the current checkout can see canonical R3D-Diff artifacts."""

import argparse
import os
import subprocess
import sys


CRITICAL_ARTIFACTS = (
    "r3ddiff_memory",
    "checkpoints",
    os.path.join(
        "r3ddiff_analysis",
        "frozen_eval_192_q2048",
        "ECL_336_192_best_full",
        "sample_part_cache",
    ),
)


def git(*args, cwd=None):
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def parse_worktrees(text):
    worktrees = []
    current = None
    for line in text.splitlines():
        if line.startswith("worktree "):
            if current:
                worktrees.append(current)
            current = {"path": line[len("worktree ") :]}
        elif current is not None and line.startswith("HEAD "):
            current["head"] = line[len("HEAD ") :]
        elif current is not None and line.startswith("branch "):
            current["branch"] = line[len("branch ") :]
        elif current is not None and line == "detached":
            current["detached"] = True
    if current:
        worktrees.append(current)
    return worktrees


def choose_primary(worktrees):
    for worktree in worktrees:
        if worktree.get("branch") == "refs/heads/main":
            return worktree
    return worktrees[0] if worktrees else None


def artifact_status(root):
    return [(relative, os.path.exists(os.path.join(root, relative))) for relative in CRITICAL_ARTIFACTS]


def main():
    parser = argparse.ArgumentParser(
        description="Check whether this worktree has the ignored artifacts required by R3D-Diff experiments."
    )
    parser.add_argument(
        "--require-artifacts",
        action="store_true",
        help="Exit with status 2 unless all critical artifact roots exist in the current worktree.",
    )
    args = parser.parse_args()

    try:
        current_root = os.path.realpath(git("rev-parse", "--show-toplevel"))
        worktrees = parse_worktrees(git("worktree", "list", "--porcelain", cwd=current_root))
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print("ERROR: not inside a usable Git worktree: {}".format(exc), file=sys.stderr)
        return 2

    primary = choose_primary(worktrees)
    primary_root = os.path.realpath(primary["path"]) if primary else current_root
    current_entry = next(
        (item for item in worktrees if os.path.realpath(item["path"]) == current_root),
        {},
    )
    branch = current_entry.get("branch", "detached HEAD").replace("refs/heads/", "")
    current_artifacts = artifact_status(current_root)
    primary_artifacts = artifact_status(primary_root)
    missing = [relative for relative, exists in current_artifacts if not exists]

    print("R3D-Diff workspace check")
    print("current_root: {}".format(current_root))
    print("current_branch: {}".format(branch))
    print("primary_root: {}".format(primary_root))
    print("is_primary: {}".format(current_root == primary_root))
    print("critical artifacts in current worktree:")
    for relative, exists in current_artifacts:
        print("  [{}] {}".format("ok" if exists else "missing", relative))

    if current_root != primary_root:
        print("critical artifacts in primary worktree:")
        for relative, exists in primary_artifacts:
            print("  [{}] {}".format("ok" if exists else "missing", relative))

    if missing:
        print("WARNING: current worktree is missing ignored R3D-Diff artifacts.")
        print("Run artifact-dependent commands from: {}".format(primary_root))
        if args.require_artifacts:
            return 2
    elif current_root != primary_root:
        print("NOTE: this is a linked worktree; artifacts happen to exist here but are not shared by Git.")
    else:
        print("OK: current primary worktree can see all critical artifact roots.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
