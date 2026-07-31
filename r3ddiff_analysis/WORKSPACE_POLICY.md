# R3D-Diff Worktree and Artifact Policy

## Why linked worktrees miss experiments

Git worktrees share commits, branches, and tracked files. They do not duplicate untracked or ignored files.

This repository intentionally ignores large artifacts:

- `r3ddiff_memory/`
- `checkpoints/`
- most nested files under `r3ddiff_analysis/`, including sample arrays, part caches, model checkpoints, logs, and PID files

Therefore, a newly created Codex worktree can see tools, scripts, protocols, reports, and committed metrics, but normally cannot see the residual banks or sample caches stored in the primary worktree.

## Canonical artifact workspace

Current canonical path (verified by `tools/check_r3ddiff_workspace.py` on
`2026-08-01`):

```text
/home/epoc/coding/r3d-diff
```

Discover it rather than assuming it:

```bash
git worktree list
.venv/bin/python tools/check_r3ddiff_workspace.py
```

The primary worktree is the worktree that owns `main` and contains the required ignored artifacts.

## Execution policy

Use the primary worktree for:

- residual-memory export or retrieval;
- training that reads `r3ddiff_memory/` or writes checkpoints;
- sample generation and part-cache resume;
- calibration/scoring over ignored caches;
- long-running GPU/CPU experiment processes.

Use linked worktrees for:

- isolated code changes;
- unit tests using synthetic or tracked fixtures;
- documentation and protocol edits;
- review or alternative implementations that do not depend on ignored artifacts.

Before an artifact-dependent command, run:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts
```

If it reports a linked worktree or missing artifact root, stop and switch the command to the primary worktree.

## Prohibited automatic fixes

Do not automatically:

- copy tens or hundreds of GB into a linked worktree;
- move existing artifact directories;
- replace tracked directories with symlinks;
- build a forest of symlinks under `r3ddiff_analysis/`;
- delete or compress caches to make a worktree fit;
- assume an absent cache means the experiment never ran.

Any artifact-layout migration requires an explicit plan, disk-impact estimate, compatibility check, and user confirmation.

## New task bootstrap

Use this prompt in a clean task:

```text
This is a continuation of the R3D-Diff project without relying on the previous transcript.
Read AGENTS.md, r3ddiff_analysis/CURRENT_STATE.md,
r3ddiff_analysis/NEXT_TASK.md, and r3ddiff_analysis/WORKSPACE_POLICY.md.
Then inspect git status, the last five commits, and run
.venv/bin/python tools/check_r3ddiff_workspace.py.
Treat current files, Git state, processes, and artifacts as authoritative.
Execute only the single stage in NEXT_TASK.md.
```

## End-of-task handoff

Before creating a new task:

1. finish or safely stop the current stage;
2. update `CURRENT_STATE.md` with verified facts only;
3. replace `NEXT_TASK.md` with one measurable next outcome;
4. append the detailed historical record to `experiment_log.md`;
5. commit lightweight files;
6. leave large artifacts in the canonical workspace and record their paths;
7. start a clean task with the bootstrap prompt above.
