#!/usr/bin/env python3
"""Print one concise progress snapshot for a TEDM campaign."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", required=True)
    args = parser.parse_args()
    root = Path(args.campaign_dir)
    state = load_json(root / "campaign_status.json")
    progress = state.get("progress") or {}
    dataset = state.get("dataset", "-")
    stage = state.get("stage", "-")
    deadline = state.get("deadline_unix")
    deadline_text = datetime.fromtimestamp(deadline).astimezone().isoformat() if deadline else "-"
    print(
        f"campaign={state.get('status', '-')} dataset={dataset} stage={stage} "
        f"deadline={deadline_text}"
    )
    if stage == "train_val":
        print(
            f"step={progress.get('step', '-')}/1000 "
            f"validation_checks={progress.get('validation_checks', '-')} "
            f"best_step={progress.get('best_step', '-')} "
            f"best_val_proxy_loss={progress.get('best_val_proxy_loss', '-')}"
        )
    elif stage in ("raw_validation", "frozen_test", "frozen_test_external_storage"):
        completed = progress.get("completed_parts", progress.get("completed_queries", "-"))
        total = progress.get("total_parts", progress.get("total_queries", "-"))
        coverage = progress.get("coverage")
        coverage_text = f"{100.0 * coverage:.3f}%" if isinstance(coverage, (int, float)) else "-"
        latest = Path(progress["latest_part"]).name if progress.get("latest_part") else "-"
        print(
            f"parts={completed}/{total} coverage={coverage_text} "
            f"latest={latest} samples_per_query={progress.get('samples_per_query', '-')}"
        )
    else:
        print(json.dumps(progress, sort_keys=True))


if __name__ == "__main__":
    main()
