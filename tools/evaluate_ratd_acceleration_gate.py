#!/usr/bin/env python3
"""Compare validation-only RATD sampling backends without authorizing test access."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


METRICS = {
    "mse": "sample_mean_mse",
    "mae": "sample_mean_mae",
    "crps": "crps_sample",
    "crps_sum": "crps_sum_quantile_d3u",
}


def load_variant(root: Path, name: str) -> dict:
    marker = root / name / "acceleration_gate_validation_complete.json"
    data = json.loads(marker.read_text(encoding="utf-8"))
    if data.get("status") != "acceleration_gate_validation_complete":
        raise RuntimeError(f"{name}: incomplete marker")
    if data.get("evidence_class") != "validation_acceleration_gate":
        raise RuntimeError(f"{name}: wrong evidence class")
    if data.get("paper_level_eligible") is not False or data.get("comparison_unit_eligible") is not False:
        raise RuntimeError(f"{name}: invalid eligibility")
    if data.get("test_access_before_freeze") is not False or data.get("test_authorized_by_this_result") is not False:
        raise RuntimeError(f"{name}: test boundary violation")
    recovery = data["recovery"]
    if recovery.get("coverage") != 64:
        raise RuntimeError(f"{name}: coverage is not 64")
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    variants = {
        name: load_variant(root, name)
        for name in ("eager_fp32", "compile_fp32", "compile_tf32")
    }
    eager = variants["eager_fp32"]
    eager_seconds = float(eager["recovery"]["sampling_wall_seconds"])
    eager_metrics = eager["selection"]["raw_validation_metrics"]
    rows = {}
    eligible = []
    for name, data in variants.items():
        seconds = float(data["recovery"]["sampling_wall_seconds"])
        metrics = data["selection"]["raw_validation_metrics"]
        deltas = {
            label: abs(float(metrics[key]) - float(eager_metrics[key])) / max(abs(float(eager_metrics[key])), 1e-12)
            for label, key in METRICS.items()
        }
        speedup = eager_seconds / seconds
        projected_hours = 72.96 / speedup
        accepted = name != "eager_fp32" and speedup >= 1.52 and max(deltas.values()) <= 0.01
        if accepted:
            eligible.append((speedup, name))
        rows[name] = {
            "sampling_wall_seconds": seconds,
            "compile_warmup_seconds": float(data["recovery"].get("compile_warmup_seconds", 0.0)),
            "speedup_vs_eager": speedup,
            "projected_full_outer_hours": projected_hours,
            "relative_metric_deltas_vs_eager": deltas,
            "max_relative_metric_delta": max(deltas.values()),
            "accepted": accepted,
            "raw_validation_metrics": {label: float(metrics[key]) for label, key in METRICS.items()},
        }
    selected = max(eligible)[1] if eligible else None
    result = {
        "schema": "ratd_weather_validation_acceleration_gate_v1",
        "status": "acceleration_gate_complete",
        "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "Weather",
        "protocol": {"seq_len": 336, "pred_len": 192, "features": "M", "samples": 100, "seed": 2021, "diffusion_steps": 50},
        "test_access": "forbidden",
        "paper_level_eligible": False,
        "comparison_unit_eligible": False,
        "acceptance": {"minimum_speedup": 1.52, "maximum_relative_metric_delta": 0.01},
        "variants": rows,
        "selected_backend": selected,
        "disposition": "go" if selected else "no_go",
    }
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "selected_backend": selected}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
