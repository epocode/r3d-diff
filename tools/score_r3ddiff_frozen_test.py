"""Score only the raw and validation-frozen rows of a diagnostic test cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.sample_r3ddiff_compact_test import EVIDENCE_CLASS, SCHEMA, _selection
from tools.sample_r3ddiff_compact_validation import atomic_json, json_identity
from tools.r3ddiff_compact_test_cache import file_sha256
from tools.score_cached_r3ddiff_samples import evaluate_scaled, load_cache


RESULT_SCHEMA = "traffic_single_seed_diagnostic_test_metrics_v1"


def _load_or_score(path: Path, binding: dict, cache, sum_scale: float, residual_scale: float) -> dict:
    if path.exists():
        value = json.loads(path.read_text())
        if value.get("binding") != binding:
            raise RuntimeError("existing fixed test score binding differs: {}".format(path))
        return value
    metrics = evaluate_scaled(cache, sum_scale, residual_scale, chunk_size=1)
    value = {
        "binding": binding,
        "sum_scale": float(sum_scale),
        "residual_scale": float(residual_scale),
        "metrics": metrics,
    }
    atomic_json(path, value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a frozen Traffic diagnostic test without selection.")
    parser.add_argument("--sample_root", required=True)
    parser.add_argument("--validation_selection", required=True)
    parser.add_argument("--expected_validation_selection_sha256", required=True)
    parser.add_argument("--expected_validation_protocol_sha256", required=True)
    parser.add_argument("--test_protocol_sha256", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--expected_model_sha256", required=True)
    parser.add_argument("--expected_test_queries", type=int, default=3317)
    parser.add_argument("--expected_num_samples", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.expected_test_queries != 3317 or args.expected_num_samples != 100:
        raise ValueError("frozen test coverage differs")
    root = Path(args.sample_root)
    selection = _selection(
        Path(args.validation_selection),
        args.expected_validation_selection_sha256,
        args.expected_validation_protocol_sha256,
    )
    sample_manifest_path = root / "sample_manifest.json"
    completion_path = root / "completion.json"
    sample_manifest = json.loads(sample_manifest_path.read_text())
    completion = json.loads(completion_path.read_text())
    if (
        sample_manifest.get("schema") != SCHEMA
        or sample_manifest.get("evidence_class") != EVIDENCE_CLASS
        or sample_manifest.get("paper_level_eligible") != 0
        or sample_manifest.get("test_loaded") != 1
        or sample_manifest.get("test_protocol_sha256") != args.test_protocol_sha256
        or sample_manifest.get("validation_selection_sha256") != args.expected_validation_selection_sha256
        or sample_manifest.get("checkpoint_sha256") != args.expected_checkpoint_sha256
        or sample_manifest.get("model_sha256") != args.expected_model_sha256
        or sample_manifest.get("test_queries") != args.expected_test_queries
        or sample_manifest.get("num_samples") != args.expected_num_samples
    ):
        raise RuntimeError("test sample manifest differs from frozen scoring plan")
    parts = completion.get("parts", [])
    if (
        completion.get("state") != "complete"
        or completion.get("test_loaded") != 1
        or completion.get("validation_reselection") != 0
        or completion.get("test_queries") != args.expected_test_queries
        or completion.get("num_samples") != args.expected_num_samples
        or len(parts) != 830
        or [row.get("part_index") for row in parts] != list(range(830))
        or sum(int(row.get("rows", 0)) for row in parts) != args.expected_test_queries
    ):
        raise RuntimeError("test completion coverage differs")
    cache = load_cache(str(root), "test", force_parts=True)
    if cache.num_samples != args.expected_num_samples:
        raise RuntimeError("test sample count differs")
    binding = {
        "sample_manifest_sha256": file_sha256(sample_manifest_path),
        "completion_sha256": file_sha256(completion_path),
        "validation_selection_sha256": args.expected_validation_selection_sha256,
        "test_protocol_sha256": args.test_protocol_sha256,
        "checkpoint_sha256": args.expected_checkpoint_sha256,
        "model_sha256": args.expected_model_sha256,
        "test_queries": args.expected_test_queries,
        "num_samples": args.expected_num_samples,
        "validation_reselection": 0,
    }
    binding["identity"] = json_identity(binding)
    raw = _load_or_score(root / "fixed_test_score_raw.json", binding, cache, 1.0, 1.0)
    calibrated = _load_or_score(root / "fixed_test_score_calibrated.json", binding, cache, 1.5, 0.25)
    raw_metrics = raw["metrics"]
    calibrated_metrics = calibrated["metrics"]
    calibration_by_metric = {
        row["metric"]: row for row in selection["metric_specific_calibration"]
    }
    expected_rows = {
        "crps": ("val_crps_sample", 1.5, 0.25),
        "crps_sum": ("val_crps_sum_quantile_d3u", 1.5, 0.25),
    }
    if set(calibration_by_metric) != set(expected_rows):
        raise RuntimeError("validation selection metric-specific rows differ from frozen protocol")
    for metric, (metric_key, sum_scale, residual_scale) in expected_rows.items():
        row = calibration_by_metric[metric]
        if (
            row.get("metric_key") != metric_key
            or float(row.get("best_sum_scale")) != sum_scale
            or float(row.get("best_residual_scale")) != residual_scale
        ):
            raise RuntimeError("validation selection calibration differs from frozen protocol")
    mse_change = raw_metrics["sample_mean_mse"] / raw_metrics["base_mse"] - 1.0
    mae_change = raw_metrics["sample_mean_mae"] / raw_metrics["base_mae"] - 1.0
    result = {
        "schema": RESULT_SCHEMA,
        "evidence_class": EVIDENCE_CLASS,
        "historically_test_exposed": 1,
        "prospective_untouched": 0,
        "paper_level_eligible": 0,
        "test_loaded": 1,
        "validation_reselection": 0,
        "binding": binding,
        "scorer_sha256": file_sha256(Path(__file__)),
        "selected_power": 2.0,
        "raw": raw,
        "metric_specific": [
            {
                "metric": "sample_crps",
                "sum_scale": 1.5,
                "residual_scale": 0.25,
                "validation_value": calibration_by_metric["crps"]["validation_value"],
                "test_value": calibrated_metrics["crps_sample"],
                "full_test_metrics": calibrated_metrics,
            },
            {
                "metric": "d3u_style_crps_sum",
                "sum_scale": 1.5,
                "residual_scale": 0.25,
                "validation_value": calibration_by_metric["crps_sum"]["validation_value"],
                "test_value": calibrated_metrics["crps_sum_quantile_d3u"],
                "full_test_metrics": calibrated_metrics,
            },
        ],
        "point_gate_observation": {
            "mse_change_vs_backbone": mse_change,
            "mae_change_vs_backbone": mae_change,
            "pass": mse_change <= 0.01 + 1e-12 and mae_change <= 0.01 + 1e-12,
            "selection_effect": "none_test_cannot_change_frozen_configuration",
        },
    }
    result_path = root / "test_metrics.json"
    if result_path.exists():
        if json.loads(result_path.read_text()) != result:
            raise RuntimeError("immutable final test metrics differ")
    else:
        atomic_json(result_path, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
