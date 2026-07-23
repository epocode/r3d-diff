"""Score only raw and validation-frozen rows of a completed test cache."""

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
    parser = argparse.ArgumentParser(description="Score a frozen full test without reselection.")
    parser.add_argument("--sample_root", required=True)
    parser.add_argument("--validation_selection", required=True)
    parser.add_argument("--expected_validation_selection_sha256", required=True)
    parser.add_argument("--expected_validation_protocol_sha256", required=True)
    parser.add_argument("--test_protocol_sha256", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--expected_model_sha256", required=True)
    parser.add_argument("--expected_test_queries", type=int, default=3317)
    parser.add_argument("--expected_num_samples", type=int, default=100)
    parser.add_argument("--query_chunk_size", type=int, default=4)
    parser.add_argument("--dataset", default="Traffic")
    parser.add_argument("--sample_schema", default=SCHEMA)
    parser.add_argument("--result_schema", default=RESULT_SCHEMA)
    parser.add_argument("--evidence_class", default=EVIDENCE_CLASS)
    parser.add_argument(
        "--selection_schema",
        default="traffic_single_seed_diagnostic_validation_selection_v1",
    )
    parser.add_argument("--selected_power", type=float, default=2.0)
    parser.add_argument("--crps_sum_scale", type=float, default=1.5)
    parser.add_argument("--crps_residual_scale", type=float, default=0.25)
    parser.add_argument("--crps_sum_metric_sum_scale", type=float, default=1.5)
    parser.add_argument("--crps_sum_metric_residual_scale", type=float, default=0.25)
    parser.add_argument("--historically_test_exposed", type=int, choices=[0, 1], default=1)
    parser.add_argument("--prospective_untouched", type=int, choices=[0, 1], default=0)
    parser.add_argument("--paper_level_eligible", type=int, choices=[0, 1], default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.expected_test_queries <= 0
        or args.expected_num_samples != 100
        or args.query_chunk_size != 4
    ):
        raise ValueError("frozen test coverage differs")
    root = Path(args.sample_root)
    selection = _selection(
        Path(args.validation_selection),
        args.expected_validation_selection_sha256,
        args.expected_validation_protocol_sha256,
        expected_schema=args.selection_schema,
        expected_selected_power=args.selected_power,
        expected_crps_scales=(args.crps_sum_scale, args.crps_residual_scale),
        expected_crps_sum_scales=(
            args.crps_sum_metric_sum_scale,
            args.crps_sum_metric_residual_scale,
        ),
        expected_dataset=args.dataset,
    )
    sample_manifest_path = root / "sample_manifest.json"
    completion_path = root / "completion.json"
    sample_manifest = json.loads(sample_manifest_path.read_text())
    completion = json.loads(completion_path.read_text())
    if (
        sample_manifest.get("schema") != args.sample_schema
        or sample_manifest.get("dataset") != args.dataset
        or sample_manifest.get("evidence_class") != args.evidence_class
        or sample_manifest.get("paper_level_eligible") != args.paper_level_eligible
        or sample_manifest.get("historically_test_exposed") != args.historically_test_exposed
        or sample_manifest.get("prospective_untouched") != args.prospective_untouched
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
        or completion.get("schema") != args.sample_schema
        or completion.get("evidence_class") != args.evidence_class
        or completion.get("paper_level_eligible") != args.paper_level_eligible
        or len(parts) != (args.expected_test_queries + args.query_chunk_size - 1) // args.query_chunk_size
        or [row.get("part_index") for row in parts]
        != list(range((args.expected_test_queries + args.query_chunk_size - 1) // args.query_chunk_size))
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
        "dataset": args.dataset,
        "sample_schema": args.sample_schema,
        "result_schema": args.result_schema,
        "evidence_class": args.evidence_class,
        "selected_power": args.selected_power,
        "crps_scales": [args.crps_sum_scale, args.crps_residual_scale],
        "crps_sum_scales": [
            args.crps_sum_metric_sum_scale,
            args.crps_sum_metric_residual_scale,
        ],
    }
    binding["identity"] = json_identity(binding)
    raw = _load_or_score(root / "fixed_test_score_raw.json", binding, cache, 1.0, 1.0)
    raw_metrics = raw["metrics"]
    calibration_by_metric = {
        row["metric"]: row for row in selection["metric_specific_calibration"]
    }
    expected_rows = {
        "crps": ("val_crps_sample", args.crps_sum_scale, args.crps_residual_scale),
        "crps_sum": (
            "val_crps_sum_quantile_d3u",
            args.crps_sum_metric_sum_scale,
            args.crps_sum_metric_residual_scale,
        ),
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
    same_calibration = (
        args.crps_sum_scale == args.crps_sum_metric_sum_scale
        and args.crps_residual_scale == args.crps_sum_metric_residual_scale
    )
    crps_score = _load_or_score(
        root / ("fixed_test_score_calibrated.json" if same_calibration else "fixed_test_score_crps.json"),
        binding,
        cache,
        args.crps_sum_scale,
        args.crps_residual_scale,
    )
    crps_sum_score = (
        crps_score
        if same_calibration
        else _load_or_score(
            root / "fixed_test_score_crps_sum.json",
            binding,
            cache,
            args.crps_sum_metric_sum_scale,
            args.crps_sum_metric_residual_scale,
        )
    )
    mse_change = raw_metrics["sample_mean_mse"] / raw_metrics["base_mse"] - 1.0
    mae_change = raw_metrics["sample_mean_mae"] / raw_metrics["base_mae"] - 1.0
    result = {
        "schema": args.result_schema,
        "dataset": args.dataset,
        "evidence_class": args.evidence_class,
        "historically_test_exposed": args.historically_test_exposed,
        "prospective_untouched": args.prospective_untouched,
        "paper_level_eligible": args.paper_level_eligible,
        "test_loaded": 1,
        "validation_reselection": 0,
        "binding": binding,
        "scorer_sha256": file_sha256(Path(__file__)),
        "selected_power": args.selected_power,
        "raw": raw,
        "metric_specific": [
            {
                "metric": "sample_crps",
                "sum_scale": args.crps_sum_scale,
                "residual_scale": args.crps_residual_scale,
                "validation_value": calibration_by_metric["crps"]["validation_value"],
                "test_value": crps_score["metrics"]["crps_sample"],
                "full_test_metrics": crps_score["metrics"],
            },
            {
                "metric": "d3u_style_crps_sum",
                "sum_scale": args.crps_sum_metric_sum_scale,
                "residual_scale": args.crps_sum_metric_residual_scale,
                "validation_value": calibration_by_metric["crps_sum"]["validation_value"],
                "test_value": crps_sum_score["metrics"]["crps_sum_quantile_d3u"],
                "full_test_metrics": crps_sum_score["metrics"],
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
