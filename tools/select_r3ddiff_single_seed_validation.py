"""Select single-seed power and calibration from validation parts only."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.score_cached_r3ddiff_samples import (
    cache_identity,
    evaluate_scaled,
    evaluate_selection_sweep,
    load_cache,
)


POWERS = (0.5, 1.0, 2.0)
SUM_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
RESIDUAL_SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TIE_EPSILON = 1e-6


def power_name(power):
    return "power_{}".format(str(power).replace(".", "p"))


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def select_power(rows):
    admissible = [row for row in rows if row["point_gate_pass"]]
    if not admissible:
        raise RuntimeError("no power candidate passes the 1% point non-regression gate")
    best_primary = min(row["crps_sample"] for row in admissible)
    tied = [row for row in admissible if row["crps_sample"] <= best_primary + TIE_EPSILON]
    return min(
        tied,
        key=lambda row: (
            row["crps_sum_quantile_d3u"],
            max(row["mse_degradation"], row["mae_degradation"]),
            abs(math.log2(row["power"])),
            row["power"],
        ),
    )


def select_scale(sweep, metric):
    primary = "val_crps_sample" if metric == "crps" else "val_crps_sum_quantile_d3u"
    other = "val_crps_sum_quantile_d3u" if metric == "crps" else "val_crps_sample"
    best_value = min(row[primary] for row in sweep)
    tied = [row for row in sweep if row[primary] <= best_value + TIE_EPSILON]
    return min(
        tied,
        key=lambda row: (
            row[other],
            abs(math.log2(row["sum_scale"])) + abs(math.log2(row["residual_scale"])),
            row["sum_scale"],
            row["residual_scale"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description="Validation-only single-seed power/calibration selection.")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--protocol_sha256", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--expected_model_sha256", required=True)
    parser.add_argument("--dataset", choices=["Traffic", "Weather"], default="Traffic")
    parser.add_argument(
        "--selection_schema",
        default="traffic_single_seed_diagnostic_validation_selection_v1",
    )
    parser.add_argument(
        "--evidence_class",
        default="single_seed_diagnostic_validation_only",
    )
    parser.add_argument("--expected_queries", type=int, default=1565)
    parser.add_argument("--chunk_size", type=int, default=1)
    parser.add_argument(
        "--powers",
        default="0.5,1.0,2.0",
        help="Comma-separated sampled power candidates. No-Retrieval uses the single placeholder 1.0.",
    )
    parser.add_argument(
        "--power_selection_mode",
        choices=["validation_selected", "not_applicable"],
        default="validation_selected",
    )
    args = parser.parse_args()
    if "test" in args.output_root.lower():
        raise ValueError("output root contains forbidden test token")
    root = Path(args.output_root)
    powers = tuple(float(value) for value in args.powers.split(",") if value)
    if not powers or len(set(powers)) != len(powers) or any(power not in POWERS for power in powers):
        raise ValueError("powers must be a unique non-empty subset of 0.5,1.0,2.0")
    if args.power_selection_mode == "not_applicable" and powers != (1.0,):
        raise ValueError("not_applicable power selection requires the single placeholder power 1.0")
    power_rows = []
    caches = {}
    completion_hashes = {}
    observed_num_samples = None
    for power in powers:
        candidate = root / power_name(power)
        sample_manifest = json.loads((candidate / "sample_manifest.json").read_text())
        completion_path = candidate / "completion.json"
        completion = json.loads(completion_path.read_text())
        if completion.get("state") != "complete" or completion.get("test_loaded") != 0:
            raise RuntimeError("incomplete or non-isolated power cache: {}".format(candidate))
        if sample_manifest.get("uncert_noise_power") != power:
            raise RuntimeError("power manifest mismatch")
        if sample_manifest.get("protocol_sha256") != args.protocol_sha256:
            raise RuntimeError("protocol mismatch")
        if sample_manifest.get("checkpoint_sha256") != args.expected_checkpoint_sha256:
            raise RuntimeError("checkpoint mismatch")
        if sample_manifest.get("model_sha256") != args.expected_model_sha256:
            raise RuntimeError("model mismatch")
        if sample_manifest.get("dataset", "Traffic") != args.dataset:
            raise RuntimeError("dataset mismatch")
        if sample_manifest.get("evidence_class") != args.evidence_class:
            raise RuntimeError("evidence class mismatch")
        if completion.get("validation_queries") != args.expected_queries:
            raise RuntimeError("validation coverage mismatch")
        cache = load_cache(str(candidate), "val", force_parts=True)
        if observed_num_samples is None:
            observed_num_samples = cache.num_samples
        elif cache.num_samples != observed_num_samples:
            raise RuntimeError("power caches use different sample counts")
        metrics = evaluate_scaled(cache, 1.0, 1.0, args.chunk_size)
        if cache.num_rows != args.expected_queries:
            raise RuntimeError("streamed validation coverage mismatch")
        mse_deg = metrics["sample_mean_mse"] / metrics["base_mse"] - 1.0
        mae_deg = metrics["sample_mean_mae"] / metrics["base_mae"] - 1.0
        row = {"power": power, **metrics}
        row["mse_degradation"] = mse_deg
        row["mae_degradation"] = mae_deg
        row["point_gate_pass"] = mse_deg <= 0.01 + 1e-12 and mae_deg <= 0.01 + 1e-12
        power_rows.append(row)
        caches[power] = cache
        completion_hashes[str(power)] = file_sha256(completion_path)

    selected_power_row = select_power(power_rows)
    selected_power = selected_power_row["power"]
    selected_root = root / power_name(selected_power)
    selected_cache = caches[selected_power]
    identity = cache_identity(selected_cache, str(selected_root), "val")
    configurations = [(a, b) for a in SUM_SCALES for b in RESIDUAL_SCALES]
    sweep_path = root / "calibration_sweep_state.jsonl"
    sweep = evaluate_selection_sweep(
        selected_cache,
        configurations,
        args.chunk_size,
        str(sweep_path),
        identity,
        progress_interval=30.0,
    )
    selected = []
    for metric in ("crps", "crps_sum"):
        row = select_scale(sweep, metric)
        key = "val_crps_sample" if metric == "crps" else "val_crps_sum_quantile_d3u"
        selected.append({
            "metric": metric,
            "metric_key": key,
            "best_sum_scale": row["sum_scale"],
            "best_residual_scale": row["residual_scale"],
            "validation_value": row[key],
        })
    result = {
        "schema": args.selection_schema,
        "dataset": args.dataset,
        "evidence_class": args.evidence_class,
        "paper_level_eligible": 0,
        "test_access": "forbidden",
        "test_loaded": 0,
        "training_seed": 2021,
        "protocol_sha256": args.protocol_sha256,
        "checkpoint_sha256": args.expected_checkpoint_sha256,
        "model_sha256": args.expected_model_sha256,
        "validation_queries": args.expected_queries,
        "num_samples": observed_num_samples,
        "power_grid": list(powers),
        "power_rows_raw": power_rows,
        "selected_power": selected_power,
        "power_selection_metric": (
            "sample_crps"
            if args.power_selection_mode == "validation_selected"
            else "not_applicable_zero_retrieval_uncertainty"
        ),
        "point_gate": "mse_and_mae_each_no_more_than_1_percent_vs_validation_backbone",
        "calibration_grid": {
            "sum_scales": list(SUM_SCALES),
            "residual_scales": list(RESIDUAL_SCALES),
            "rows": len(configurations),
        },
        "metric_specific_calibration": selected,
        "raw_row_retained": {"sum_scale": 1.0, "residual_scale": 1.0},
        "sample_completion_sha256": completion_hashes,
        "sample_cache_identity": identity,
        "calibration_sweep": sweep,
    }
    selection_path = root / "validation_selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != result:
            raise RuntimeError("immutable validation selection differs")
    else:
        atomic_json(selection_path, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
