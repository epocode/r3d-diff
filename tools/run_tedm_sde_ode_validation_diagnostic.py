#!/usr/bin/env python3
"""Bounded validation-only TEDM SDE-versus-ODE diagnostic.

This command is deliberately separate from the formal sampling entry point.  It
can only read validation data, reuses already frozen SDE validation parts, and
writes deterministic ODE predictions beneath a distinct diagnostic root.
"""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_TOOL_PATH = REPO_ROOT / "tools" / "run_tedm_matched_336_192.py"
ALLOWED_DATASETS = ("ETTm1", "Weather")
DIAGNOSTIC_VERSION = "tedm_sde_ode_validation_diagnostic_v1"


def load_formal_tool():
    spec = importlib.util.spec_from_file_location("tedm_matched_adapter", FORMAL_TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def uniform_query_indices(np, total, count):
    if total < 1 or count < 1 or count > total:
        raise ValueError("query count must be in [1, total validation queries]")
    indices = np.linspace(0, total - 1, num=count, dtype="int64")
    if len(np.unique(indices)) != count:
        raise RuntimeError("uniform query selection produced duplicates")
    return indices


class MetricAccumulator:
    def __init__(self):
        self.elements = 0
        self.abs_error = 0.0
        self.squared_error = 0.0
        self.crps_term1_sum = 0.0
        self.crps_term2_sum = 0.0
        self.crps_sum_numerator = 0.0
        self.crps_sum_denominator = 0.0
        self.std_sum = 0.0
        self.std_elements = 0

    def update_point(self, np, prediction, target):
        error = prediction.astype("float32", copy=False) - target.astype("float32", copy=False)
        self.elements += int(error.size)
        self.abs_error += float(np.abs(error).sum(dtype="float64"))
        self.squared_error += float(np.square(error).sum(dtype="float64"))

    def update_ensemble(self, np, samples, target):
        samples = samples.astype("float32", copy=False)
        target = target.astype("float32", copy=False)
        self.update_point(np, samples.mean(axis=1), target)
        count = samples.shape[1]
        self.crps_term1_sum += float(np.abs(samples - target[:, None]).sum(dtype="float64")) / count
        sorted_samples = np.sort(samples, axis=1)
        coefficients = (2 * np.arange(1, count + 1, dtype="float32") - count - 1).reshape(
            1, count, 1, 1
        )
        self.crps_term2_sum += float((coefficients * sorted_samples).sum(dtype="float64")) / (count * count)
        sample_sum = samples.sum(axis=-1, dtype="float32")
        target_sum = target.sum(axis=-1, dtype="float32")
        for quantile in np.arange(0.05, 1.0, 0.05):
            forecast = np.quantile(sample_sum, quantile, axis=1)
            self.crps_sum_numerator += float(
                2.0
                * np.abs((forecast - target_sum) * ((target_sum <= forecast) - quantile)).sum(
                    dtype="float64"
                )
            )
        self.crps_sum_denominator += float(np.abs(target_sum).sum(dtype="float64"))
        std = samples.std(axis=1, dtype="float32")
        self.std_sum += float(std.sum(dtype="float64"))
        self.std_elements += int(std.size)

    def point_metrics(self):
        return {
            "mse": self.squared_error / self.elements,
            "mae": self.abs_error / self.elements,
        }

    def ensemble_metrics(self):
        metrics = self.point_metrics()
        metrics.update({
            "sample_crps": (self.crps_term1_sum - self.crps_term2_sum) / self.elements,
            "crps_sum_quantile_d3u": self.crps_sum_numerator
            / max(self.crps_sum_denominator, 1e-8)
            / 19.0,
            "sample_std_mean": self.std_sum / self.std_elements,
        })
        return metrics


def load_ode_part(path, runtime, target, query_index, checkpoint_sha256, query_plan_sha256):
    path = Path(path)
    if not path.exists():
        return None
    with runtime.np.load(path, allow_pickle=False) as loaded:
        prediction = loaded["prediction"].astype("float32", copy=True)
        existing_target = loaded["target"].astype("float32", copy=False)
        existing_index = int(loaded["query_index"].item())
        existing_checkpoint = str(loaded["checkpoint_sha256"].item())
        existing_plan = str(loaded["query_plan_sha256"].item())
    expected_shape = (1, runtime_tool.FROZEN["pred_len"], target.shape[-1])
    if tuple(prediction.shape) != expected_shape:
        raise RuntimeError(f"ODE part shape mismatch: {path}")
    if not runtime.np.array_equal(existing_target, target):
        raise RuntimeError(f"ODE part target mismatch: {path}")
    if existing_index != query_index or existing_checkpoint != checkpoint_sha256:
        raise RuntimeError(f"ODE part identity mismatch: {path}")
    if existing_plan != query_plan_sha256:
        raise RuntimeError(f"ODE part query-plan mismatch: {path}")
    if not runtime.np.isfinite(prediction).all():
        raise RuntimeError(f"non-finite ODE part: {path}")
    return prediction


def write_ode_part(path, runtime, prediction, target, query_index, checkpoint_sha256, query_plan_sha256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    runtime.np.savez(
        temporary,
        prediction=prediction.astype("float32", copy=False),
        target=target.astype("float32", copy=False),
        query_index=runtime.np.asarray(query_index, dtype="int64"),
        checkpoint_sha256=runtime.np.asarray(checkpoint_sha256),
        query_plan_sha256=runtime.np.asarray(query_plan_sha256),
    )
    os.replace(temporary, path)


def sample_ode(runtime, model, context):
    model.eval()
    schedule = model.noise_sch.eval()
    runtime_tool.install_exact_zero_scale_guard(schedule)
    sampler = runtime.Sampler(
        model.base,
        schedule,
        horizon=runtime_tool.FROZEN["pred_len"],
        seq_len=runtime_tool.FROZEN["seq_len"],
        past_k=model.config.dataloader.params.past_k,
        padding=runtime_tool.FROZEN["padding"],
        backward=True,
        deterministic=True,
        clamp=True,
        n_tracks=1,
        batch_size=1,
    )
    context = context.to(model.device)
    started = time.perf_counter()
    output = sampler.rollout(context)
    runtime.torch.cuda.synchronize(model.device)
    prediction = output[:, -runtime_tool.FROZEN["pred_len"] :, :].contiguous()
    if tuple(prediction.shape) != (
        context.shape[0],
        runtime_tool.FROZEN["pred_len"],
        context.shape[-1],
    ):
        raise RuntimeError(f"unexpected ODE shape: {tuple(prediction.shape)}")
    if not runtime.torch.isfinite(prediction).all():
        raise RuntimeError("non-finite TEDM ODE prediction")
    return prediction.cpu().numpy(), time.perf_counter() - started


def run(args):
    if not args.confirm_bounded_validation_diagnostic:
        raise RuntimeError("diagnostic requires --confirm-bounded-validation-diagnostic")
    if args.dataset not in ALLOWED_DATASETS:
        raise RuntimeError("diagnostic is restricted to ETTm1 and Weather")
    if args.ode_batch_size < 1:
        raise ValueError("ODE batch size must be positive")
    formal_run_dir = Path(args.formal_run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir == formal_run_dir or formal_run_dir in output_dir.parents:
        raise RuntimeError("diagnostic output must be outside the formal run directory")

    preflight = runtime_tool.build_preflight(args, dataset_names=[args.dataset])
    if preflight["status"] != "pass":
        raise RuntimeError("preflight failed: " + "; ".join(preflight["errors"]))
    runtime = runtime_tool.import_runtime(args.tedm_root)
    if not runtime.torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is forbidden")

    freeze_path = formal_run_dir / "validation_freeze.json"
    freeze = runtime_tool.load_json(freeze_path)
    checkpoint = Path(freeze["checkpoint"])
    checkpoint_sha256 = runtime_tool.sha256_file(checkpoint)
    protocol_sha256 = runtime_tool.sha256_file(runtime_tool.FORMAL_PROTOCOL_PATH)
    if freeze.get("dataset") != args.dataset:
        raise RuntimeError("validation freeze dataset mismatch")
    if checkpoint_sha256 != freeze.get("checkpoint_sha256"):
        raise RuntimeError("frozen checkpoint hash mismatch")
    if freeze.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError("validation freeze protocol mismatch")

    normalized, spec, scaler_hashes = runtime_tool.load_train_val_data(runtime, args, args.dataset)
    if scaler_hashes != freeze.get("scaler_hashes"):
        raise RuntimeError("validation freeze scaler mismatch")
    total_queries = runtime_tool.split_window_count(spec, "val")
    query_indices = uniform_query_indices(runtime.np, total_queries, args.queries)
    query_plan_bytes = query_indices.astype("int64", copy=False).tobytes()
    query_plan_sha256 = __import__("hashlib").sha256(query_plan_bytes).hexdigest()

    output_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "dataset": args.dataset,
        "split": "val",
        "selection": "uniform_linspace_including_endpoints",
        "total_validation_queries": total_queries,
        "selected_queries": query_indices.tolist(),
        "selected_query_count": len(query_indices),
        "query_plan_sha256": query_plan_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "protocol_sha256": protocol_sha256,
        "scaler_hashes": scaler_hashes,
        "tedm_source": preflight["tedm_source"],
        "test_accessed": False,
        "paper_level_eligible": False,
    }
    plan_path = output_dir / "query_plan.json"
    if plan_path.exists() and runtime_tool.load_json(plan_path) != plan:
        raise RuntimeError("existing diagnostic query plan mismatch")
    atomic_json(plan_path, plan)

    model, _ = runtime_tool.build_formal_model(runtime, args, args.dataset, spec["expected_features"])
    method = runtime_tool.METHOD_CONFIG[args.dataset]
    ema = runtime.EMA(
        model.base,
        beta=method["ema_decay"],
        update_every=method["ema_update_interval"],
    ).to(model.device)
    state = runtime.torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("dataset") != args.dataset or state.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError("checkpoint payload identity mismatch")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    model.base = ema.ema_model

    ode_metrics = MetricAccumulator()
    sde_metrics = MetricAccumulator()
    sde_parts_dir = formal_run_dir / "raw_val_parts"
    ode_parts_dir = output_dir / "ode_parts"
    split_range = spec["split_ranges"]["val"]
    started = time.time()
    ode_seconds = 0.0
    reused_ode_parts = 0
    completed = 0
    for batch_start in range(0, len(query_indices), args.ode_batch_size):
        batch_indices = [int(value) for value in query_indices[batch_start:batch_start + args.ode_batch_size]]
        rows = []
        missing_positions = []
        missing_contexts = []
        for offset, index in enumerate(batch_indices):
            position = batch_start + offset
            context, target = runtime_tool.context_target(
                runtime, normalized, split_range, index, past_k=method["past_k"]
            )
            target_np = target.numpy()
            sde_path = sde_parts_dir / f"part_{index:05d}.npz"
            sde_samples = runtime_tool.load_reusable_part(
                sde_path, runtime, target_np, index, checkpoint_sha256=checkpoint_sha256
            )
            if sde_samples is None:
                raise RuntimeError(f"required frozen SDE validation part is missing: {sde_path}")
            sde_metrics.update_ensemble(runtime.np, sde_samples, target_np)
            ode_path = ode_parts_dir / f"part_{position:05d}_query_{index:05d}.npz"
            prediction = load_ode_part(
                ode_path, runtime, target_np, index, checkpoint_sha256, query_plan_sha256
            )
            rows.append({
                "index": index,
                "target": target_np,
                "path": ode_path,
                "prediction": prediction,
            })
            if prediction is None:
                missing_positions.append(offset)
                missing_contexts.append(context)
            else:
                reused_ode_parts += 1

        if missing_contexts:
            runtime_tool.set_seed(
                runtime,
                runtime_tool.FROZEN["seed"] + 5100 + batch_indices[missing_positions[0]],
            )
            batched_context = runtime.torch.cat(missing_contexts, dim=0)
            predictions, seconds = sample_ode(runtime, model, batched_context)
            ode_seconds += seconds
            for prediction_index, row_position in enumerate(missing_positions):
                row = rows[row_position]
                prediction = predictions[prediction_index:prediction_index + 1]
                write_ode_part(
                    row["path"],
                    runtime,
                    prediction,
                    row["target"],
                    row["index"],
                    checkpoint_sha256,
                    query_plan_sha256,
                )
                row["prediction"] = prediction

        for row in rows:
            ode_metrics.update_point(runtime.np, row["prediction"], row["target"])
        completed += len(rows)
        atomic_json(output_dir / "status.json", {
            "status": "running",
            "dataset": args.dataset,
            "split": "val",
            "completed_queries": completed,
            "total_queries": len(query_indices),
            "latest_query_index": batch_indices[-1],
            "sde_parts_reused": completed,
            "ode_parts_reused": reused_ode_parts,
            "ode_batch_size": args.ode_batch_size,
            "test_accessed": False,
            "paper_level_eligible": False,
        })

    sde_result = sde_metrics.ensemble_metrics()
    ode_result = ode_metrics.point_metrics()
    result = {
        **plan,
        "status": "complete",
        "inference": {
            "sde": {
                "semantics": "official TEDM stochastic Euler-Maruyama branch; 100 raw tracks",
                "parts": str(sde_parts_dir),
                "regenerated": False,
                "metrics": sde_result,
            },
            "ode": {
                "semantics": "official TEDM deterministic probability-flow ODE Euler branch; one trajectory",
                "parts": str(ode_parts_dir),
                "metrics": ode_result,
                "probabilistic_metrics_applicable": False,
            },
        },
        "point_metric_change_ode_vs_sde_mean_percent": {
            "mse": 100.0 * (ode_result["mse"] / sde_result["mse"] - 1.0),
            "mae": 100.0 * (ode_result["mae"] / sde_result["mae"] - 1.0),
        },
        "elapsed_seconds": time.time() - started,
        "new_ode_sampling_seconds": ode_seconds,
        "ode_batch_size": args.ode_batch_size,
        "sde_parts_reused": len(query_indices),
        "ode_parts_reused": reused_ode_parts,
        "numerical_guard": runtime_tool.NUMERICAL_GUARD,
    }
    atomic_json(output_dir / "result.json", result)
    atomic_json(output_dir / "status.json", result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tedm-root", default="/home/epoc/coding/TEDM")
    parser.add_argument("--data-root", default="/home/epoc/coding/dataset")
    parser.add_argument("--dataset", required=True, choices=ALLOWED_DATASETS)
    parser.add_argument("--formal-run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--queries", type=int, default=512)
    parser.add_argument("--ode-batch-size", type=int, default=16)
    parser.add_argument("--confirm-bounded-validation-diagnostic", action="store_true")
    return parser


runtime_tool = load_formal_tool()


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
