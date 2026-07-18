import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from tools.calibrate_r3ddiff_sampling import (
    apply_retrieval_blend,
    apply_scale,
    apply_sum_decomp_scale,
    calibration_center,
    evaluate_samples,
    generate_samples,
    parse_scales,
)
from tools.sweep_r3ddiff_sampling import load_model
from tools.train_reliability_gate import set_seed


def sample_cache_path(output_dir, split_name):
    return os.path.join(output_dir, "{}_samples.npz".format(split_name))


def load_sample_cache(output_dir, split_name):
    path = sample_cache_path(output_dir, split_name)
    if not os.path.exists(path):
        return None
    cached = {}
    with np.load(path, allow_pickle=False) as loaded:
        for key in loaded.files:
            value = loaded[key]
            cached[key] = value.item() if value.shape == () else value
    print("loaded {} sample cache: {}".format(split_name, path), flush=True)
    return cached


def save_sample_cache(output_dir, split_name, samples):
    path = sample_cache_path(output_dir, split_name)
    np.savez_compressed(path, **samples)
    print("saved {} sample cache: {}".format(split_name, path), flush=True)


def build_sweep(mode, val_samples, val_center, val_retrieval, scales, sum_scales, residual_scales, gen_scales, retrieval_scales):
    sweep = []
    if mode == "joint":
        for scale in scales:
            scaled = apply_scale(val_samples["samples"], val_center, scale)
            row = {"scale": scale, "sum_scale": scale, "residual_scale": scale, "gen_scale": scale, "retrieval_scale": 0.0}
            row.update(evaluate_samples(scaled, val_samples["target"], val_samples["mu"], "val"))
            sweep.append(row)
    elif mode == "sum_decomp":
        for sum_scale in sum_scales:
            for residual_scale in residual_scales:
                scaled = apply_sum_decomp_scale(val_samples["samples"], val_center, sum_scale, residual_scale)
                row = {
                    "scale": None,
                    "sum_scale": sum_scale,
                    "residual_scale": residual_scale,
                    "gen_scale": None,
                    "retrieval_scale": 0.0,
                }
                row.update(evaluate_samples(scaled, val_samples["target"], val_samples["mu"], "val"))
                sweep.append(row)
    elif mode == "retrieval_blend":
        for gen_scale in gen_scales:
            for retrieval_scale in retrieval_scales:
                scaled = apply_retrieval_blend(val_samples["samples"], val_center, val_retrieval, gen_scale, retrieval_scale)
                row = {
                    "scale": None,
                    "sum_scale": None,
                    "residual_scale": None,
                    "gen_scale": gen_scale,
                    "retrieval_scale": retrieval_scale,
                }
                row.update(evaluate_samples(scaled, val_samples["target"], val_samples["mu"], "val"))
                sweep.append(row)
    else:
        raise ValueError("unknown calibration mode {}".format(mode))
    return sweep


def apply_best(mode, samples, center, retrieval, best):
    if mode == "joint":
        return apply_scale(samples["samples"], center, best["scale"])
    if mode == "sum_decomp":
        return apply_sum_decomp_scale(samples["samples"], center, best["sum_scale"], best["residual_scale"])
    if mode == "retrieval_blend":
        return apply_retrieval_blend(samples["samples"], center, retrieval, best["gen_scale"], best["retrieval_scale"])
    raise ValueError("unknown calibration mode {}".format(mode))


def main():
    parser = argparse.ArgumentParser(description="Run multiple R3D-Diff calibration modes after generating samples once.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_queries", type=int, default=2048)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--init_mode", choices=["prior", "noise"], default="prior")
    parser.add_argument("--start_t", type=int, default=30)
    parser.add_argument("--x0_clip", type=float, default=3.0)
    parser.add_argument("--base_noise_scale", type=float, default=1.0)
    parser.add_argument("--uncert_noise_scale", type=float, default=3.0)
    parser.add_argument("--uncert_noise_power", type=float, default=1.0)
    parser.add_argument("--common_noise_sample", type=float, default=0.0)
    parser.add_argument("--joint_uncert_weight", type=float, default=None)
    parser.add_argument("--center_samples", choices=["none", "prior", "zero"], default="prior")
    parser.add_argument("--calibration_center", choices=["sample_mean", "mu", "prior"], default="sample_mean")
    parser.add_argument("--calibration_modes", default="sum_decomp retrieval_blend")
    parser.add_argument("--select_metrics", default="crps crps_sum")
    parser.add_argument("--scales", default="0.5 0.75 1.0 1.25 1.5")
    parser.add_argument("--sum_scales", default="")
    parser.add_argument("--residual_scales", default="")
    parser.add_argument("--gen_scales", default="")
    parser.add_argument("--retrieval_scales", default="")
    parser.add_argument("--prior_mode", default="")
    parser.add_argument("--shrink_alpha", type=float, default=None)
    parser.add_argument(
        "--prior_shrink_mode",
        choices=[
            "global",
            "uncertainty",
            "residual_consistency",
            "element_uncertainty",
            "similarity_entropy",
            "adaptive",
            "element_adaptive",
        ],
        default=None,
    )
    parser.add_argument("--prior_shrink_tau", type=float, default=None)
    parser.add_argument("--softmax_temperature", type=float, default=None)
    parser.add_argument("--retrieval_bank_scale", type=float, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--sample_chunk_size",
        type=int,
        default=1,
        help="Number of Monte Carlo samples to generate per denoising call; 1 preserves the original serial loop.",
    )
    parser.add_argument(
        "--query_chunk_size",
        type=int,
        default=0,
        help="Optional query sub-batch size inside eval batches for finer-grained resumable cache parts.",
    )
    parser.add_argument(
        "--sample_part_cache_dir",
        default="",
        help="Optional directory for resumable per-batch sample parts before final split caches are assembled.",
    )
    parser.add_argument(
        "--generate_only_split",
        choices=["val", "test"],
        default="",
        help="Generate or resume only one split and exit before calibration.",
    )
    parser.add_argument(
        "--parts_only",
        action="store_true",
        help="With --generate_only_split, keep durable part files without assembling a large split array in memory.",
    )
    parser.add_argument(
        "--strict_part_cache",
        action="store_true",
        help="Validate existing parts/chunks and abort on incompatibility instead of overwriting or blindly skipping.",
    )
    parser.add_argument(
        "--indexed_part_seeds",
        action="store_true",
        help="Derive each sample chunk RNG seed from seed/split/part/offset for interruption-stable resume.",
    )
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--data_parallel_devices",
        default="",
        help="Optional comma/space-separated logical CUDA device ids used to parallelize the denoiser in one process.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false; refusing CPU fallback.")
    device = torch.device(args.device)
    model, saved, residual_mean, residual_std = load_model(args.checkpoint, device)
    if args.data_parallel_devices:
        if device.type != "cuda":
            parser.error("--data_parallel_devices requires --device cuda")
        device_ids = [
            int(item)
            for item in args.data_parallel_devices.replace(",", " ").split()
            if item
        ]
        if not device_ids:
            parser.error("--data_parallel_devices did not contain any device ids")
        if device_ids[0] != 0:
            parser.error("--data_parallel_devices must start with logical device 0")
        visible = torch.cuda.device_count()
        invalid = [item for item in device_ids if item < 0 or item >= visible]
        if invalid:
            parser.error(
                "--data_parallel_devices includes unavailable logical ids {}; visible device count is {}".format(
                    invalid, visible
                )
            )
        if len(set(device_ids)) != len(device_ids):
            parser.error("--data_parallel_devices contains duplicate ids")
        if len(device_ids) > 1:
            model.denoiser = torch.nn.DataParallel(
                model.denoiser,
                device_ids=device_ids,
                output_device=device_ids[0],
            )
        print("denoiser data parallel logical devices: {}".format(device_ids), flush=True)
    saved.top_k = args.top_k

    scales = parse_scales(args.scales)
    sum_scales = parse_scales(args.sum_scales) if args.sum_scales else scales
    residual_scales = parse_scales(args.residual_scales) if args.residual_scales else scales
    gen_scales = parse_scales(args.gen_scales) if args.gen_scales else scales
    retrieval_scales = parse_scales(args.retrieval_scales) if args.retrieval_scales else [0.0]
    modes = [item for item in args.calibration_modes.replace(",", " ").split() if item]
    metrics = [item for item in args.select_metrics.replace(",", " ").split() if item]

    if args.parts_only and not args.generate_only_split:
        parser.error("--parts_only requires --generate_only_split")
    if args.strict_part_cache and not args.sample_part_cache_dir:
        parser.error("--strict_part_cache requires --sample_part_cache_dir")
    if args.generate_only_split:
        result = generate_samples(
            model,
            saved,
            residual_mean,
            residual_std,
            args.generate_only_split,
            args,
            device,
        )
        print(json.dumps(result), flush=True)
        return

    val = load_sample_cache(args.output_dir, "val")
    if val is None:
        val = generate_samples(model, saved, residual_mean, residual_std, "val", args, device)
        save_sample_cache(args.output_dir, "val", val)
    test = load_sample_cache(args.output_dir, "test")
    if test is None:
        test = generate_samples(model, saved, residual_mean, residual_std, "test", args, device)
        save_sample_cache(args.output_dir, "test", test)
    val_center = calibration_center(val["samples"], val["mu"], val["prior_y"], args.calibration_center)
    test_center = calibration_center(test["samples"], test["mu"], test["prior_y"], args.calibration_center)

    index = []
    for mode in modes:
        sweep = build_sweep(
            mode,
            val,
            val_center,
            val["retrieval_deviation"],
            scales,
            sum_scales,
            residual_scales,
            gen_scales,
            retrieval_scales,
        )
        for select_metric in metrics:
            metric_key = "val_crps_sample" if select_metric == "crps" else "val_crps_sum_quantile_d3u"
            best = min(sweep, key=lambda row: row[metric_key])
            scaled_test = apply_best(mode, test, test_center, test["retrieval_deviation"], best)
            summary = {
                "checkpoint": args.checkpoint,
                "device": str(device),
                "max_queries": args.max_queries,
                "num_samples": args.num_samples,
                "sample_steps": args.sample_steps,
                "sample_chunk_size": val.get("sample_chunk_size", args.sample_chunk_size),
                "query_chunk_size": args.query_chunk_size,
                "start_t": args.start_t,
                "base_noise_scale": args.base_noise_scale,
                "uncert_noise_scale": args.uncert_noise_scale,
                "uncert_noise_power": val.get("uncert_noise_power", args.uncert_noise_power),
                "common_noise_sample": args.common_noise_sample,
                "joint_uncert_weight": val.get("joint_uncert_weight", None),
                "common_head_scale": val.get("common_head_scale", None),
                "max_channels": val.get("max_channels", 0),
                "center_samples": args.center_samples,
                "calibration_center": args.calibration_center,
                "calibration_mode": mode,
                "select_metric": select_metric,
                "best_scale": best["scale"],
                "best_sum_scale": best["sum_scale"],
                "best_residual_scale": best["residual_scale"],
                "best_gen_scale": best["gen_scale"],
                "best_retrieval_scale": best["retrieval_scale"],
                "prior_mode": val["prior_mode"],
                "top_k": val["top_k"],
                "shrink_alpha": val["shrink_alpha"],
                "prior_shrink_mode": val["prior_shrink_mode"],
                "prior_shrink_tau": val["prior_shrink_tau"],
                "softmax_temperature": val["softmax_temperature"],
                "retrieval_bank_scale": val["retrieval_bank_scale"],
                "val_sweep": sweep,
            }
            summary.update(best)
            summary.update(evaluate_samples(scaled_test, test["target"], test["mu"], "test"))
            subdir = os.path.join(args.output_dir, "{}_{}".format(mode, select_metric))
            os.makedirs(subdir, exist_ok=True)
            with open(os.path.join(subdir, "calibration_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(subdir, "calibration_metrics.txt"), "w", encoding="utf-8") as f:
                for key, value in summary.items():
                    if key != "val_sweep":
                        f.write("{}: {}\n".format(key, value))
            index.append({"mode": mode, "metric": select_metric, "path": subdir, "test_crps": summary["test_crps_sample"], "test_crps_sum": summary["test_crps_sum_quantile_d3u"]})
            print(json.dumps(index[-1]), flush=True)

    with open(os.path.join(args.output_dir, "calibration_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)


if __name__ == "__main__":
    main()
