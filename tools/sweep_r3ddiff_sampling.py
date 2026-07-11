import argparse
import json
import os
import sys
from argparse import Namespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from tools.train_reliability_gate import load_split, prepare_pairs, set_seed
from tools.train_r3ddiff_v0 import (
    R3DResidualDenoiser,
    ResidualDiffusion,
    build_retrieval_condition,
    evaluate,
    slice_split_channels,
)


def parse_list(value, cast):
    return [cast(x) for x in value.split(",") if x.strip()]


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = Namespace(**ckpt["args"])
    sample_split = slice_split_channels(load_split(saved.memory_dir, "train"), getattr(saved, "max_channels", 0))
    pred_len = sample_split["y"].shape[1]
    channels = sample_split["y"].shape[-1]
    denoiser = R3DResidualDenoiser(
        pred_len=pred_len,
        channels=channels,
        hidden=saved.hidden,
        layers=saved.layers,
        heads=saved.heads,
        dropout=saved.dropout,
        common_head_scale=getattr(saved, "common_head_scale", 0.0),
    )
    model = ResidualDiffusion(
        denoiser,
        saved.diffusion_steps,
        diffusion_mode=getattr(saved, "diffusion_mode", "ddpm"),
        bridge_noise_scale=getattr(saved, "bridge_noise_scale", 1.0),
        bridge_objective=getattr(saved, "bridge_objective", "delta"),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    residual_mean = ckpt["residual_mean"].astype(np.float32)
    residual_std = ckpt["residual_std"].astype(np.float32)
    return model, saved, residual_mean, residual_std


def build_pairs_and_conditions(saved, max_val_queries, max_test_queries, seed):
    train = slice_split_channels(load_split(saved.memory_dir, "train"), getattr(saved, "max_channels", 0))
    val = slice_split_channels(load_split(saved.memory_dir, "val"), getattr(saved, "max_channels", 0))
    test = slice_split_channels(load_split(saved.memory_dir, "test"), getattr(saved, "max_channels", 0))
    saved.max_val_queries = max_val_queries
    saved.max_test_queries = max_test_queries
    val_pairs = prepare_pairs(saved, train, val, "val", max_val_queries, seed + 1)
    test_pairs = prepare_pairs(saved, train, test, "test", max_test_queries, seed + 2)
    return val_pairs, test_pairs


def main():
    parser = argparse.ArgumentParser(description="Sweep R3D-Diff sampling calibration without retraining.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--start_t", default="10,20,30,40")
    parser.add_argument("--eta", default="0,0.1,0.3")
    parser.add_argument("--base_noise_scale", default="0.5,1.0,1.5")
    parser.add_argument("--uncert_noise_scale", default="0,0.5,1.0,2.0")
    parser.add_argument("--uncert_noise_power", default="1.0")
    parser.add_argument("--common_noise_sample", default="0,0.25,0.5")
    parser.add_argument("--x0_clip", default="2,3,5")
    parser.add_argument("--center_samples", default="none,prior")
    parser.add_argument("--shrink_alpha", default="")
    parser.add_argument("--prior_shrink_mode", default="")
    parser.add_argument("--prior_shrink_tau", default="")
    parser.add_argument("--softmax_temperature", default="")
    parser.add_argument("--prior_mode", default="")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--max_val_queries", type=int, default=1024)
    parser.add_argument("--max_test_queries", type=int, default=2048)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, saved, residual_mean, residual_std = load_model(args.checkpoint, device)
    val_pairs, test_pairs = build_pairs_and_conditions(saved, args.max_val_queries, args.max_test_queries, args.seed)
    shrink_values = parse_list(args.shrink_alpha, float) if args.shrink_alpha else [saved.shrink_alpha]
    shrink_mode_values = parse_list(args.prior_shrink_mode, str) if args.prior_shrink_mode else [
        getattr(saved, "prior_shrink_mode", "global")
    ]
    shrink_tau_values = parse_list(args.prior_shrink_tau, float) if args.prior_shrink_tau else [
        getattr(saved, "prior_shrink_tau", 0.5)
    ]
    temp_values = parse_list(args.softmax_temperature, float) if args.softmax_temperature else [saved.softmax_temperature]
    prior_modes = parse_list(args.prior_mode, str) if args.prior_mode else [saved.prior_mode]

    rows = []
    best = None
    rows_jsonl = os.path.join(args.output_dir, "sweep_rows.jsonl")
    partial_best_path = os.path.join(args.output_dir, "partial_best.json")
    if os.path.exists(rows_jsonl):
        os.remove(rows_jsonl)
    for prior_mode in prior_modes:
        for shrink_alpha in shrink_values:
            for prior_shrink_mode in shrink_mode_values:
                for prior_shrink_tau in shrink_tau_values:
                    for softmax_temperature in temp_values:
                        val_prior, val_uncert, _ = build_retrieval_condition(
                            val_pairs,
                            prior_mode,
                            softmax_temperature,
                            shrink_alpha,
                            prior_shrink_mode,
                            prior_shrink_tau,
                        )
                        for start_t in parse_list(args.start_t, int):
                            for eta in parse_list(args.eta, float):
                                for base_noise_scale in parse_list(args.base_noise_scale, float):
                                    for uncert_noise_scale in parse_list(args.uncert_noise_scale, float):
                                        for common_noise_sample in parse_list(args.common_noise_sample, float):
                                            for uncert_noise_power in parse_list(args.uncert_noise_power, float):
                                                for x0_clip in parse_list(args.x0_clip, float):
                                                    for center_samples in parse_list(args.center_samples, str):
                                                        eval_args = Namespace(
                                                            eval_batch_size=args.eval_batch_size,
                                                            num_samples=args.num_samples,
                                                            sample_steps=args.sample_steps,
                                                            eta=eta,
                                                            init_mode="prior",
                                                            start_t=start_t,
                                                            x0_clip=x0_clip,
                                                            base_noise_scale=base_noise_scale,
                                                            uncert_noise_scale=uncert_noise_scale,
                                                            uncert_noise_power=uncert_noise_power,
                                                            common_noise_sample=common_noise_sample,
                                                            center_samples=center_samples,
                                                        )
                                                        metrics = evaluate(
                                                            model,
                                                            val_pairs,
                                                            val_prior,
                                                            val_uncert,
                                                            residual_mean,
                                                            residual_std,
                                                            eval_args,
                                                            device,
                                                            "val",
                                                        )
                                                        row = {
                                                            "start_t": start_t,
                                                            "eta": eta,
                                                            "base_noise_scale": base_noise_scale,
                                                            "uncert_noise_scale": uncert_noise_scale,
                                                            "uncert_noise_power": uncert_noise_power,
                                                            "common_noise_sample": common_noise_sample,
                                                            "x0_clip": x0_clip,
                                                            "center_samples": center_samples,
                                                            "prior_mode": prior_mode,
                                                            "shrink_alpha": shrink_alpha,
                                                            "prior_shrink_mode": prior_shrink_mode,
                                                            "prior_shrink_tau": prior_shrink_tau,
                                                            "softmax_temperature": softmax_temperature,
                                                        }
                                                        row.update(metrics)
                                                        rows.append(row)
                                                        score = row["val_crps_sample"] + 0.2 * abs(row["val_picp90"] - 0.8)
                                                        if best is None or score < best["score"]:
                                                            best = {"score": score, "row": row}
                                                            with open(partial_best_path, "w", encoding="utf-8") as f:
                                                                json.dump(best, f, indent=2)
                                                        with open(rows_jsonl, "a", encoding="utf-8") as f:
                                                            f.write(json.dumps(row) + "\n")
                                                        print(json.dumps(row), flush=True)

    best_row = best["row"]
    test_prior, test_uncert, _ = build_retrieval_condition(
        test_pairs,
        best_row["prior_mode"],
        best_row["softmax_temperature"],
        best_row["shrink_alpha"],
        best_row["prior_shrink_mode"],
        best_row["prior_shrink_tau"],
    )
    test_args = Namespace(
        eval_batch_size=args.eval_batch_size,
        num_samples=args.num_samples,
        sample_steps=args.sample_steps,
        eta=best_row["eta"],
        init_mode="prior",
        start_t=best_row["start_t"],
        x0_clip=best_row["x0_clip"],
        base_noise_scale=best_row["base_noise_scale"],
        uncert_noise_scale=best_row["uncert_noise_scale"],
        uncert_noise_power=best_row.get("uncert_noise_power", 1.0),
        common_noise_sample=best_row["common_noise_sample"],
        center_samples=best_row["center_samples"],
    )
    test_metrics = evaluate(
        model,
        test_pairs,
        test_prior,
        test_uncert,
        residual_mean,
        residual_std,
        test_args,
        device,
        "test",
    )
    summary = {"best_val": best_row, "best_score": best["score"]}
    summary.update(test_metrics)

    with open(os.path.join(args.output_dir, "sweep_rows.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(args.output_dir, "sweep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "sweep_summary.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
