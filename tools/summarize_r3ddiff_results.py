import argparse
import glob
import json
import os
import re


TARGETS = {
    "MMPD_ETTm1_192_appendix": {
        "mse": 0.355,
        "crps": 0.259,
    },
    "MMPD_ETTm1_table1_avg": {
        "mse": 0.337,
        "crps": 0.270,
    },
    "RATD_exchange_avg": {
        "mse": 0.013,
        "mae": 0.073,
        "crps": 0.339,
    },
    "RATD_weather_avg": {
        "mse": 0.281,
        "mae": 0.293,
        "crps": 0.301,
    },
    "RATD_electricity_avg": {
        "mse": 0.151,
        "mae": 0.246,
        "crps": 0.373,
    },
    "RATD_wind_avg": {
        "mse": 0.784,
        "mae": 0.579,
        "crps": 0.673,
    },
}


def is_diagnostic_name(name):
    lower = name.lower()
    diagnostic_terms = [
        "smoke",
        "small",
        "tiny",
        "modes_eval_cpu",
        "eval_top3",
        "frozen_eval",
        "full_budget_eval",
    ]
    return any(term in lower for term in diagnostic_terms) or is_budget_limited_name(name)


def is_fixed_query_audit_name(name):
    lower = name.lower()
    return "frozen_eval" in lower or "full_budget_eval" in lower


def is_budget_limited_name(name):
    lower = name.lower()
    return bool(re.search(r"(?:^|_)q\d+(?:_|$)", lower) or re.search(r"(?:^|_)s\d+(?:_|$)", lower))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pick_metric(row, *names):
    for name in names:
        if name in row:
            return row[name]
    return None


def collect(root):
    paths = glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True)
    paths += glob.glob(os.path.join(root, "**", "mode_metrics.json"), recursive=True)
    paths += glob.glob(os.path.join(root, "**", "calibration_metrics.json"), recursive=True)
    rows = []
    for path in sorted(set(paths)):
        data = load_json(path)
        name = os.path.relpath(os.path.dirname(path), root)
        max_channels = data.get("max_channels", 0)
        pair_corr_channels = data.get("pair_corr_channels", 0)
        if not max_channels:
            match = re.search(r"_mc(\d+)", name)
            max_channels = int(match.group(1)) if match else 0
        if not pair_corr_channels:
            match = re.search(r"_pc(\d+)", name)
            pair_corr_channels = int(match.group(1)) if match else 0
        mse = pick_metric(data, "test_sample_mean_mse", "sample_mean_mse")
        mae = pick_metric(data, "test_sample_mean_mae", "sample_mean_mae")
        crps = pick_metric(data, "test_crps_sample", "sample_crps", "test_crps_quantile_d3u", "sample_crps_quantile_d3u")
        crps_sum = pick_metric(
            data,
            "test_crps_sum_quantile_d3u",
            "sample_crps_sum_quantile_d3u",
            "test_crps_sum_sample",
            "sample_crps_sum",
        )
        budget_limited = is_budget_limited_name(name)
        diagnostic = is_diagnostic_name(name) or bool(max_channels)
        fixed_query_audit = is_fixed_query_audit_name(name)
        rows.append(
            {
                "name": name,
                "file": path,
                "diagnostic": diagnostic,
                "fixed_query_audit": fixed_query_audit,
                "budget_limited": budget_limited,
                "mse": mse,
                "mae": mae,
                "crps": crps,
                "crps_sum": crps_sum,
                "base_mse": pick_metric(data, "test_base_mse", "base_mse"),
                "picp90": pick_metric(data, "test_picp90"),
                "sample_std": pick_metric(data, "test_sample_std_mean"),
                "best_epoch": data.get("best_epoch"),
                "top_k": data.get("top_k"),
                "max_channels": max_channels,
                "pair_corr_channels": pair_corr_channels,
                "shrink_alpha": data.get("shrink_alpha"),
                "prior_shrink_mode": data.get("prior_shrink_mode"),
                "prior_shrink_tau": data.get("prior_shrink_tau"),
                "softmax_temperature": data.get("softmax_temperature"),
                "retrieval_bank_scale": data.get("retrieval_bank_scale"),
                "consistency_weight": data.get("consistency_weight"),
                "common_noise_train": data.get("common_noise_train"),
                "common_noise_sample": data.get("common_noise_sample"),
                "joint_uncert_weight": data.get("joint_uncert_weight"),
                "common_head_scale": data.get("common_head_scale"),
                "best_scale": data.get("best_scale"),
                "calibration_mode": data.get("calibration_mode"),
                "best_sum_scale": data.get("best_sum_scale"),
                "best_residual_scale": data.get("best_residual_scale"),
                "best_gen_scale": data.get("best_gen_scale"),
                "best_retrieval_scale": data.get("best_retrieval_scale"),
                "select_metric": data.get("select_metric"),
            }
        )
    return rows


def add_target_gaps(row):
    for target_name, target in TARGETS.items():
        if row["mse"] is not None and "mse" in target:
            row[target_name + "_mse_gap"] = row["mse"] - target["mse"]
        if row["crps"] is not None and "crps" in target:
            row[target_name + "_crps_gap"] = row["crps"] - target["crps"]
    return row


def main():
    parser = argparse.ArgumentParser(description="Summarize R3D-Diff metrics and target gaps.")
    parser.add_argument("--root", default="r3ddiff_analysis")
    parser.add_argument("--output", default="r3ddiff_analysis/r3ddiff_results_summary.json")
    parser.add_argument("--sort_by", default="crps")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument(
        "--include_diagnostics",
        action="store_true",
        default=False,
        help="Include smoke, fixed-query audit, and other diagnostic runs in the printed top table.",
    )
    args = parser.parse_args()

    rows = [add_target_gaps(row) for row in collect(args.root)]
    rows = [row for row in rows if row.get(args.sort_by) is not None]
    rows.sort(key=lambda row: row[args.sort_by])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"targets": TARGETS, "rows": rows}, f, indent=2)

    display_rows = rows if args.include_diagnostics else [row for row in rows if not row.get("diagnostic")]

    cols = [
        "name",
        "diagnostic",
        "fixed_query_audit",
        "budget_limited",
        "mse",
        "mae",
        "crps",
        "crps_sum",
        "base_mse",
        "picp90",
        "top_k",
        "max_channels",
        "pair_corr_channels",
        "shrink_alpha",
        "prior_shrink_mode",
        "prior_shrink_tau",
        "softmax_temperature",
        "retrieval_bank_scale",
        "consistency_weight",
        "common_noise_train",
        "common_noise_sample",
        "joint_uncert_weight",
        "common_head_scale",
        "best_scale",
        "calibration_mode",
        "best_sum_scale",
        "best_residual_scale",
        "best_gen_scale",
        "best_retrieval_scale",
        "select_metric",
    ]
    print("\t".join(cols))
    for row in display_rows[: args.top]:
        print("\t".join("" if row.get(col) is None else str(row.get(col)) for col in cols))


if __name__ == "__main__":
    main()
