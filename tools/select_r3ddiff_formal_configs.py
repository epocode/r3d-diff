import argparse
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.summarize_r3ddiff_results import collect


def infer_dataset(name):
    lower = name.lower()
    if "ettm1" in lower:
        return "ETTm1"
    if "weather" in lower:
        return "Weather"
    if "traffic" in lower:
        return "Traffic"
    if "exchange" in lower:
        return "Exchange"
    if "electric" in lower or "ecl" in lower:
        return "Electricity"
    return "Unknown"


def infer_horizon(name):
    lower = name.lower()
    patterns = [
        r"(?:ettm1|weather|traffic|exchange|ecl|electricity)[^0-9]+(?:96|336)_(96|192|336|720)",
        r"_(96|192|336|720)_PatchTST",
        r"_pl(96|192|336|720)",
    ]
    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            return int(match.group(1))
    return None


def parse_config_from_name(name):
    config = {}
    match = re.search(r"_tk([^_]+)", name)
    if match:
        config["top_k"] = int(float(match.group(1)))
    match = re.search(r"_sa([^_]+)", name)
    if match:
        config["shrink_alpha"] = float(match.group(1))
    match = re.search(r"_ps([^_]+)", name)
    if match:
        config["prior_shrink_mode"] = match.group(1)
    match = re.search(r"_pt([^_]+)", name)
    if match:
        config["prior_shrink_tau"] = float(match.group(1))
    match = re.search(r"_st([^_]+)", name)
    if match:
        config["softmax_temperature"] = float(match.group(1))
    match = re.search(r"_cw([^_]+)_cn([^_]+)_ju([^_]+)(?:_ch([^_]+))?", name)
    if match:
        config["consistency_weight"] = float(match.group(1))
        config["common_noise_train"] = float(match.group(2))
        config["joint_uncert_weight"] = float(match.group(3))
        if match.group(4) is not None:
            config["common_head_scale"] = float(match.group(4))
    match = re.search(r"_mc(\d+)", name)
    if match:
        config["max_channels"] = int(match.group(1))
    match = re.search(r"_pc(\d+)", name)
    if match:
        config["pair_corr_channels"] = int(match.group(1))
    match = re.search(r"_calibrated_([^_]+(?:_[^_]+)*)_(crps_sum|crps)$", name)
    if match:
        config["calibration_mode"] = match.group(1)
        config["select_metric"] = match.group(2)
    return config


def is_diagnostic(row):
    name = row.get("name", "").lower()
    if any(term in name for term in ["smoke", "small", "eval_top3", "modes_eval_cpu"]):
        return True
    return bool(row.get("max_channels"))


def get_config(row, key):
    if row.get(key) is not None:
        return row[key]
    return parse_config_from_name(row.get("name", "")).get(key)


def fmt_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "{:g}".format(value)
    return str(value)


def unique_values(rows, key, fallback):
    values = []
    for row in rows:
        value = get_config(row, key)
        if value is None:
            continue
        text = fmt_value(value)
        if text not in values:
            values.append(text)
    return values or fallback


def score_row(row, objective):
    if objective == "crps":
        return row.get("crps")
    if objective == "crps_sum":
        return row.get("crps_sum")
    crps = row.get("crps")
    crps_sum = row.get("crps_sum")
    if crps is None:
        return None
    if crps_sum is None:
        return crps
    return crps + 0.05 * crps_sum


def shell_quote_list(values):
    return " ".join(str(value) for value in values)


def make_formal_command(dataset, horizon, selected):
    top_k = unique_values(selected, "top_k", ["5"])
    shrink_alpha = unique_values(selected, "shrink_alpha", ["0.08"])
    prior_shrink_mode = unique_values(selected, "prior_shrink_mode", ["global"])
    prior_shrink_tau = unique_values(selected, "prior_shrink_tau", ["0.5"])
    softmax_temperature = unique_values(selected, "softmax_temperature", ["0.15"])
    retrieval_bank_scale = unique_values(selected, "retrieval_bank_scale", ["1.0"])
    consistency = unique_values(selected, "consistency_weight", ["0"])
    common_noise = unique_values(selected, "common_noise_train", ["0"])
    joint_uncert = unique_values(selected, "joint_uncert_weight", ["0"])
    common_head = unique_values(selected, "common_head_scale", ["0"])
    max_channels = unique_values(selected, "max_channels", ["0"])
    pair_corr_channels = unique_values(selected, "pair_corr_channels", ["0"])
    modes = unique_values(selected, "calibration_mode", ["sum_decomp"])
    metrics = unique_values(selected, "select_metric", ["crps", "crps_sum"])
    return (
        'GPU=2 DATASETS="{dataset}" HORIZONS="{horizon}" \\\n'
        'TOP_KS="{top_k}" \\\n'
        'SHRINK_ALPHAS="{shrink_alpha}" \\\n'
        'PRIOR_SHRINK_MODES="{prior_shrink_mode}" \\\n'
        'PRIOR_SHRINK_TAUS="{prior_shrink_tau}" \\\n'
        'SOFTMAX_TEMPERATURES="{softmax_temperature}" \\\n'
        'RETRIEVAL_BANK_SCALE="{retrieval_bank_scale}" \\\n'
        'CONSISTENCY_WEIGHTS="{consistency}" \\\n'
        'COMMON_NOISE_TRAINS="{common_noise}" \\\n'
        'JOINT_UNCERT_WEIGHTS="{joint_uncert}" \\\n'
        'COMMON_HEAD_SCALES="{common_head}" \\\n'
        'MAX_CHANNELS="{max_channels}" \\\n'
        'PAIR_CORR_CHANNELS="{pair_corr_channels}" \\\n'
        'CALIBRATION_MODES="{modes}" \\\n'
        'CALIBRATION_METRICS="{metrics}" \\\n'
        "bash scripts/r3ddiff/run_existing_patchtst_r3d.sh"
    ).format(
        dataset=dataset,
        horizon=horizon,
        top_k=shell_quote_list(top_k),
        shrink_alpha=shell_quote_list(shrink_alpha),
        prior_shrink_mode=shell_quote_list(prior_shrink_mode),
        prior_shrink_tau=shell_quote_list(prior_shrink_tau),
        softmax_temperature=shell_quote_list(softmax_temperature),
        retrieval_bank_scale=shell_quote_list(retrieval_bank_scale),
        consistency=shell_quote_list(consistency),
        common_noise=shell_quote_list(common_noise),
        joint_uncert=shell_quote_list(joint_uncert),
        common_head=shell_quote_list(common_head),
        max_channels=shell_quote_list(max_channels),
        pair_corr_channels=shell_quote_list(pair_corr_channels),
        modes=shell_quote_list(modes),
        metrics=shell_quote_list(metrics),
    )


def main():
    parser = argparse.ArgumentParser(description="Select formal R3D-Diff configs from quick-scan results.")
    parser.add_argument("--root", default="r3ddiff_analysis")
    parser.add_argument("--dataset", default="Weather")
    parser.add_argument("--horizon", type=int, default=192)
    parser.add_argument("--objective", choices=["crps", "crps_sum", "balanced"], default="balanced")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--include_diagnostics", action="store_true", default=False)
    parser.add_argument("--output", default="r3ddiff_analysis/formal_config_selection.md")
    args = parser.parse_args()

    rows = []
    for row in collect(args.root):
        row["dataset"] = infer_dataset(row["name"])
        row["horizon"] = infer_horizon(row["name"])
        if row["dataset"] != args.dataset or row["horizon"] != args.horizon:
            continue
        if not args.include_diagnostics and is_diagnostic(row):
            continue
        score = score_row(row, args.objective)
        if score is None:
            continue
        row["selection_score"] = score
        for key, value in parse_config_from_name(row["name"]).items():
            row.setdefault(key, value)
        rows.append(row)

    rows.sort(key=lambda item: item["selection_score"])
    selected = rows[: args.top_k]

    lines = [
        "# R3D-Diff Formal Config Selection",
        "",
        "Dataset: `{}`".format(args.dataset),
        "Horizon: `{}`".format(args.horizon),
        "Objective: `{}`".format(args.objective),
        "",
    ]
    if not selected:
        lines += [
            "No matching non-diagnostic quick-scan results found.",
            "",
            "Run first:",
            "",
            "```bash",
            'GPU=2 DATASETS="{}" HORIZONS="{}" bash scripts/r3ddiff/run_existing_patchtst_r3d.sh'.format(
                args.dataset, args.horizon
            ),
            "```",
        ]
    else:
        lines += [
            "## Top Runs",
            "",
            "| Rank | Run | Score | MSE | CRPS | CRPS_SUM | k | shrink | psm | pst | temp | cw | cn | ju | ch | mode | metric |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for rank, row in enumerate(selected, start=1):
            lines.append(
                "| {} | `{}` | {:.4f} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    rank,
                    row["name"],
                    row["selection_score"],
                    fmt_value(row.get("mse")),
                    fmt_value(row.get("crps")),
                    fmt_value(row.get("crps_sum")),
                    fmt_value(get_config(row, "top_k")),
                    fmt_value(get_config(row, "shrink_alpha")),
                    fmt_value(get_config(row, "prior_shrink_mode")),
                    fmt_value(get_config(row, "prior_shrink_tau")),
                    fmt_value(get_config(row, "softmax_temperature")),
                    fmt_value(get_config(row, "consistency_weight")),
                    fmt_value(get_config(row, "common_noise_train")),
                    fmt_value(get_config(row, "joint_uncert_weight")),
                    fmt_value(get_config(row, "common_head_scale")),
                    fmt_value(get_config(row, "calibration_mode")),
                    fmt_value(get_config(row, "select_metric")),
                )
            )
        lines += [
            "",
            "## Formal Command",
            "",
            "```bash",
            make_formal_command(args.dataset, args.horizon, selected),
            "```",
        ]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
