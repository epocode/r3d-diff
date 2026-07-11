import argparse
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.summarize_r3ddiff_results import add_target_gaps, collect


MMPD_AVG_TARGETS = {
    "ETTm1": {"mse": 0.337, "crps": 0.270},
    "Weather": {"mse": 0.229, "crps": 0.199},
    "Traffic": {"mse": 0.409, "crps": 0.202},
    "Electricity": {"mse": 0.164, "crps": 0.191},
    "Exchange": {},
}

MMPD_HORIZON_TARGETS = {
    ("ETTm1", 96): {"mse": 0.345, "crps": 0.255},
    ("ETTm1", 192): {"mse": 0.355, "crps": 0.259},
    ("ETTm1", 336): {"mse": 0.409, "crps": 0.285},
    ("ETTm1", 720): {"mse": 0.445, "crps": 0.310},
}

RATD_AVG_TARGETS = {
    "Exchange": {"mse": 0.013, "mae": 0.073, "crps": 0.339},
    "Weather": {"mse": 0.281, "mae": 0.293, "crps": 0.301},
    "Electricity": {"mse": 0.151, "mae": 0.246, "crps": 0.373},
    "Wind": {"mse": 0.784, "mae": 0.579, "crps": 0.673},
}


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
    patterns = [
        r"(?:ettm1|weather|traffic|exchange|ecl|electricity)[^0-9]+(?:96|336)_(96|192|336|720)",
        r"_(96|192|336|720)_PatchTST",
        r"_pl(96|192|336|720)",
    ]
    lower = name.lower()
    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            return int(match.group(1))
    return None


def metric_gap(value, target):
    if value is None or target is None:
        return None
    return value - target


def is_win(value, target):
    if value is None or target is None:
        return ""
    return "yes" if value <= target else "no"


def best_by(rows, dataset, horizon, metric):
    candidates = [
        row
        for row in rows
        if row.get("dataset") == dataset
        and (horizon is None or row.get("horizon") == horizon)
        and row.get(metric) is not None
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: row[metric])


def is_budget_limited(row):
    name = row.get("name", "").lower()
    return bool(re.search(r"(?:^|_)q\d+(?:_|$)", name) or re.search(r"(?:^|_)s\d+(?:_|$)", name))


def is_diagnostic(row):
    name = row.get("name", "").lower()
    diagnostic_terms = [
        "smoke",
        "small",
        "tiny",
        "modes_eval_cpu",
        "eval_top3",
        "frozen_eval",
        "full_budget_eval",
    ]
    if any(term in name for term in diagnostic_terms):
        return True
    return is_budget_limited(row) or bool(row.get("max_channels"))


def is_fixed_query_audit(row):
    name = row.get("name", "").lower()
    return "frozen_eval" in name or "full_budget_eval" in name


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "{:.4f}".format(value)
    return str(value)


def markdown_table(headers, rows):
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(fmt(item) for item in row) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Create a paper-target benchmark report for R3D-Diff.")
    parser.add_argument("--root", default="r3ddiff_analysis")
    parser.add_argument("--coverage", default="r3ddiff_analysis/coverage_audit.json")
    parser.add_argument("--output", default="r3ddiff_analysis/benchmark_report.md")
    parser.add_argument("--include_diagnostics", action="store_true", default=False)
    args = parser.parse_args()

    all_rows = [add_target_gaps(row) for row in collect(args.root)]
    for row in all_rows:
        row["dataset"] = infer_dataset(row["name"])
        row["horizon"] = infer_horizon(row["name"])
        row["budget_limited"] = is_budget_limited(row)
        row["diagnostic"] = is_diagnostic(row)
        row["fixed_query_audit"] = is_fixed_query_audit(row)
    fixed_query_rows = [row for row in all_rows if row["fixed_query_audit"]]
    budget_limited_rows = [row for row in all_rows if row["budget_limited"] and not row["fixed_query_audit"]]
    rows = list(all_rows)
    if not args.include_diagnostics:
        rows = [row for row in rows if not row["diagnostic"]]

    report = []
    report.append("# R3D-Diff Benchmark Report")
    report.append("")
    report.append("This report aligns current R3D-Diff results with RATD and MMPD paper targets.")
    report.append("")
    report.append("Diagnostic, smoke, channel-subset, fixed-query audit, and budget-limited runs are excluded from the main target tables by default.")
    report.append("Fixed-query and budget-limited audit runs are listed separately because they are useful evidence but not full protocol results.")
    report.append("")

    report.append("## MMPD Horizon Targets")
    horizon_rows = []
    for (dataset, horizon), target in sorted(MMPD_HORIZON_TARGETS.items()):
        best = best_by(rows, dataset, horizon, "crps")
        horizon_rows.append(
            [
                dataset,
                horizon,
                best["name"] if best else "",
                best.get("mse") if best else None,
                target.get("mse"),
                metric_gap(best.get("mse"), target.get("mse")) if best else None,
                is_win(best.get("mse"), target.get("mse")) if best else "",
                best.get("crps") if best else None,
                target.get("crps"),
                metric_gap(best.get("crps"), target.get("crps")) if best else None,
                is_win(best.get("crps"), target.get("crps")) if best else "",
            ]
        )
    report.append(
        markdown_table(
            ["Dataset", "Horizon", "Best run", "MSE", "Target MSE", "MSE gap", "MSE win", "CRPS", "Target CRPS", "CRPS gap", "CRPS win"],
            horizon_rows,
        )
    )
    report.append("")

    report.append("## MMPD Average Targets")
    avg_rows = []
    for dataset, target in MMPD_AVG_TARGETS.items():
        if not target:
            continue
        best = best_by(rows, dataset, None, "crps")
        avg_rows.append(
            [
                dataset,
                best["name"] if best else "",
                best.get("mse") if best else None,
                target.get("mse"),
                metric_gap(best.get("mse"), target.get("mse")) if best else None,
                is_win(best.get("mse"), target.get("mse")) if best else "",
                best.get("crps") if best else None,
                target.get("crps"),
                metric_gap(best.get("crps"), target.get("crps")) if best else None,
                is_win(best.get("crps"), target.get("crps")) if best else "",
            ]
        )
    report.append(
        markdown_table(
            ["Dataset", "Best run", "MSE", "Target MSE", "MSE gap", "MSE win", "CRPS", "Target CRPS", "CRPS gap", "CRPS win"],
            avg_rows,
        )
    )
    report.append("")

    report.append("## RATD Average Targets")
    ratd_rows = []
    for dataset, target in RATD_AVG_TARGETS.items():
        best = best_by(rows, dataset, None, "crps")
        ratd_rows.append(
            [
                dataset,
                best["name"] if best else "",
                best.get("mse") if best else None,
                target.get("mse"),
                metric_gap(best.get("mse"), target.get("mse")) if best else None,
                is_win(best.get("mse"), target.get("mse")) if best else "",
                best.get("mae") if best else None,
                target.get("mae"),
                metric_gap(best.get("mae"), target.get("mae")) if best else None,
                is_win(best.get("mae"), target.get("mae")) if best else "",
                best.get("crps") if best else None,
                target.get("crps"),
                metric_gap(best.get("crps"), target.get("crps")) if best else None,
                is_win(best.get("crps"), target.get("crps")) if best else "",
            ]
        )
    report.append(
        markdown_table(
            [
                "Dataset",
                "Best run",
                "MSE",
                "Target MSE",
                "MSE gap",
                "MSE win",
                "MAE",
                "Target MAE",
                "MAE gap",
                "MAE win",
                "CRPS",
                "Target CRPS",
                "CRPS gap",
                "CRPS win",
            ],
            ratd_rows,
        )
    )
    report.append("")

    if fixed_query_rows:
        report.append("## Fixed-Query Audit Results")
        fixed_query_rows = sorted(
            [row for row in fixed_query_rows if row.get("crps") is not None],
            key=lambda row: row["crps"],
        )
        fixed_rows = [
            [
                row.get("dataset"),
                row.get("horizon"),
                row.get("name"),
                row.get("mse"),
                row.get("mae"),
                row.get("crps"),
                row.get("crps_sum"),
                row.get("picp90"),
                row.get("select_metric"),
            ]
            for row in fixed_query_rows[:12]
        ]
        report.append(
            markdown_table(
                ["Dataset", "Horizon", "Run", "MSE", "MAE", "CRPS", "CRPS_SUM", "PICP90", "Metric"],
                fixed_rows,
            )
        )
        report.append("")

    if budget_limited_rows:
        report.append("## Budget-Limited Calibration Results")
        budget_limited_rows = sorted(
            [row for row in budget_limited_rows if row.get("crps") is not None],
            key=lambda row: row["crps"],
        )
        budget_rows = [
            [
                row.get("dataset"),
                row.get("horizon"),
                row.get("name"),
                row.get("mse"),
                row.get("mae"),
                row.get("crps"),
                row.get("crps_sum"),
                row.get("picp90"),
                row.get("select_metric"),
            ]
            for row in budget_limited_rows[:12]
        ]
        report.append(
            markdown_table(
                ["Dataset", "Horizon", "Run", "MSE", "MAE", "CRPS", "CRPS_SUM", "PICP90", "Metric"],
                budget_rows,
            )
        )
        report.append("")

    report.append("## Coverage")
    if os.path.exists(args.coverage):
        with open(args.coverage, "r", encoding="utf-8") as f:
            coverage = json.load(f)
        coverage_rows = [
            [
                item["dataset"],
                item["horizon"],
                "yes" if item["checkpoint"] else "no",
                "yes" if item["memory"] else "no",
                "yes" if item["r3d_result"] else "no",
                "yes" if item["needs_memory_export"] else "no",
                "yes" if item["needs_backbone"] else "no",
            ]
            for item in coverage
        ]
        report.append(
            markdown_table(
                ["Dataset", "Horizon", "Checkpoint", "Memory", "R3D result", "Needs memory", "Needs backbone"],
                coverage_rows,
            )
        )
    else:
        report.append("Coverage audit not found.")
    report.append("")

    report.append("## Notes")
    report.append("- MMPD average targets are Table 1 averages over horizons 96/192/336/720.")
    report.append("- RATD targets are Table 1 averages over horizons 96/192/336 with history length 168.")
    report.append("- Current R3D rows are selected by lowest available CRPS per dataset/horizon.")
    report.append("- Diagnostic runs such as smoke/small/tiny/eval-only/fixed-query audit/budget-limited directories are excluded by default.")
    report.append("- Empty cells mean no comparable R3D result exists yet.")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
