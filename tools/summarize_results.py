#!/usr/bin/env python3
"""Summarize Time-Series-Library result folders into Markdown tables."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


BASE_METRICS = ["mae", "mse", "rmse", "mape", "mspe"]
EXTRA_METRICS = ["crps", "crps_sum", "qice", "picp"]
DEFAULT_METRICS = ["mse", "mae"]


@dataclass(frozen=True)
class ResultRow:
    setting: str
    setting_base: str
    model: str
    dataset: str
    seq_len: int
    pred_len: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class SummaryRow:
    setting_base: str
    model: str
    dataset: str
    seq_len: int
    pred_len: int
    runs: int
    means: dict[str, float]
    stds: dict[str, float | None]


def split_setting_run(setting: str) -> tuple[str, int | None]:
    """Return the setting name without the trailing itr index and the index itself."""
    match = re.search(r"_(?P<run>\d+)$", setting)
    if not match:
        return setting, None
    return setting[: match.start()], int(match.group("run"))


def parse_setting(setting: str) -> tuple[str, str, int, int, str] | None:
    """Parse model, dataset, seq_len, pred_len, and aggregation key from a result dir."""
    setting_base, _ = split_setting_run(setting)
    match = re.search(r"_ft[^_]+_sl(?P<seq>\d+)_ll\d+_pl(?P<pred>\d+)_", setting_base)
    if not match:
        return None

    seq_len = int(match.group("seq"))
    pred_len = int(match.group("pred"))
    left = setting_base[: match.start()]
    prefix = "long_term_forecast_"
    if not left.startswith(prefix):
        return None

    body = left[len(prefix) :]
    parts = body.split("_")
    if len(parts) < 3:
        return None

    dataset = parts[-1]

    model_id_prefix = f"{dataset}_{seq_len}_{pred_len}_"
    if body.startswith(model_id_prefix):
        model = body[len(model_id_prefix) : -len(f"_{dataset}")]
    else:
        model = parts[-2]

    if not model:
        return None
    return model, dataset, seq_len, pred_len, setting_base


def load_metrics(path: Path) -> dict[str, float]:
    values = np.load(path).reshape(-1)
    names = BASE_METRICS + EXTRA_METRICS
    return {name: float(value) for name, value in zip(names, values)}


def collect_results(results_dir: Path) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for metrics_path in sorted(results_dir.glob("*/metrics.npy")):
        setting = metrics_path.parent.name
        parsed = parse_setting(setting)
        if parsed is None:
            continue
        model, dataset, seq_len, pred_len, setting_base = parsed
        rows.append(
            ResultRow(
                setting=setting,
                setting_base=setting_base,
                model=model,
                dataset=dataset,
                seq_len=seq_len,
                pred_len=pred_len,
                metrics=load_metrics(metrics_path),
            )
        )
    return rows


def summarize_rows(rows: list[ResultRow]) -> list[SummaryRow]:
    grouped: dict[tuple[str, str, str, int, int], list[ResultRow]] = {}
    for row in rows:
        key = (row.setting_base, row.model, row.dataset, row.seq_len, row.pred_len)
        grouped.setdefault(key, []).append(row)

    summaries: list[SummaryRow] = []
    for (setting_base, model, dataset, seq_len, pred_len), group in grouped.items():
        metric_names = sorted({name for row in group for name in row.metrics})
        means: dict[str, float] = {}
        stds: dict[str, float | None] = {}
        for metric in metric_names:
            values = np.array(
                [row.metrics[metric] for row in group if metric in row.metrics],
                dtype=float,
            )
            means[metric] = float(values.mean())
            stds[metric] = float(values.std(ddof=1)) if len(values) > 1 else None
        summaries.append(
            SummaryRow(
                setting_base=setting_base,
                model=model,
                dataset=dataset,
                seq_len=seq_len,
                pred_len=pred_len,
                runs=len(group),
                means=means,
                stds=stds,
            )
        )
    return sorted(
        summaries,
        key=lambda row: (row.seq_len, row.pred_len, row.dataset, row.model, row.setting_base),
    )


def fmt(value: float | None, std: float | None = None) -> str:
    if value is None:
        return "-"
    if std is None:
        return f"{value:.4f}"
    return f"{value:.4f} ± {std:.4f}"


def display_name(row: SummaryRow, rows: list[SummaryRow]) -> str:
    same_name = [
        other
        for other in rows
        if other.model == row.model and other.dataset == row.dataset
    ]
    if len(same_name) == 1:
        return row.model
    return f"{row.model} `{row.setting_base}`"


def variant_name(row: SummaryRow, rows: list[SummaryRow]) -> str:
    same_model_rows = [
        other
        for other in rows
        if other.model == row.model and other.dataset == row.dataset
    ]
    if len(same_model_rows) == 1:
        return "-"

    model_id = "-"
    prefix = "long_term_forecast_"
    match = re.search(r"_ft[^_]+_sl\d+_ll\d+_pl\d+_", row.setting_base)
    if row.setting_base.startswith(prefix) and match:
        left = row.setting_base[len(prefix) : match.start()]
        suffix = f"_{row.model}_{row.dataset}"
        if left.endswith(suffix):
            model_id = left[: -len(suffix)]

    fields = [
        ("dm", r"_dm(\d+)_"),
        ("nh", r"_nh(\d+)_"),
        ("el", r"_el(\d+)_"),
        ("df", r"_df(\d+)_"),
    ]
    params = []
    if model_id != "-":
        params.append(model_id)
    for label, pattern in fields:
        param_match = re.search(pattern, row.setting_base)
        if param_match:
            params.append(f"{label}{param_match.group(1)}")
    return ", ".join(params) if params else row.setting_base


def markdown_table(rows: list[SummaryRow], metric_names: list[str]) -> str:
    header = ["Model", "Dataset", "Variant", "Runs"]
    for metric in metric_names:
        header.append(metric.upper())

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in sorted(rows, key=lambda item: (item.dataset, item.model, variant_name(item, rows))):
        cells = [row.model, row.dataset, variant_name(row, rows), str(row.runs)]
        for metric in metric_names:
            cells.append(fmt(row.means.get(metric), row.stds.get(metric)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown(rows: list[ResultRow], requested_metrics: list[str]) -> str:
    summary_rows = summarize_rows(rows)
    available = {name for row in summary_rows for name in row.means}
    metric_names = [name for name in requested_metrics if name in available]
    if not metric_names:
        metric_names = DEFAULT_METRICS

    total_runs = sum(row.runs for row in summary_rows)
    lines = [
        "# Forecasting Result Summary",
        "",
        f"Generated from `{total_runs}` result folder(s), aggregated into `{len(summary_rows)}` setting group(s).",
        "",
        "Metric order in `metrics.npy`: `mae, mse, rmse, mape, mspe`; optional probabilistic metrics are read after those if present.",
        "",
        "Values are shown as `mean ± std` when a setting has at least two runs. Single-run settings show the mean only.",
    ]

    groups = sorted({(row.seq_len, row.pred_len) for row in summary_rows})
    for seq_len, pred_len in groups:
        group_rows = [row for row in summary_rows if row.seq_len == seq_len and row.pred_len == pred_len]
        lines.extend(
            [
                "",
                f"## seq_len={seq_len}, pred_len={pred_len}",
                "",
                markdown_table(group_rows, metric_names),
            ]
        )
    lines.append("")
    return "\n".join(lines)


def build_legacy_text(rows: list[ResultRow]) -> str:
    lines: list[str] = []
    for row in sorted(
        rows,
        key=lambda item: (item.seq_len, item.pred_len, item.dataset, item.model, item.setting),
    ):
        mse = row.metrics.get("mse")
        mae = row.metrics.get("mae")
        lines.append(f"{row.setting}  ")
        lines.append(f"mse:{mse}, mae:{mae}, dtw:Not calculated")
        lines.append("")
    if lines:
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/summary.md"))
    parser.add_argument("--txt-output", type=Path, default=Path("result_long_term_forecast.txt"))
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=DEFAULT_METRICS + ["crps", "crps_sum", "qice", "picp"],
        help="Metrics to include if they exist. Default: mse mae plus probabilistic metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_results(args.results_dir)
    markdown = build_markdown(rows, [metric.lower() for metric in args.metrics])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    args.txt_output.parent.mkdir(parents=True, exist_ok=True)
    args.txt_output.write_text(build_legacy_text(rows), encoding="utf-8")
    print(f"Wrote {args.output} and {args.txt_output} with {len(rows)} result folder(s).")


if __name__ == "__main__":
    main()
