#!/usr/bin/env python3
"""Summarize Time-Series-Library result folders into paper-style tables."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


BASE_METRICS = ["mae", "mse", "rmse", "mape", "mspe"]
EXTRA_METRICS = ["crps", "crps_sum", "qice", "picp"]
DEFAULT_METRICS = ["mse", "mae", "crps", "crps_sum"]
DEFAULT_HORIZONS = [96, 192, 336, 720]
DATASET_ORDER = [
    "Weather",
    "Traffic",
    "Electricity",
    "ECL",
    "ILI",
    "ETTh1",
    "ETTh2",
    "ETTm1",
    "ETTm2",
    "Exchange",
]
MODEL_ORDER = [
    "PatchTST",
    "IARDLite-fixed",
    "IARDLite-schedule",
    "IARDLite-full",
    "IARDLite",
    "DLinear",
    "FEDformer",
    "Autoformer",
    "Informer",
    "Pyraformer",
    "LogTrans",
    "iTransformer",
    "TimeMixer",
]
DATASET_DISPLAY_NAMES = {"ECL": "Electricity"}
MODEL_ID_DATASET_ALIASES = {
    "ecl": "ECL",
    "electricity": "ECL",
    "exchange": "Exchange",
    "exchange_rate": "Exchange",
    "national_illness": "ILI",
    "ili": "ILI",
    "traffic": "Traffic",
    "weather": "Weather",
}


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


def infer_dataset(raw_dataset: str, model_id: str, seq_len: int, pred_len: int) -> str:
    """Return the display dataset, using model_id for custom datasets."""
    if raw_dataset != "custom":
        return raw_dataset

    suffix = f"_{seq_len}_{pred_len}"
    dataset_key = model_id
    if dataset_key.endswith(suffix):
        dataset_key = dataset_key[: -len(suffix)]

    dataset_key_lower = dataset_key.lower()
    exact_match = MODEL_ID_DATASET_ALIASES.get(dataset_key_lower)
    if exact_match:
        return exact_match

    for alias, dataset in sorted(MODEL_ID_DATASET_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if dataset_key_lower.startswith(f"{alias}_"):
            return dataset

    return raw_dataset


def infer_model_variant(model: str, model_id: str) -> str:
    if model != "IARDLite":
        return model
    match = re.search(r"(?:^|_)iard_(fixed|schedule|full)(?:_|$)", model_id.lower())
    if not match:
        return model
    return f"IARDLite-{match.group(1)}"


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

    raw_dataset = parts[-1]
    model = parts[-2]
    suffix = f"_{model}_{raw_dataset}"
    if not body.endswith(suffix):
        return None

    model_id = body[: -len(suffix)]
    dataset = infer_dataset(raw_dataset, model_id, seq_len, pred_len)
    model = infer_model_variant(model, model_id)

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


def fmt(value: float | None, std: float | None = None, precision: int = 4) -> str:
    if value is None:
        return "-"
    if std is None:
        return f"{value:.{precision}f}"
    return f"{value:.{precision}f} ± {std:.{precision}f}"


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
        else:
            custom_suffix = f"_{row.model}_custom"
            if left.endswith(custom_suffix):
                model_id = left[: -len(custom_suffix)]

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


def ordered_values(values: set[str], preferred: list[str]) -> list[str]:
    preferred_index = {value: index for index, value in enumerate(preferred)}
    return sorted(values, key=lambda value: (preferred_index.get(value, len(preferred)), value))


def metric_higher_is_better(metric: str) -> bool:
    return metric.lower() in {"picp"}


def rank_metric_cells(
    rows: list[SummaryRow],
    models: list[str],
    metrics: list[str],
) -> dict[tuple[str, int, str, str], int]:
    ranks: dict[tuple[str, int, str, str], int] = {}
    by_dataset_horizon: dict[tuple[str, int], list[SummaryRow]] = {}
    for row in rows:
        by_dataset_horizon.setdefault((row.dataset, row.pred_len), []).append(row)

    for (dataset, pred_len), group in by_dataset_horizon.items():
        by_model = {row.model: row for row in group}
        for metric in metrics:
            scored = [
                (model, by_model[model].means[metric])
                for model in models
                if model in by_model and metric in by_model[model].means
            ]
            reverse = metric_higher_is_better(metric)
            scored.sort(key=lambda item: item[1], reverse=reverse)
            for rank, (model, _value) in enumerate(scored[:2], start=1):
                ranks[(dataset, pred_len, model, metric)] = rank
    return ranks


def paper_cell(
    row: SummaryRow | None,
    metric: str,
    rank: int | None,
    precision: int,
    include_std: bool,
) -> str:
    if row is None or metric not in row.means:
        return "-"
    std = row.stds.get(metric) if include_std else None
    value = fmt(row.means.get(metric), std, precision=precision)
    if rank == 1:
        return f"<strong>{value}</strong>"
    if rank == 2:
        return f"<u>{value}</u>"
    return value


def paper_table(
    rows: list[SummaryRow],
    metrics: list[str],
    precision: int,
    include_std: bool,
) -> str:
    datasets = ordered_values({row.dataset for row in rows}, DATASET_ORDER)
    models = ordered_values({row.model for row in rows}, MODEL_ORDER)
    horizons = sorted({row.pred_len for row in rows}, key=lambda value: (DEFAULT_HORIZONS.index(value) if value in DEFAULT_HORIZONS else len(DEFAULT_HORIZONS), value))
    by_key = {(row.dataset, row.pred_len, row.model): row for row in rows}
    ranks = rank_metric_cells(rows, models, metrics)

    lines = [
        '<table>',
        '<thead>',
        '<tr>',
        '<th>Models</th>',
        '<th></th>',
    ]
    for model in models:
        lines.append(f'<th colspan="{len(metrics)}">{model}</th>')
    lines.extend(['</tr>', '<tr>', '<th>Metric</th>', '<th>Pred Len</th>'])
    for _model in models:
        for metric in metrics:
            lines.append(f'<th>{metric.upper()}</th>')
    lines.extend(['</tr>', '</thead>', '<tbody>'])

    for dataset in datasets:
        dataset_rows = [row for row in rows if row.dataset == dataset]
        dataset_horizons = [horizon for horizon in horizons if any(row.pred_len == horizon for row in dataset_rows)]
        for index, pred_len in enumerate(dataset_horizons):
            lines.append('<tr>')
            if index == 0:
                display_dataset = DATASET_DISPLAY_NAMES.get(dataset, dataset)
                lines.append(f'<td rowspan="{len(dataset_horizons)}"><strong>{display_dataset}</strong></td>')
            lines.append(f'<td>{pred_len}</td>')
            for model in models:
                row = by_key.get((dataset, pred_len, model))
                for metric in metrics:
                    rank = ranks.get((dataset, pred_len, model, metric))
                    lines.append(f'<td>{paper_cell(row, metric, rank, precision, include_std)}</td>')
            lines.append('</tr>')

    lines.extend(['</tbody>', '</table>'])
    return "\n".join(lines)


def build_markdown(
    rows: list[ResultRow],
    requested_metrics: list[str],
    precision: int = 3,
    include_std: bool = False,
) -> str:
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
        "Metric order in `metrics.npy`: `mae, mse, rmse, mape, mspe`; optional probabilistic metrics are read after those if present: `crps, crps_sum, qice, picp`. CRPS uses the CRPS PyPI package (same as D3U paper); CRPS_SUM uses quantile-loss normalization.",
        "",
        "Rows are grouped by dataset and prediction length. Best values are bold; second-best values are underlined.",
    ]

    seq_lens = sorted({row.seq_len for row in summary_rows})
    for seq_len in seq_lens:
        group_rows = [row for row in summary_rows if row.seq_len == seq_len]
        lines.extend(
            [
                "",
                f"## seq_len={seq_len}",
                "",
                paper_table(group_rows, metric_names, precision, include_std),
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
        default=DEFAULT_METRICS + ["crps", "crps_sum"],
        help="Metrics to include if they exist. Default: mse mae crps crps_sum.",
    )
    parser.add_argument("--precision", type=int, default=3, help="Decimal places in the paper-style table.")
    parser.add_argument(
        "--include-std",
        action="store_true",
        default=False,
        help="Show mean ± std when a setting has multiple runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_results(args.results_dir)
    markdown = build_markdown(
        rows,
        [metric.lower() for metric in args.metrics],
        precision=args.precision,
        include_std=args.include_std,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    args.txt_output.parent.mkdir(parents=True, exist_ok=True)
    args.txt_output.write_text(build_legacy_text(rows), encoding="utf-8")
    print(f"Wrote {args.output} and {args.txt_output} with {len(rows)} result folder(s).")


if __name__ == "__main__":
    main()
