import argparse
import json
import os


METRICS = ("crps", "crps_sum")


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "{:.6f}".format(value)
    return str(value)


def non_regression(result):
    checks = []
    for metric in ("mse", "mae"):
        value = result.get(metric)
        base = result.get("backbone_{}".format(metric))
        if value is None or base is None:
            continue
        checks.append(value <= base * 1.01)
    return all(checks) if checks else None


def make_units(data):
    units = []
    for result in data["r3d_results"]:
        for baseline in data["baselines"]:
            if baseline["dataset"] != result["dataset"]:
                continue
            baseline_horizon = baseline.get("pred_len")
            if baseline_horizon is not None and baseline_horizon != result["pred_len"]:
                continue
            for metric in METRICS:
                r3d_value = result.get(metric)
                baseline_value = baseline.get(metric)
                if r3d_value is None or baseline_value is None:
                    continue
                comparison_class = baseline["comparison_class"]
                formal_eligible = comparison_class == "formal_matched" and result["evidence_class"] == "paper_level"
                target_eligible = comparison_class == "paper_target_track" and result["evidence_class"] == "paper_level"
                units.append(
                    {
                        "dataset": result["dataset"],
                        "pred_len": result["pred_len"],
                        "metric": metric,
                        "baseline": baseline["baseline"],
                        "r3d_value": r3d_value,
                        "baseline_value": baseline_value,
                        "gap": r3d_value - baseline_value,
                        "win": r3d_value < baseline_value,
                        "evidence_class": result["evidence_class"],
                        "comparison_class": comparison_class,
                        "formal_eligible": formal_eligible,
                        "target_eligible": target_eligible,
                        "point_non_regression": non_regression(result),
                        "r3d_source": result["source"],
                        "baseline_source": baseline["source"],
                    }
                )
    return units


def summarize(units, selector, threshold):
    selected = [unit for unit in units if selector(unit)]
    wins = sum(unit["win"] for unit in selected)
    rate = wins / len(selected) if selected else None
    return {
        "units": len(selected),
        "wins": wins,
        "win_rate": rate,
        "threshold": threshold,
        "passes_60pct": rate >= threshold if rate is not None else False,
    }


def markdown(report):
    lines = [
        "# R3D-Diff 192 Comparison-Unit Audit",
        "",
        "Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.",
        "",
        "Only full-test, protocol-matched units count toward the formal 60% rule. Paper-average targets and pilot evidence are reported separately.",
        "",
        "## Summary",
        "",
        "| Scope | Wins | Units | Win rate | Pass 60% |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for key, label in (
        ("formal_matched", "Formal matched"),
        ("paper_target_track", "Paper target track (paper-level R3D only)"),
        ("all_observed", "All observed evidence (not a formal rate)"),
    ):
        row = report["summary"][key]
        rate = "" if row["win_rate"] is None else "{:.1%}".format(row["win_rate"])
        lines.append("| {} | {} | {} | {} | {} |".format(label, row["wins"], row["units"], rate, "yes" if row["passes_60pct"] else "no"))

    lines += [
        "",
        "## Units",
        "",
        "| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | Evidence | Comparison | Formal | Point <= 1% |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for unit in report["units"]:
        display = dict(unit)
        display.update(
            {
                "win": "yes" if unit["win"] else "no",
                "formal": "yes" if unit["formal_eligible"] else "no",
                "point": ""
                if unit["point_non_regression"] is None
                else ("yes" if unit["point_non_regression"] else "no"),
                "r3d_value": fmt(unit["r3d_value"]),
                "baseline_value": fmt(unit["baseline_value"]),
                "gap": fmt(unit["gap"]),
            }
        )
        lines.append(
            "| {dataset} | {pred_len} | {metric} | {baseline} | {r3d_value} | {baseline_value} | {gap} | {win} | {evidence_class} | {comparison_class} | {formal} | {point} |".format(
                **display
            )
        )

    lines += ["", "## Unavailable Matched Baselines", ""]
    for item in report["unavailable_baselines"]:
        lines.append("- `{}`: {}".format(item["baseline"], item["status"]))
    lines += [
        "",
        "## Interpretation",
        "",
        "- A fixed-query or diagnostic win cannot satisfy the formal 60% rule.",
        "- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.",
        "- Missing D3U/SimDiff values remain missing evidence; they are not counted as wins or losses.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Audit R3D-Diff probability comparison units and win rates.")
    parser.add_argument("--input", default="r3ddiff_analysis/comparison_units_192_inputs.json")
    parser.add_argument("--output-json", default="r3ddiff_analysis/comparison_units_192_audit.json")
    parser.add_argument("--output-md", default="r3ddiff_analysis/comparison_units_192_audit.md")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    units = make_units(data)
    threshold = float(data.get("threshold", 0.6))
    report = {
        "threshold": threshold,
        "summary": {
            "formal_matched": summarize(units, lambda unit: unit["formal_eligible"], threshold),
            "paper_target_track": summarize(units, lambda unit: unit["target_eligible"], threshold),
            "all_observed": summarize(units, lambda unit: True, threshold),
        },
        "units": units,
        "unavailable_baselines": data.get("unavailable_baselines", []),
    }

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(args.output_md, "w", encoding="utf-8") as handle:
        handle.write(markdown(report))
    print(args.output_md)


if __name__ == "__main__":
    main()
