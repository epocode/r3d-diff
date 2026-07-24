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
                paper_level_eligible = result.get(
                    "paper_level_eligible", result["evidence_class"] == "paper_level"
                )
                complete_test = result.get(
                    "complete_test", result["evidence_class"] == "paper_level"
                )
                baseline_scope = baseline.get("baseline_scope", "external")
                r3d_evaluation_mode = result.get("evaluation_mode", "unspecified")
                baseline_evaluation_mode = baseline.get("evaluation_mode", "unspecified")
                raw_to_raw = (
                    r3d_evaluation_mode == "raw"
                    and baseline_evaluation_mode == "raw"
                )
                formal_eligible = (
                    comparison_class == "formal_matched"
                    and paper_level_eligible
                    and raw_to_raw
                )
                complete_matched = (
                    comparison_class == "formal_matched"
                    and complete_test
                    and raw_to_raw
                )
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
                        "baseline_scope": baseline_scope,
                        "r3d_evaluation_mode": r3d_evaluation_mode,
                        "baseline_evaluation_mode": baseline_evaluation_mode,
                        "raw_to_raw": raw_to_raw,
                        "paper_level_eligible": paper_level_eligible,
                        "complete_test": complete_test,
                        "formal_eligible": formal_eligible,
                        "complete_matched": complete_matched,
                        "target_eligible": comparison_class == "paper_target_track"
                        and paper_level_eligible
                        and r3d_evaluation_mode == "raw",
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
    unavailable_names = [item["baseline"] for item in report["unavailable_baselines"]]
    unavailable_text = "/".join(unavailable_names) if unavailable_names else "No"
    lines = [
        "# R3D-Diff 192 Comparison-Unit Audit",
        "",
        "Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.",
        "",
        "Only complete raw-to-raw, protocol-matched units count toward the formal rate. Calibrated-vs-raw observations remain visible but are excluded.",
        "",
        "## Summary",
        "",
        "| Scope | Wins | Units | Win rate | Rate >= 60% |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for key, label in (
        ("formal_matched", "Strict paper-level matched (all baselines)"),
        ("formal_external", "Strict paper-level matched (external only)"),
        ("complete_protocol_matched", "Complete protocol-matched observations"),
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
        "| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | R3D mode | Baseline mode | Evidence | Scope | Comparison | Complete matched | Formal | Point <= 1% |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for unit in report["units"]:
        display = dict(unit)
        display.update(
            {
                "win": "yes" if unit["win"] else "no",
                "formal": "yes" if unit["formal_eligible"] else "no",
                "complete": "yes" if unit["complete_matched"] else "no",
                "point": ""
                if unit["point_non_regression"] is None
                else ("yes" if unit["point_non_regression"] else "no"),
                "r3d_value": fmt(unit["r3d_value"]),
                "baseline_value": fmt(unit["baseline_value"]),
                "gap": fmt(unit["gap"]),
            }
        )
        lines.append(
            "| {dataset} | {pred_len} | {metric} | {baseline} | {r3d_value} | {baseline_value} | {gap} | {win} | {r3d_evaluation_mode} | {baseline_evaluation_mode} | {evidence_class} | {baseline_scope} | {comparison_class} | {complete} | {formal} | {point} |".format(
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
        "- A calibrated-vs-raw or unspecified-mode observation cannot satisfy the formal 60% rule.",
        "- A legacy `paper_level_eligible=0` field does not override a verified current-policy decision; Weather and Traffic are included only after separate protocol audits.",
        "- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.",
        "- A `historical_excluded` row preserves an observed result after a baseline-policy change but is excluded from every current formal or target denominator.",
        "- When `baseline_policy.changed_after_observed_results=true`, the current rate is descriptive and cannot be presented as a predeclared gate decision.",
        "- {} matched baseline values remain missing evidence; they are not counted as wins or losses.".format(
            unavailable_text
        ),
    ]
    return "\n".join(lines) + "\n"


def main_table(data, report):
    unavailable_names = [item["baseline"] for item in report["unavailable_baselines"]]
    d3u_datasets = sorted(
        baseline["dataset"]
        for baseline in data["baselines"]
        if baseline["baseline"] == "D3U-local" and baseline.get("crps") is not None
    )
    paper_level_datasets = [
        result["dataset"]
        for result in data["r3d_results"]
        if result.get("paper_level_eligible", result["evidence_class"] == "paper_level")
        and result.get("evaluation_mode") == "raw"
    ]
    pending_rows = [
        "{} ({})".format(result["dataset"], result["evidence_class"])
        for result in data["r3d_results"]
        if not (
            result.get("paper_level_eligible", result["evidence_class"] == "paper_level")
            and result.get("evaluation_mode") == "raw"
        )
    ]
    preferred = {}
    priority = {
        "formal_matched": 0,
        "paper_target_track": 1,
        "protocol_mismatch": 2,
        "historical_excluded": 3,
    }
    for baseline in data["baselines"]:
        if baseline.get("crps") is None:
            continue
        if baseline.get("baseline_scope", "external") != "external":
            continue
        key = baseline["dataset"]
        if key not in preferred or priority[baseline["comparison_class"]] < priority[preferred[key]["comparison_class"]]:
            preferred[key] = baseline

    lines = [
        "# R3D-Diff 336/192 Main-Table Readiness",
        "",
        "This table includes every primary dataset. Main-table eligibility requires raw-to-raw evidence under the current reporting policy; legacy calibrated values remain audit metadata only.",
        "",
        "| Dataset | Mode | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |",
    ]
    for result in data["r3d_results"]:
        baseline = preferred.get(result["dataset"])
        baseline_crps = baseline.get("crps") if baseline else None
        gap = result["crps"] - baseline_crps if baseline_crps is not None else None
        eligible = (
            result.get("paper_level_eligible", result["evidence_class"] == "paper_level")
            and result.get("evaluation_mode") == "raw"
        )
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                result["dataset"],
                result.get("evaluation_mode", "unspecified"),
                result["evidence_class"],
                fmt(result.get("mse")),
                fmt(result.get("mae")),
                fmt(result.get("crps")),
                fmt(result.get("crps_sum")),
                "yes" if non_regression(result) else "no",
                baseline["baseline"] if baseline else "",
                fmt(baseline_crps),
                fmt(gap),
                "yes" if gap is not None and gap < 0 else "no",
                "yes" if eligible else "no",
            )
        )

    formal = report["summary"]["formal_matched"]
    external = report["summary"]["formal_external"]
    complete = report["summary"]["complete_protocol_matched"]
    lines += [
        "",
        "## Readiness Decision",
        "",
        "- Formal matched probability units: `{}/{}` wins (`{:.1%}`).".format(
            formal["wins"], formal["units"], formal["win_rate"] or 0.0
        ),
        "- External-only strict units: `{}/{}` wins (`{:.1%}`); all complete protocol-matched units: `{}/{}` (`{:.1%}`).".format(
            external["wins"],
            external["units"],
            external["win_rate"] or 0.0,
            complete["wins"],
            complete["units"],
            complete["win_rate"] or 0.0,
        ),
        (
            "- The current rate is descriptive, not a predeclared gate decision, because the baseline policy changed after observed results."
            if data.get("baseline_policy", {}).get("changed_after_observed_results")
            else "- The predeclared 60% gate is `{}`.".format(
                "passed" if formal["passes_60pct"] else "not passed"
            )
        ),
        "- Paper-level R3D rows: {}; rows still ineligible: {}.".format(
            ", ".join(paper_level_datasets) if paper_level_datasets else "none",
            ", ".join(pending_rows) if pending_rows else "none",
        ),
        "- Published paper averages remain targets only and never enter the formal matched denominator.",
        "- Matched D3U is registered for {}; remaining unavailable matched baselines: {}.".format(
            ", ".join(d3u_datasets) if d3u_datasets else "no dataset",
            ", ".join(unavailable_names) if unavailable_names else "none",
        ),
        "",
        "## Provenance",
        "",
    ]
    for result in data["r3d_results"]:
        lines.append("- `{}`: `{}`".format(result["dataset"], result["source"]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Audit R3D-Diff probability comparison units and win rates.")
    parser.add_argument("--input", default="r3ddiff_analysis/comparison_units_192_inputs.json")
    parser.add_argument("--output-json", default="r3ddiff_analysis/comparison_units_192_audit.json")
    parser.add_argument("--output-md", default="r3ddiff_analysis/comparison_units_192_audit.md")
    parser.add_argument("--output-main-table", default="r3ddiff_analysis/main_table_336_192.md")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    units = make_units(data)
    threshold = float(data.get("threshold", 0.6))
    report = {
        "threshold": threshold,
        "summary": {
            "formal_matched": summarize(units, lambda unit: unit["formal_eligible"], threshold),
            "formal_external": summarize(
                units,
                lambda unit: unit["formal_eligible"] and unit["baseline_scope"] == "external",
                threshold,
            ),
            "complete_protocol_matched": summarize(
                units, lambda unit: unit["complete_matched"], threshold
            ),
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
    with open(args.output_main_table, "w", encoding="utf-8") as handle:
        handle.write(main_table(data, report))
    print(args.output_md)


if __name__ == "__main__":
    main()
