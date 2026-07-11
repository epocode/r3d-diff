import argparse
import glob
import json
import os


TARGETS = [
    {
        "name": "ETTm1",
        "model_id_prefix": "ETTm1",
        "data": "ETTm1",
        "seq_len": 336,
        "channels": 7,
        "horizons": [96, 192, 336, 720],
        "ratd": False,
        "mmpd": True,
    },
    {
        "name": "Weather",
        "model_id_prefix": "weather",
        "data": "custom",
        "seq_len": 336,
        "channels": 21,
        "horizons": [96, 192, 336, 720],
        "ratd": True,
        "mmpd": True,
    },
    {
        "name": "Traffic",
        "model_id_prefix": "traffic",
        "data": "custom",
        "seq_len": 336,
        "channels": 862,
        "horizons": [96, 192, 336, 720],
        "ratd": False,
        "mmpd": True,
    },
    {
        "name": "Exchange",
        "model_id_prefix": "Exchange",
        "data": "custom",
        "seq_len": 96,
        "channels": 8,
        "horizons": [96, 192, 336, 720],
        "ratd": True,
        "mmpd": True,
    },
    {
        "name": "Electricity",
        "model_id_prefix": "ECL",
        "data": "custom",
        "seq_len": 336,
        "channels": 321,
        "horizons": [96, 192, 336, 720],
        "ratd": True,
        "mmpd": True,
    },
]


def exists(pattern):
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else ""


def formal_result(pattern):
    for result_dir in sorted(glob.glob(pattern)):
        metrics_path = os.path.join(result_dir, "metrics.json")
        if not os.path.isfile(metrics_path):
            continue
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if int(metrics.get("max_channels", 0) or 0) <= 0:
            return result_dir
    return ""


def main():
    parser = argparse.ArgumentParser(description="Audit R3D-Diff target dataset coverage.")
    parser.add_argument("--output", default="r3ddiff_analysis/coverage_audit.json")
    args = parser.parse_args()

    rows = []
    for target in TARGETS:
        for horizon in target["horizons"]:
            prefix = target["model_id_prefix"]
            seq_len = target["seq_len"]
            checkpoint = exists(
                os.path.join(
                    "checkpoints",
                    "long_term_forecast_{}_{}_{}_PatchTST_*pl{}_*_0".format(prefix, seq_len, horizon, horizon),
                    "checkpoint.pth",
                )
            )
            memory_dir = exists(
                os.path.join("r3ddiff_memory", "long_term_forecast_{}_{}_{}_PatchTST*".format(prefix, seq_len, horizon))
            )
            memory = (
                memory_dir
                if memory_dir
                and all(os.path.isfile(os.path.join(memory_dir, split)) for split in ["train.npz", "val.npz", "test.npz"])
                else ""
            )
            result = formal_result(os.path.join("r3ddiff_analysis", "*{}*{}*{}*R3DDiff*".format(prefix, seq_len, horizon)))
            rows.append(
                {
                    "dataset": target["name"],
                    "horizon": horizon,
                    "seq_len": seq_len,
                    "channels": target["channels"],
                    "ratd_related": target["ratd"],
                    "mmpd_related": target["mmpd"],
                    "checkpoint": checkpoint,
                    "memory": memory,
                    "r3d_result": result,
                    "ready_for_r3d": bool(memory),
                    "needs_memory_export": bool(checkpoint and not memory),
                    "needs_backbone": not bool(checkpoint),
                }
            )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    cols = ["dataset", "horizon", "checkpoint", "memory", "r3d_result", "needs_memory_export", "needs_backbone"]
    print("\t".join(cols))
    for row in rows:
        print("\t".join(str(row[col]) for col in cols))


if __name__ == "__main__":
    main()
