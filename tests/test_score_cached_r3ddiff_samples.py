import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import tools.score_cached_r3ddiff_samples as scorer
from tools.score_cached_r3ddiff_samples import (
    QUANTILES,
    cache_identity,
    evaluate_scaled,
    evaluate_selection_sweep,
    load_cache,
    quantile_loss_sum,
    scale_key,
)


def make_fixture(seed=7):
    rng = np.random.default_rng(seed)
    rows, samples, horizon, channels = 8, 11, 4, 3
    center = rng.normal(size=(rows, horizon, channels)).astype(np.float32)
    common = rng.normal(scale=0.35, size=(rows, samples, horizon, 1)).astype(np.float32)
    residual = rng.normal(scale=0.7, size=(rows, samples, horizon, channels)).astype(np.float32)
    residual -= residual.mean(axis=-1, keepdims=True)
    raw = center[:, None] + common + residual
    target = center + rng.normal(scale=0.8, size=center.shape).astype(np.float32)
    mu = center + rng.normal(scale=0.1, size=center.shape).astype(np.float32)
    prior_y = center.copy()
    return {"samples": raw, "target": target, "mu": mu, "prior_y": prior_y}


def legacy_metrics(cache, sum_scale, residual_scale):
    raw = cache["samples"].astype(np.float32)
    target = cache["target"].astype(np.float32)
    mu = cache["mu"].astype(np.float32)
    center = raw.mean(axis=1)
    deviation = raw - center[:, None]
    common = deviation.mean(axis=-1, keepdims=True)
    residual = deviation - common
    scaled = center[:, None] + sum_scale * common + residual_scale * residual
    mean_pred = scaled.mean(axis=1)

    term1 = np.abs(scaled - target[:, None]).mean()
    sorted_samples = np.sort(scaled, axis=1)
    n = scaled.shape[1]
    coef = (2 * np.arange(1, n + 1, dtype=np.float32) - n - 1).reshape(1, n, 1, 1)
    term2 = (coef * sorted_samples).sum() / (target.size * n * n)
    crps = float(term1 - term2)

    scaled_sum = scaled.sum(axis=-1)
    target_sum = target.sum(axis=-1)
    sorted_sum = np.sort(scaled_sum[..., None], axis=1)
    crps_sum_term1 = np.abs(scaled_sum - target_sum[:, None]).mean()
    crps_sum_term2 = (coef * sorted_sum).sum() / (target_sum.size * n * n)

    quantile_score = 0.0
    quantile_sum_score = 0.0
    for q in QUANTILES:
        quantile_score += quantile_loss_sum(target, np.quantile(scaled, q, axis=1), q)
        quantile_sum_score += quantile_loss_sum(target_sum, np.quantile(scaled_sum, q, axis=1), q)
    q_low = np.quantile(scaled, 0.05, axis=1)
    q_high = np.quantile(scaled, 0.95, axis=1)
    return {
        "base_mse": float(((mu - target) ** 2).mean()),
        "base_mae": float(np.abs(mu - target).mean()),
        "sample_mean_mse": float(((mean_pred - target) ** 2).mean()),
        "sample_mean_mae": float(np.abs(mean_pred - target).mean()),
        "sample_mean_rmse": float(np.sqrt(((mean_pred - target) ** 2).mean())),
        "crps_sample": crps,
        "crps_sum_sample": float(crps_sum_term1 - crps_sum_term2),
        "crps_quantile_d3u": float(quantile_score / max(np.abs(target).sum(), 1e-8) / 19.0),
        "crps_sum_quantile_d3u": float(quantile_sum_score / max(np.abs(target_sum).sum(), 1e-8) / 19.0),
        "picp90": float(((target >= q_low) & (target <= q_high)).mean()),
        "sample_std_mean": float(scaled.std(axis=1).mean()),
    }


def write_merged(root, split, arrays):
    np.savez_compressed(os.path.join(root, "{}_samples.npz".format(split)), **arrays)


def write_parts(root, split, arrays, rows_per_part=3):
    part_dir = os.path.join(root, "sample_part_cache", "{}_sample_parts".format(split))
    os.makedirs(part_dir, exist_ok=True)
    for part_index, start in enumerate(range(0, arrays["samples"].shape[0], rows_per_part)):
        end = min(start + rows_per_part, arrays["samples"].shape[0])
        np.savez_compressed(
            os.path.join(part_dir, "part_{:05d}.npz".format(part_index)),
            **{key: value[start:end] for key, value in arrays.items()},
        )


class CachedScoringTest(unittest.TestCase):
    def test_complete_metrics_match_legacy_definitions(self):
        cache = make_fixture()
        expected = legacy_metrics(cache, 1.25, 0.5)
        actual = evaluate_scaled(cache, 1.25, 0.5, chunk_size=cache["samples"].shape[0])
        for key, expected_value in expected.items():
            self.assertAlmostEqual(actual[key], expected_value, delta=2e-6, msg=key)

    def test_merged_and_part_sweeps_match(self):
        arrays = make_fixture()
        configurations = [(0.5, 0.25), (1.0, 0.75), (1.5, 1.25)]
        with tempfile.TemporaryDirectory() as root:
            write_merged(root, "val", arrays)
            write_parts(root, "val", arrays)
            merged = load_cache(root, "val")
            parts = load_cache(root, "val", force_parts=True)
            merged_rows = evaluate_selection_sweep(
                merged, configurations, 3, os.path.join(root, "merged.jsonl"), cache_identity(merged, root, "val"), 999
            )
            part_rows = evaluate_selection_sweep(
                parts, configurations, 2, os.path.join(root, "parts.jsonl"), cache_identity(parts, root, "val"), 999
            )
            for merged_row, part_row in zip(merged_rows, part_rows):
                self.assertAlmostEqual(merged_row["val_crps_sample"], part_row["val_crps_sample"], delta=2e-6)
                self.assertAlmostEqual(
                    merged_row["val_crps_sum_quantile_d3u"], part_row["val_crps_sum_quantile_d3u"], delta=2e-6
                )

    def test_jsonl_resume_skips_completed_combination(self):
        arrays = make_fixture()
        configurations = [(0.5, 1.5), (1.0, 0.25), (2.0, 0.75)]
        with tempfile.TemporaryDirectory() as root:
            write_merged(root, "val", arrays)
            cache = load_cache(root, "val")
            identity = cache_identity(cache, root, "val")
            state_path = os.path.join(root, "state.jsonl")
            first = evaluate_selection_sweep(cache, configurations[:1], 8, state_path, identity, 999)[0]
            rows = evaluate_selection_sweep(cache, configurations, 8, state_path, identity, 999)
            self.assertEqual(rows[0], first)
            with open(state_path, "r", encoding="utf-8") as handle:
                state_rows = [json.loads(line) for line in handle]
            self.assertEqual(len(state_rows), len(configurations))
            self.assertEqual({scale_key(row["sum_scale"], row["residual_scale"]) for row in state_rows}, set(configurations))

    def test_crps_and_crps_sum_can_select_different_configurations(self):
        arrays = make_fixture(seed=11)
        # CRPS_SUM is invariant to residual_scale. Put the wide residual first so
        # its tie-break differs from per-channel CRPS on this fixture.
        configurations = [(0.5, 1.5), (0.5, 0.25), (2.0, 1.5), (2.0, 0.25)]
        with tempfile.TemporaryDirectory() as root:
            write_merged(root, "val", arrays)
            cache = load_cache(root, "val")
            rows = evaluate_selection_sweep(
                cache, configurations, 8, os.path.join(root, "state.jsonl"), cache_identity(cache, root, "val"), 999
            )
            best_crps = min(rows, key=lambda row: row["val_crps_sample"])
            best_sum = min(rows, key=lambda row: row["val_crps_sum_quantile_d3u"])
            self.assertNotEqual(
                scale_key(best_crps["sum_scale"], best_crps["residual_scale"]),
                scale_key(best_sum["sum_scale"], best_sum["residual_scale"]),
            )

    def test_main_scores_one_selected_test_scale_once(self):
        arrays = make_fixture()
        with tempfile.TemporaryDirectory() as root:
            write_merged(root, "val", arrays)
            write_merged(root, "test", arrays)
            argv = [
                "score_cached_r3ddiff_samples.py",
                "--cache_dir",
                root,
                "--sum_scales",
                "1.0",
                "--residual_scales",
                "0.5",
                "--select_metrics",
                "crps crps_sum",
                "--progress_interval",
                "999",
            ]
            with mock.patch("sys.argv", argv), mock.patch.object(
                scorer, "evaluate_scaled", wraps=scorer.evaluate_scaled
            ) as full_scorer:
                scorer.main()
            self.assertEqual(full_scorer.call_count, 1)
            with open(os.path.join(root, "sum_decomp_crps", "calibration_metrics.json"), encoding="utf-8") as handle:
                summary = json.load(handle)
            sweep_row = summary["val_sweep"][0]
            self.assertIn("val_crps_sample", sweep_row)
            self.assertIn("val_crps_sum_quantile_d3u", sweep_row)
            self.assertNotIn("val_sample_mean_mse", sweep_row)
            self.assertNotIn("val_picp90", sweep_row)

    def test_main_accepts_separate_validation_and_test_cache_roots(self):
        val_arrays = make_fixture(seed=13)
        test_arrays = make_fixture(seed=17)
        with tempfile.TemporaryDirectory() as root:
            val_root = os.path.join(root, "validation")
            test_root = os.path.join(root, "test")
            output_root = os.path.join(root, "output")
            os.makedirs(val_root)
            os.makedirs(test_root)
            write_parts(val_root, "val", val_arrays)
            write_parts(test_root, "test", test_arrays, rows_per_part=5)
            argv = [
                "score_cached_r3ddiff_samples.py",
                "--cache_dir",
                output_root,
                "--validation_cache_dir",
                val_root,
                "--test_cache_dir",
                test_root,
                "--output_dir",
                output_root,
                "--sum_scales",
                "1.0",
                "--residual_scales",
                "0.5",
                "--select_metrics",
                "crps crps_sum",
                "--force_parts",
                "--progress_interval",
                "999",
            ]
            with mock.patch("sys.argv", argv):
                scorer.main()
            with open(
                os.path.join(output_root, "sum_decomp_crps", "calibration_metrics.json"),
                encoding="utf-8",
            ) as handle:
                summary = json.load(handle)
            self.assertEqual(summary["validation_num_rows"], 8)
            self.assertEqual(summary["test_num_rows"], 8)
            self.assertEqual(summary["validation_cache_dir"], val_root)
            self.assertEqual(summary["test_cache_dir"], test_root)


    def test_selection_only_freezes_validation_without_test_cache(self):
        arrays = make_fixture(seed=19)
        with tempfile.TemporaryDirectory() as root:
            write_parts(root, "val", arrays)
            argv = [
                "score_cached_r3ddiff_samples.py",
                "--cache_dir",
                root,
                "--sum_scales",
                "0.5 1.0",
                "--residual_scales",
                "0.25",
                "--select_metrics",
                "crps crps_sum",
                "--force_parts",
                "--selection_only",
                "--progress_interval",
                "999",
            ]
            with mock.patch("sys.argv", argv):
                scorer.main()
            with open(os.path.join(root, "validation_selection.json"), encoding="utf-8") as handle:
                selection = json.load(handle)
            self.assertEqual(selection["validation_num_rows"], 8)
            self.assertEqual(selection["num_samples"], 11)
            self.assertEqual({row["metric"] for row in selection["selected"]}, {"crps", "crps_sum"})
            self.assertFalse(os.path.exists(os.path.join(root, "calibration_index.json")))

    def test_selection_artifact_rejects_scale_drift(self):
        arrays = make_fixture(seed=23)
        with tempfile.TemporaryDirectory() as root:
            write_merged(root, "val", arrays)
            base_argv = [
                "score_cached_r3ddiff_samples.py",
                "--cache_dir",
                root,
                "--residual_scales",
                "0.5",
                "--select_metrics",
                "crps crps_sum",
                "--selection_only",
                "--progress_interval",
                "999",
            ]
            with mock.patch("sys.argv", base_argv + ["--sum_scales", "1.0"]):
                scorer.main()
            with mock.patch("sys.argv", base_argv + ["--sum_scales", "2.0"]):
                with self.assertRaisesRegex(RuntimeError, "immutable validation selection"):
                    scorer.main()


if __name__ == "__main__":
    unittest.main()
