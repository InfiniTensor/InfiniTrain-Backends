import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "fm9gv/compare_strict_gradients.py"
SPEC = importlib.util.spec_from_file_location("strict_gradient_comparison", SOURCE)
COMPARISON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARISON)


class StrictGradientTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for side in ("actual", "reference"):
            for rank in range(2):
                directory = self.root / side / f"rank{rank}"
                directory.mkdir(parents=True)
                np.array([0.5, -0.25], dtype=np.float32).tofile(
                    directory / "initial.bin"
                )
                np.array([1.0, 2.0], dtype=np.float32).tofile(
                    directory / "gradient.bin"
                )
                (directory / "manifest.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "stage": "before_clip",
                            "optimizer_step": 0,
                            "rank": rank,
                            "world_size": 2,
                            "dtype": "float32",
                            "loss_reduction": "global_valid_token_mean",
                            "input_sha256": {"sample": "a" * 64, "vpm": "b" * 64},
                            "parameters": [
                                {
                                    "name": "visual.weight",
                                    "shape": [1, 2],
                                    "initial_file": "initial.bin",
                                    "gradient_file": "gradient.bin",
                                }
                            ],
                        }
                    )
                )

    def compare(self):
        return COMPARISON.compare(self.root / "actual", self.root / "reference")

    def change(self, update, side="actual", rank=0):
        path = self.root / side / f"rank{rank}" / "manifest.json"
        manifest = json.loads(path.read_text())
        update(manifest)
        path.write_text(json.dumps(manifest))

    def test_complete_equal_pair_passes(self):
        result = self.compare()
        self.assertTrue(result["validation"]["passed"])
        self.assertEqual(result["complete_gradient"]["elements"], 4)
        self.assertEqual(result["replica_max_absolute_error"], 0)

    def test_initial_state_must_be_exact(self):
        np.array([0.50000006, -0.25], dtype=np.float32).tofile(
            self.root / "actual/rank0/initial.bin"
        )
        self.assertFalse(self.compare()["validation"]["passed"])

    def test_different_backward_cannot_pass_on_loss_only(self):
        for rank in range(2):
            np.array([1.0, -2.0], dtype=np.float32).tofile(
                self.root / f"actual/rank{rank}/gradient.bin"
            )
        result = self.compare()
        self.assertFalse(result["validation"]["passed"])
        self.assertGreater(result["complete_gradient"]["relative_l2_error"], 1)

    def test_one_unsynchronized_replica_fails(self):
        np.array([1.0000001, 2.0], dtype=np.float32).tofile(
            self.root / "actual/rank1/gradient.bin"
        )
        result = self.compare()
        self.assertFalse(result["validation"]["passed"])
        self.assertTrue(
            any(
                "replicas differ" in value for value in result["validation"]["failures"]
            )
        )

    def test_missing_gradient_is_rejected(self):
        self.change(lambda value: value["parameters"][0].update(gradient_file=None))
        with self.assertRaisesRegex(
            ValueError, "missing initial value or trainable gradient"
        ):
            self.compare()

    def test_parameter_coverage_mismatch_is_rejected(self):
        self.change(
            lambda value: value["parameters"][0].update(name="different.weight")
        )
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            self.compare()

    def test_shape_mismatch_even_same_numel_is_rejected(self):
        self.change(lambda value: value["parameters"][0].update(shape=[2, 1]))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            self.compare()

    def test_truncated_file_is_rejected(self):
        (self.root / "actual/rank0/gradient.bin").write_bytes(b"1234")
        with self.assertRaisesRegex(ValueError, "byte count"):
            self.compare()

    def test_nonfinite_gradient_is_rejected(self):
        np.array([np.nan, 2.0], dtype=np.float32).tofile(
            self.root / "actual/rank0/gradient.bin"
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.compare()

    def test_snapshot_after_update_is_rejected(self):
        self.change(lambda value: value.update(optimizer_step=1))
        with self.assertRaisesRegex(ValueError, "after an optimizer update"):
            self.compare()

    def test_incomplete_rank_inventory_is_rejected(self):
        (self.root / "actual/rank1/manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete ranks"):
            self.compare()

    def test_path_escape_is_rejected(self):
        self.change(
            lambda value: value["parameters"][0].update(gradient_file="../outside.bin")
        )
        with self.assertRaisesRegex(ValueError, "escapes snapshot"):
            self.compare()

    def test_invalid_reduction_is_rejected(self):
        self.change(lambda value: value.update(loss_reduction="mean_of_local_means"))
        with self.assertRaisesRegex(ValueError, "loss reduction"):
            self.compare()

    def test_different_sample_is_rejected(self):
        self.change(lambda value: value["input_sha256"].update(sample="c" * 64))
        with self.assertRaisesRegex(ValueError, "input hashes differ"):
            self.compare()

    def test_missing_input_proof_is_rejected(self):
        self.change(lambda value: value.pop("input_sha256"))
        with self.assertRaisesRegex(ValueError, "SHA256 proof"):
            self.compare()

    def run_cli(self, output, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(SOURCE),
                "--actual",
                str(self.root / "actual"),
                "--reference",
                str(self.root / "reference"),
                "--output-json",
                str(output),
                *extra,
            ],
            text=True,
            capture_output=True,
        )

    def test_cli_output_cannot_overwrite_snapshot_manifest_or_tensors(self):
        before = {
            str(path): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        for side in ("actual", "reference"):
            for filename in ("manifest.json", "initial.bin", "gradient.bin"):
                with self.subTest(side=side, filename=filename):
                    result = self.run_cli(self.root / side / "rank0" / filename)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("outside both snapshot directories", result.stderr)
        after = {
            str(path): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after, before)

    def test_cli_output_inside_snapshot_directory_is_not_created(self):
        for output in (
            self.root / "actual/report.json",
            self.root / "reference/rank1/report.json",
        ):
            with self.subTest(output=output):
                result = self.run_cli(output)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(output.exists())

    def test_requested_world_size_and_distinct_rank_samples(self):
        report = self.root / "strict.json"
        for side in ("actual", "reference"):
            for rank in (0, 1):
                self.change(
                    lambda v: v.update(
                        local_valid_tokens=rank + 1, global_valid_tokens=3
                    ),
                    side=side,
                    rank=rank,
                )
        result = self.run_cli(report, "--expected-world-size", "8")
        self.assertIn("expected 8 ranks", result.stdout)
        result = self.run_cli(report, "--expected-world-size", "2")
        self.assertIn("distinct rank samples", result.stdout)
        for side in ("actual", "reference"):
            self.change(
                lambda v: v["input_sha256"].update(sample="c" * 64), side=side, rank=1
            )
        result = self.run_cli(report, "--expected-world-size", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.change(lambda v: v.update(global_valid_tokens=4))
        result = self.run_cli(report, "--expected-world-size", "2")
        self.assertIn("global valid-token count", result.stdout)

    def test_cli_accepts_safe_external_report(self):
        output = self.root / "comparison.json"
        result = self.run_cli(output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(output.read_text())["validation"]["passed"])

    def test_invalid_tolerance_invalidates_previous_safe_report(self):
        output = self.root / "comparison.json"
        output.write_text(json.dumps({"validation": {"passed": True}}))
        result = self.run_cli(output, "--gradient-atol", "-1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
