import hashlib
import json
import struct
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "fm9gv" / "compare_fm9gv_training.py"


class ComparisonGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="dcu-comparison-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.metrics = {
            "losses": [2.0, 1.9],
            "iterations": 2,
            "mean_elapsed_ms": 2.0,
            "peak_used_mb": 20.0,
            "peak_allocated_mb": 20.0,
            "peak_reserved_mb": 24.0,
        }
        self.args = [sys.executable, str(SCRIPT), "--expected-steps", "2"]
        for implementation in ("infinitrain", "pytorch"):
            metrics = dict(self.metrics, grad_norms=[1.0, 0.9])
            if implementation == "pytorch":
                metrics.update(elapsed_ms=2.0, elapsed_ms_per_step=[2.0, 2.0])
            else:
                metrics["elapsed_ms"] = [2.0, 2.0]
            self.write_metrics(implementation, metrics)
            self.args += [
                f"--{implementation}-json",
                str(self.root / f"{implementation}.json"),
            ]
            for snapshot in ("initial", "final", "grad"):
                path = self.root / f"{implementation}_{snapshot}.bin"
                np.array(
                    [1.0, 2.0] if snapshot == "initial" else [1.1, 2.1],
                    dtype=np.float32,
                ).tofile(path)
                self.args += [f"--{implementation}-{snapshot}", str(path)]

    def write_metrics(self, implementation, metrics):
        (self.root / f"{implementation}.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )

    def compare(self):
        return subprocess.run(self.args, capture_output=True, text=True)

    def test_matching_finite_runs_pass(self):
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["validation"]["passed"])

    def test_loss_drift_fails(self):
        self.write_metrics("infinitrain", dict(self.metrics, losses=[2.0, 2.0]))
        result = self.compare()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["validation"]["passed"])

    def test_nan_loss_fails(self):
        self.write_metrics(
            "infinitrain", dict(self.metrics, losses=[2.0, float("nan")])
        )
        self.assertNotEqual(self.compare().returncode, 0)

    def test_nan_rerun_removes_previous_passed_report(self):
        report = self.root / "comparison.json"
        report.write_text(
            json.dumps({"validation": {"passed": True}}), encoding="utf-8"
        )
        self.args += ["--output-json", str(report)]
        self.write_metrics(
            "infinitrain", dict(self.metrics, losses=[2.0, float("nan")])
        )
        self.assertNotEqual(self.compare().returncode, 0)
        self.assertFalse(
            report.exists(), "a failed comparison must not retain an old passed report"
        )

    def test_output_cannot_delete_an_input(self):
        input_path = self.root / "infinitrain.json"
        original = input_path.read_bytes()
        self.args += ["--output-json", str(input_path)]
        self.assertNotEqual(self.compare().returncode, 0)
        self.assertEqual(input_path.read_bytes(), original)

    def test_incomplete_training_fails(self):
        self.write_metrics(
            "infinitrain", dict(self.metrics, losses=[2.0], iterations=1)
        )
        self.assertNotEqual(self.compare().returncode, 0)

    def test_initial_parameter_mismatch_fails(self):
        np.array([2.0, 3.0], dtype=np.float32).tofile(
            self.root / "infinitrain_initial.bin"
        )
        result = self.compare()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["validation"]["passed"])

    def test_nonfinite_gradient_fails(self):
        np.array([float("inf"), 2.0], dtype=np.float32).tofile(
            self.root / "infinitrain_grad.bin"
        )
        self.assertNotEqual(self.compare().returncode, 0)

    def multigpu_metrics(self):
        return dict(
            self.metrics,
            world_size=2,
            rank_consistency_verified=True,
            rank_max_parameter_difference=0.0,
            rank_max_gradient_difference=0.0,
        )

    def test_verified_complete_two_rank_runs_pass(self):
        for implementation in ("infinitrain", "pytorch"):
            self.write_metrics(implementation, self.multigpu_metrics())
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["world_size"], 2)

    def write_rank_pair(self):
        self.args += [
            "--expected-world-size",
            "2",
            "--sample-bin",
            str(self.root / "sample.rank{rank}.bin"),
        ]
        for rank in (0, 1):
            shared = dict(
                self.multigpu_metrics(),
                rank=rank,
                loss_reduction="global_valid_token_mean",
            )
            actual = dict(
                shared,
                device_index=rank,
                local_valid_tokens=rank + 1,
                local_losses=[2.5, 2.0] if rank else [1.0, 1.7],
                global_valid_tokens=3,
            )
            reference = dict(
                shared,
                sample_index=rank,
                valid_labels=rank + 1,
                global_valid_labels=3,
                input_ids_sha256=hashlib.sha256(struct.pack("<2q", 5, 6)).hexdigest(),
                labels_sha256=hashlib.sha256(
                    struct.pack("<2q", 6, 7 if rank else -100)
                ).hexdigest(),
                sequence_length=2,
                visual_tokens=1,
                hidden_size=1,
            )
            tag = ".rank1" if rank else ""
            (self.root / f"infinitrain.json{tag}").write_text(json.dumps(actual))
            self.write_metrics("pytorch" + tag, reference)
            (self.root / f"sample.rank{rank}.bin").write_bytes(
                struct.pack("<8sqqqq", b"FM9MM001", 1, 2, 1, 1)
                + struct.pack("<5qf", 5, 6, 6, 7 if rank else -100, 0, 0.5)
            )

    def test_audit_all_rank_inputs(self):
        self.write_rank_pair()
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        audit = json.loads(result.stdout)["rank_audit"]
        self.assertEqual(audit["global_valid_labels"], 3)
        self.assertAlmostEqual(audit["max_reduction_error"], 0.0)
        first, second = audit["ranks"]
        self.assertNotEqual(first["labels_sha256"], second["labels_sha256"])

    def test_audit_rejects_missing_rank_despite_passing_rank_zero(self):
        self.write_rank_pair()
        (self.root / "infinitrain.json.rank1").unlink()
        self.assertNotEqual(self.compare().returncode, 0)

    def test_audit_rejects_inconsistent_rank(self):
        for filename, change in (
            ("infinitrain.json.rank1", {"losses": [2.0, 1.91]}),
            ("infinitrain.json.rank1", {"local_losses": [3.0, 2.1]}),
            ("infinitrain.json.rank1", {"local_losses": [float("nan"), 2.0]}),
            ("infinitrain.json.rank1", {"grad_norms": [1.0, float("inf")]}),
            ("pytorch.rank1.json", {"clip_scales": [1.0]}),
            ("pytorch.rank1.json", {"mean_elapsed_ms": -1.0}),
            ("infinitrain.json.rank1", {"rank_max_gradient_difference": 0.1}),
            ("infinitrain.json.rank1", {"device_index": 0}),
            ("pytorch.rank1.json", {"sample_index": 0}),
            ("pytorch.rank1.json", {"valid_labels": 1}),
            ("pytorch.rank1.json", {"global_valid_labels": 2}),
        ):
            with self.subTest(change=change):
                previous = self.args.copy()
                self.write_rank_pair()
                path = self.root / filename
                path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
                self.assertNotEqual(self.compare().returncode, 0)
                self.args = previous

    def test_audit_rejects_wrong_sample(self):
        self.write_rank_pair()
        (self.root / "sample.rank1.bin").write_bytes(
            (self.root / "sample.rank0.bin").read_bytes()
        )
        self.assertIn("sample label count mismatch", self.compare().stderr)

    def test_audit_rejects_wrong_token_with_matching_length(self):
        self.write_rank_pair()
        with (self.root / "sample.rank1.bin").open("r+b") as sample:
            sample.seek(40)
            sample.write(struct.pack("<q", 9))
        self.assertIn("digest mismatch", self.compare().stderr)

    def test_audit_rejects_out_of_range_image_index(self):
        self.write_rank_pair()
        with (self.root / "sample.rank1.bin").open("r+b") as sample:
            sample.seek(40 + 4 * 8)
            sample.write(struct.pack("<q", 2))
        self.assertIn("invalid visual token positions", self.compare().stderr)

    def test_training_requires_nonzero_parameter_update(self):
        self.args.append("--require-update")
        self.assertEqual(self.compare().returncode, 0)
        (self.root / "infinitrain_final.bin").write_bytes(
            (self.root / "infinitrain_initial.bin").read_bytes()
        )
        result = self.compare()
        self.assertEqual(result.returncode, 1)
        self.assertIn("did not change", result.stdout)

    def test_report_cannot_replace_rank_input(self):
        self.write_rank_pair()
        path = self.root / "infinitrain.json.rank1"
        before = path.read_bytes()
        self.args += ["--output-json", str(path)]
        self.assertEqual(self.compare().returncode, 2)
        self.assertEqual(before, path.read_bytes())

    def test_world_size_mismatch_fails(self):
        self.write_metrics("infinitrain", self.multigpu_metrics())
        result = self.compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("world_size mismatch", result.stderr)

    def test_multigpu_missing_consistency_proof_fails(self):
        self.write_metrics("infinitrain", self.multigpu_metrics())
        self.write_metrics("pytorch", dict(self.metrics, world_size=2))
        result = self.compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not verify", result.stderr)

    def test_multigpu_divergent_gradient_replica_fails(self):
        self.write_metrics("infinitrain", self.multigpu_metrics())
        self.write_metrics(
            "pytorch", dict(self.multigpu_metrics(), rank_max_gradient_difference=1e-12)
        )
        result = self.compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("replicas are not identical", result.stderr)

    def test_multigpu_nan_parameter_replica_fails(self):
        self.write_metrics(
            "infinitrain",
            dict(self.multigpu_metrics(), rank_max_parameter_difference=float("nan")),
        )
        self.write_metrics("pytorch", self.multigpu_metrics())
        result = self.compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("replicas are not identical", result.stderr)


if __name__ == "__main__":
    unittest.main()
