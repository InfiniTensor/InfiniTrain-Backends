import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]

PYTHON_STAGE = r"""import json
import os
from pathlib import Path
import sys
import subprocess

if "--no-python" in sys.argv:
    index = next(index for index, value in enumerate(sys.argv) if Path(value).name == "fm9gv_multimodal_alignment")
    (Path(os.environ["EXPECTED_OUT_DIR"]) / "process-launcher.json").write_text(json.dumps({
        "arguments": sys.argv[1:], "cwd": os.getcwd(), "run_id": os.environ.get("INFINI_RUN_ID")}))
    raise SystemExit(subprocess.run(sys.argv[index:]).returncode)
stage = "pytorch" if any(Path(value).name == "prepare_fm9gv_multimodal_alignment.py" for value in sys.argv) else "compare"
report = Path(os.environ["EXPECTED_OUT_DIR"]) / "comparison.json"
if report.exists():
    raise RuntimeError("a previous comparison report reached a new workflow stage")
with open(os.environ["STAGE_LOG"], "a") as log:
    log.write(stage + "\n")
code = int(os.environ.get("PYTORCH_EXIT_CODE" if stage == "pytorch" else "COMPARE_EXIT_CODE", "0"))
if code:
    sys.exit(code)
if stage == "pytorch":
    (Path(os.environ["EXPECTED_OUT_DIR"]) / "launcher.json").write_text(json.dumps({"arguments": sys.argv[1:], "visible_devices": os.environ.get("HIP_VISIBLE_DEVICES")}))
    for flag in ("--output-bin", "--vpm-input-bin"):
        template = sys.argv[sys.argv.index(flag) + 1]
        for rank in range(int(os.environ.get("NUM_GPUS", "1"))):
            Path(template.replace("{rank}", str(rank))).write_bytes(b"fixture")
else:
    output = next(value.split("=", 1)[1] for value in sys.argv if value.startswith("--output-json="))
    payload = {"validation": {"passed": True}, "run_id": "current"}
    Path(output).write_text(json.dumps(payload))
    print(json.dumps(payload))
"""

BUILD_STAGE = r"""import os
import sys
with open(os.environ["STAGE_LOG"], "a") as log:
    log.write("build\n")
sys.exit(int(os.environ.get("BUILD_EXIT_CODE", "0")))
"""

CPP_STAGE = r"""import os
import json
from pathlib import Path
import sys
if (Path(os.environ["EXPECTED_OUT_DIR"]) / "comparison.json").exists():
    raise RuntimeError("an old report survived into the C++ stage")
with open(os.environ["STAGE_LOG"], "a") as log:
    log.write("infinitrain\n")
(Path(os.environ["EXPECTED_OUT_DIR"]) / "cpp-arguments.json").write_text(json.dumps(sys.argv[1:]))
(Path(os.environ["EXPECTED_OUT_DIR"]) / "cpp-environment.json").write_text(json.dumps({
    "cwd": os.getcwd(), "run_id": os.environ.get("INFINI_RUN_ID")}))
sys.exit(int(os.environ.get("CPP_EXIT_CODE", "0")))
"""


@unittest.skipUnless(
    os.name == "posix" and shutil.which("bash"), "requires Linux/WSL and Bash"
)
class WorkflowReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="dcu-workflow-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scripts = self.root / "source with spaces" / "backends/dcu/scripts"
        self.scripts.mkdir(parents=True)
        for name in (
            "run_all_fm9gv.sh",
            "run_strict_fm9gv.sh",
            "fm9gv_common.sh",
            "run_pytorch_fm9gv.sh",
            "run_infinitrain_fm9gv.sh",
            "compare_fm9gv.sh",
        ):
            shutil.copyfile(SCRIPTS / name, self.scripts / name)
        self.model = self.root / "model with spaces"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        for name in (
            "fm9gv_text_fp32.bin",
            "fm9gv_vision_fp32.bin",
            "fm9gv_resampler_fp32.bin",
        ):
            (self.model / name).write_bytes(b"fixture")
        self.build = self.root / "build with spaces"
        self.build.mkdir()
        self.bin = self.root / "bin with spaces"
        self.bin.mkdir()
        self.write_executable(self.bin / "python-stage", PYTHON_STAGE)
        self.write_executable(self.bin / "cmake", BUILD_STAGE)
        self.write_executable(self.build / "fm9gv_multimodal_alignment", CPP_STAGE)
        self.output = self.root / "results with spaces"
        self.stage_log = self.root / "stages.txt"
        self.environment = dict(os.environ)
        for key in (
            "DCU_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "GPU_IDS",
            "INFINI_RUN_ID",
        ):
            self.environment.pop(key, None)
        self.environment.update(
            BACKENDS_ROOT=str(self.scripts.parents[2]),
            BUILD_DIR=str(self.build),
            OUT_DIR=str(self.output),
            EXPECTED_OUT_DIR=str(self.output),
            MODEL_DIR=str(self.model),
            FINETUNE_DIR=str(self.root),
            PYTHON=str(self.bin / "python-stage"),
            PATH=str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            STAGE_LOG=str(self.stage_log),
            NUM_GPUS="1",
            GPU_ID="0",
            DCU_LAUNCH_MODE="thread",
            PYTORCH_EXIT_CODE="0",
            CPP_EXIT_CODE="0",
            BUILD_EXIT_CODE="0",
            COMPARE_EXIT_CODE="0",
        )

    def write_executable(self, path, body):
        path.write_text("#!" + sys.executable + "\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def old_report(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "comparison.json").write_text(
            json.dumps({"validation": {"passed": True}, "run_id": "previous"})
        )
        (self.output / "comparison.log").write_text("previous passed result\n")

    def run_workflow(self):
        return subprocess.run(
            ["bash", str(self.scripts / "run_all_fm9gv.sh")],
            env=self.environment,
            cwd=self.root,
            text=True,
            capture_output=True,
        )

    def stages(self):
        return (
            self.stage_log.read_text().splitlines() if self.stage_log.exists() else []
        )

    def assert_no_comparison(self):
        self.assertFalse((self.output / "comparison.json").exists())
        self.assertFalse((self.output / "comparison.log").exists())

    def test_pytorch_failure_removes_old_passed_report(self):
        self.old_report()
        self.environment["PYTORCH_EXIT_CODE"] = "7"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(self.stages(), ["pytorch"])
        self.assert_no_comparison()

    def test_invalid_gpu_count_removes_old_training_report_before_setup_fails(self):
        self.old_report()
        self.environment["NUM_GPUS"] = "0"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.stages(), [])
        self.assert_no_comparison()

    def test_invalid_launch_mode_removes_old_training_report_before_setup_fails(self):
        self.old_report()
        self.environment["DCU_LAUNCH_MODE"] = "invalid"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.stages(), [])
        self.assert_no_comparison()

    def assert_strict_setup_failure_invalidates_report(self, key, value):
        self.output.mkdir()
        report = self.output / "strict-gradient-comparison.json"
        report.write_text(json.dumps({"validation": {"passed": True}}))
        self.environment[key] = value
        result = subprocess.run(
            ["bash", str(self.scripts / "run_strict_fm9gv.sh")],
            env=self.environment,
            cwd=self.root,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.stages(), [])
        self.assertFalse(report.exists())

    def test_invalid_gpu_count_removes_old_strict_report_before_setup_fails(self):
        self.assert_strict_setup_failure_invalidates_report("NUM_GPUS", "0")

    def test_invalid_launch_mode_removes_old_strict_report_before_setup_fails(self):
        self.assert_strict_setup_failure_invalidates_report(
            "DCU_LAUNCH_MODE", "invalid"
        )

    def test_cpp_failure_removes_old_passed_report(self):
        self.old_report()
        self.environment["CPP_EXIT_CODE"] = "9"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertEqual(self.stages(), ["pytorch", "build", "infinitrain"])
        self.assert_no_comparison()

    def test_build_failure_preserves_its_exit_code(self):
        self.old_report()
        self.environment["BUILD_EXIT_CODE"] = "11"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 11, result.stderr)
        self.assertEqual(self.stages(), ["pytorch", "build"])
        self.assert_no_comparison()

    def test_success_writes_only_the_current_report(self):
        self.old_report()
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.stages(), ["pytorch", "build", "infinitrain", "compare"])
        report = json.loads((self.output / "comparison.json").read_text())
        self.assertEqual(report, {"validation": {"passed": True}, "run_id": "current"})
        self.assertNotIn("previous", (self.output / "comparison.log").read_text())

    def test_new_output_directory_and_no_old_report(self):
        self.assertFalse(self.output.exists())
        self.environment["PYTORCH_EXIT_CODE"] = "7"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertTrue(self.output.is_dir())
        self.assert_no_comparison()

    def test_default_output_follows_custom_build_directory(self):
        self.output = self.build / "fm9gv_benchmark_results"
        self.environment.pop("OUT_DIR")
        self.environment["EXPECTED_OUT_DIR"] = str(self.output)
        self.environment["PYTORCH_EXIT_CODE"] = "7"
        self.old_report()
        result = self.run_workflow()
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assert_no_comparison()

    def test_model_validation_failure_also_invalidates_old_report(self):
        self.old_report()
        (self.model / "config.json").unlink()
        result = self.run_workflow()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.stages(), [])
        self.assert_no_comparison()

    def test_compare_failure_does_not_restore_the_old_report(self):
        self.old_report()
        self.environment["COMPARE_EXIT_CODE"] = "13"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 13, result.stderr)
        self.assertEqual(self.stages(), ["pytorch", "build", "infinitrain", "compare"])
        self.assertFalse((self.output / "comparison.json").exists())
        self.assertNotIn("previous", (self.output / "comparison.log").read_text())

    def test_two_card_launcher_exposes_both_cards_and_rank_inputs(self):
        self.environment["NUM_GPUS"] = "2"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        launcher = json.loads((self.output / "launcher.json").read_text())
        self.assertEqual(launcher["visible_devices"], "0,1")
        self.assertIn("--nproc_per_node=2", launcher["arguments"])
        for rank in range(2):
            self.assertTrue((self.output / f"pytorch_sample.rank{rank}.bin").is_file())
        cpp = json.loads((self.output / "cpp-arguments.json").read_text())
        self.assertIn("--num_gpus=2", cpp)
        self.assertIn(
            "--sample_bin=" + str(self.output / "pytorch_sample.rank{rank}.bin"), cpp
        )

    def test_explicit_visible_devices_are_preserved(self):
        self.environment.update(NUM_GPUS="2", DCU_VISIBLE_DEVICES="2,4")
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        launcher = json.loads((self.output / "launcher.json").read_text())
        self.assertEqual(launcher["visible_devices"], "2,4")

    def test_fp32_runner_does_not_enable_bf16_autocast(self):
        self.environment["DTYPE"] = "float32"
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        cpp = json.loads((self.output / "cpp-arguments.json").read_text())
        self.assertIn("--dtype=float32", cpp)
        self.assertIn("--autocast=false", cpp)

    def test_process_mode_launches_cpp_workers_with_coherent_rendezvous(self):
        self.environment.update(
            NUM_GPUS="2", DCU_LAUNCH_MODE="process", INFINI_RUN_ID="acceptance-run-42"
        )
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        launcher = json.loads((self.output / "process-launcher.json").read_text())
        self.assertIn("--no-python", launcher["arguments"])
        self.assertIn("--nproc_per_node=2", launcher["arguments"])
        self.assertEqual(launcher["run_id"], "acceptance-run-42")
        self.assertEqual(launcher["cwd"], str(self.output))
        cpp = json.loads((self.output / "cpp-arguments.json").read_text())
        self.assertIn("--num_gpus=1", cpp)
        worker = json.loads((self.output / "cpp-environment.json").read_text())
        self.assertEqual(
            worker, {"cwd": str(self.output), "run_id": launcher["run_id"]}
        )
        self.assertEqual(self.stages(), ["pytorch", "build", "infinitrain", "compare"])

    def test_process_mode_generates_different_ids_for_separate_launches(self):
        self.environment.update(NUM_GPUS="2", DCU_LAUNCH_MODE="process")
        self.environment.pop("INFINI_RUN_ID", None)
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        first = json.loads((self.output / "process-launcher.json").read_text())[
            "run_id"
        ]
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        second = json.loads((self.output / "process-launcher.json").read_text())[
            "run_id"
        ]
        self.assertTrue(first.startswith("fm9gv-"))
        self.assertNotEqual(first, second)

    def test_process_mode_preserves_cpp_failure_status(self):
        self.environment.update(
            NUM_GPUS="2", DCU_LAUNCH_MODE="process", CPP_EXIT_CODE="19"
        )
        self.old_report()
        result = self.run_workflow()
        self.assertEqual(result.returncode, 19, result.stderr)
        self.assertEqual(self.stages(), ["pytorch", "build", "infinitrain"])
        self.assert_no_comparison()


if __name__ == "__main__":
    unittest.main()
