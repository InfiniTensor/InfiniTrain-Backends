from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
STEP = "E1110 main.cc:648] step    1/1 | train loss 15.002412 | lr 1e-4\n"


class LossComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "input.bin"
        self.log = self.root / "train.log"
        self.log.write_text(STEP, encoding="utf-8")
        self.write_tokens()

    def write_tokens(self, magic=20240520, fmt="H", count=16):
        header = struct.pack("<iii", magic, 1, count) + bytes(1012)
        self.data.write_bytes(header + struct.pack("<16" + fmt, *range(16)))

    def invoke(self, status, *args, name="gpt2", reference=15.0024051666):
        script = SCRIPTS / f"compare_{name}_hf_loss.py"
        argv = [
            str(script),
            "--input-bin",
            str(self.data),
            "--model-dir",
            str(self.root),
        ]
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "path", [str(SCRIPTS), *sys.path]), patch.object(
            sys, "argv", argv + list(args)
        ), patch("hf_loss_common.reference_loss", return_value=reference) as compute:
            with redirect_stdout(out), redirect_stderr(err), self.assertRaises(
                SystemExit
            ) as exit_:
                runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(exit_.exception.code, status, err.getvalue() + out.getvalue())
        if status == 2:
            self.assertIn("error:", err.getvalue())
            return compute
        result = json.loads(out.getvalue())
        self.assertIs(result["passed"], status == 0)
        self.assertEqual(result["pytorch_loss"], reference)
        return compute

    def test_first_batch_and_shift_for_both_models(self):
        for name, model_type, magic, fmt in (
            ("gpt2", "gpt2", 20240520, "H"),
            ("llama3", "llama", 20240801, "I"),
        ):
            with self.subTest(name=name):
                self.write_tokens(magic, fmt)
                compute = self.invoke(0, "--dcu-log", str(self.log), name=name)
                compute.assert_called_once_with(
                    self.root, model_type, tuple(range(8)), tuple(range(1, 9))
                )

    def test_out_of_tolerance_and_manual_loss(self):
        self.invoke(1, "--dcu-log", str(self.log), "--atol", "0")
        self.invoke(0, "--dcu-loss", "15.002412", "--atol", "0", "--rtol", "1e-6")
        self.invoke(1, "--dcu-loss", "15.1")

    def test_reject_missing_ambiguous_or_invalid_step(self):
        for line in (
            "",
            STEP * 2,
            STEP.replace("1/1", "2/2"),
            STEP.replace("train", "val"),
            STEP.replace("15.002412", "nan"),
            STEP.replace("15.002412", "inf"),
            STEP.replace("15.002412", "15.x"),
        ):
            with self.subTest(line=line):
                self.log.write_text(line, encoding="utf-8")
                self.invoke(2, "--dcu-log", str(self.log)).assert_not_called()

    def test_reject_nonfinite_reference(self):
        for value in (float("nan"), float("inf")):
            self.invoke(2, "--dcu-loss", "15", reference=value).assert_called_once()

    def test_reject_bad_arguments_before_loading_model(self):
        self.invoke(2).assert_not_called()
        self.invoke(2, "--dcu-loss", "nan").assert_not_called()
        for option, value in (
            ("--dcu-log", str(self.log)),
            ("--atol", "-1"),
            ("--rtol", "nan"),
            ("--atol", "inf"),
            ("--sequence-length", "0"),
            ("--sequence-length", "1025"),
        ):
            self.invoke(2, "--dcu-loss", "15", option, value).assert_not_called()

    def test_reject_wrong_format_short_header_or_payload(self):
        self.invoke(2, "--dcu-loss", "15", name="llama3").assert_not_called()
        self.data.write_bytes(b"short")
        self.invoke(2, "--dcu-loss", "15").assert_not_called()
        for count in (15, 17):
            self.write_tokens(count=count)
            self.invoke(2, "--dcu-loss", "15").assert_not_called()


if __name__ == "__main__":
    unittest.main()
