import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
SMOKE = "run_transformer_example_smoke.sh"
PRETRAINED = "run_pretrained_weight_smoke.sh"
TP2 = "run_llama3_tp2_real_weights.sh"
STEP = "E1110 main.cc:648] step    1/1 | train loss 15.002412 | lr 1e-4\n"

MODEL = r"""#!/usr/bin/env bash
echo 'Model Config: test'
if [[ ${0##*/} == "$STUB_MODEL" ]]; then
    printf '%s' "$STUB_LOG"
    exit "$STUB_EXIT"
fi
for arg in "$@"; do
    if [[ $arg == --num_iteration=* ]]; then
        n=${arg#*=}
        for ((i=1; i<=n; ++i)); do
            echo "step $i/$n | train loss 1.5 | lr 1e-4"
        done
    fi
done
"""


@unittest.skipUnless(
    os.name == "posix" and shutil.which("bash"), "requires Linux/WSL and Bash"
)
class TransformerSmokeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="dcu smoke ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("gpt2", "llama3", "mixtral", "torchrun"):
            path = self.root / name
            stub = '#!/usr/bin/env bash\nshift 4\nexec "$@"\n'
            path.write_text(stub if name == "torchrun" else MODEL)
            path.chmod(0o755)
        weights = self.root / "weights.bin"
        weights.write_bytes(b"stub")
        data = self.root / "data"
        self.args = {
            SMOKE: [data],
            PRETRAINED: [weights, weights, data],
            TP2: [weights, weights, self.root / "llama.log"],
        }

    def invoke(self, script, model="llama3", log=STEP, code=0):
        return subprocess.run(
            ["bash", SCRIPTS / script, self.root, *self.args[script]],
            env=dict(
                os.environ,
                PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                STUB_MODEL=model,
                STUB_LOG=log,
                STUB_EXIT=str(code),
            ),
            text=True,
            capture_output=True,
            timeout=20,
        )

    def test_complete_training_passes(self):
        for script in self.args:
            with self.subTest(script=script):
                result = self.invoke(script)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("step    1/1", result.stdout)
                if script == SMOKE:
                    self.assertIn("step 3/3", result.stdout)

    def test_zero_exit_does_not_mask_bad_loss(self):
        for script, model, log in (
            (SMOKE, "gpt2", STEP.replace("15.002412", "nan")),
            (PRETRAINED, "llama3", STEP.replace("15.002412", "inf")),
            (TP2, "llama3", ""),
            (TP2, "llama3", STEP * 2),
            (PRETRAINED, "gpt2", STEP.replace("15.002412", "-1.2")),
            (SMOKE, "mixtral", STEP.replace("1/1", "1/3")),
            (SMOKE, "mixtral", STEP),
        ):
            with self.subTest(script=script, model=model, log=log):
                result = self.invoke(script, model, log)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("invalid training loss", result.stderr)
                self.assertNotIn(f"{model}: PASS", result.stdout)
                self.assertNotIn("training passed", result.stdout)

    def test_nonzero_exit_is_preserved_even_with_valid_loss(self):
        for script in self.args:
            with self.subTest(script=script):
                self.assertEqual(self.invoke(script, code=17).returncode, 17)


if __name__ == "__main__":
    unittest.main()
