import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

SOURCE = Path(__file__).resolve().parents[1] / "fm9gv/strict_gradient_snapshot.py"
SPEC = importlib.util.spec_from_file_location("fm9gv_strict_snapshot", SOURCE)
SNAPSHOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SNAPSHOT)


@unittest.skipIf(torch is None, "CPU Torch is required for snapshot layout checks")
class GradientSnapshotTests(unittest.TestCase):
    def test_encoder_container_name_preserves_initial_and_gradient_values(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        parameter.square().sum().backward()
        for gradients in (False, True):
            name, value, shape, original = next(
                SNAPSHOT.canonical_tensors(
                    [("vpm.encoder.layers.3.layer_norm1.weight", parameter)],
                    gradients=gradients,
                )
            )
            self.assertEqual(name, "vpm.encoder.3.layer_norm1.weight")
            self.assertEqual(shape, [2])
            self.assertEqual(original, "vpm.encoder.layers.3.layer_norm1.weight")
            self.assertTrue(
                torch.equal(value, parameter.grad if gradients else parameter)
            )

    def test_matmul_projection_gradient_matches_linear_checkpoint_layout(self):
        projection = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        linear_weight = torch.nn.Parameter(projection.detach().t().clone())
        inputs = torch.tensor([[0.5, -0.2], [0.8, 0.7]])
        (inputs @ projection).square().sum().backward()
        torch.nn.functional.linear(inputs, linear_weight).square().sum().backward()
        name, gradient, shape, original = next(
            SNAPSHOT.canonical_tensors([("resampler.proj", projection)], gradients=True)
        )
        self.assertEqual(name, "resampler.proj.weight")
        self.assertEqual(shape, [2, 2])
        self.assertTrue(torch.equal(gradient, linear_weight.grad))
        self.assertEqual(original, "resampler.proj")

    def test_patch_convolution_gradient_matches_linear_patch_layout(self):
        conv_weight = torch.nn.Parameter(
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 24
        )
        linear_weight = torch.nn.Parameter(conv_weight.detach().reshape(2, 12).clone())
        pixels = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2) / 12
        torch.nn.functional.conv2d(
            pixels, conv_weight, stride=2
        ).square().sum().backward()
        torch.nn.functional.linear(
            pixels.reshape(1, 12), linear_weight
        ).square().sum().backward()
        _, gradient, shape, _ = next(
            SNAPSHOT.canonical_tensors(
                [("vpm.embeddings.patch_embedding.weight", conv_weight)], gradients=True
            )
        )
        self.assertEqual(shape, [2, 12])
        self.assertTrue(
            torch.allclose(gradient, linear_weight.grad, atol=1e-6, rtol=1e-6)
        )

    def test_qkv_split_preserves_all_gradient_elements(self):
        weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(6, 2))
        weight.square().sum().backward()
        pieces = list(
            SNAPSHOT.canonical_tensors(
                [("resampler.attn.in_proj_weight", weight)], gradients=True
            )
        )
        self.assertEqual(
            [entry[0] for entry in pieces],
            [
                "resampler.q_proj.weight",
                "resampler.k_proj.weight",
                "resampler.v_proj.weight",
            ],
        )
        self.assertTrue(
            torch.equal(torch.cat([entry[1] for entry in pieces]), weight.grad)
        )

    def test_snapshot_seals_actual_input_bytes_before_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample = root / "sample.bin"
            pixels = root / "vpm.bin"
            sample.write_bytes(b"exact token and label bytes")
            pixels.write_bytes(b"exact FP32 pixel bytes")
            parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
            snapshot = SNAPSHOT.GradientSnapshot(
                root / "snapshots",
                [("visual.weight", parameter)],
                rank=0,
                world_size=1,
                dtype="float32",
                input_files={"sample": sample, "vpm": pixels},
            )
            parameter.square().sum().backward()
            snapshot.write_gradients(
                step=0,
                loss=5,
                local_loss=5,
                local_valid_tokens=2,
                global_valid_tokens=2,
            )
            manifest = json.loads((root / "snapshots/rank0/manifest.json").read_text())
            self.assertEqual(
                manifest["input_sha256"]["sample"],
                hashlib.sha256(sample.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["input_sha256"]["vpm"],
                hashlib.sha256(pixels.read_bytes()).hexdigest(),
            )
            self.assertEqual(manifest["optimizer_step"], 0)
            self.assertEqual(
                manifest["parameters"][0]["gradient_file"], "00000.gradient.bin"
            )


if __name__ == "__main__":
    unittest.main()
