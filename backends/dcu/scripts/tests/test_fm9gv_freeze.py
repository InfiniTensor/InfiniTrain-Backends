import contextlib
import importlib.util
import io
from pathlib import Path
import types
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "CPU Torch is required for freezing-contract checks")
class Fm9gvFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (
            Path(__file__).resolve().parents[1]
            / "fm9gv/prepare_fm9gv_multimodal_alignment.py"
        )
        spec = importlib.util.spec_from_file_location(
            "fm9gv_reference_freeze_test", source
        )
        cls.reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reference)

    def model(self):
        return types.SimpleNamespace(
            llm=torch.nn.Linear(2, 2),
            vpm=torch.nn.Linear(2, 2),
            resampler=torch.nn.Linear(2, 2),
        )

    def parse(self, *options):
        return self.reference.parse_arguments(
            [
                "--model-dir",
                "model",
                "--finetune-dir",
                "finetune",
                "--data-json",
                "data.json",
                "--output-bin",
                "sample.bin",
                "--reference-json",
                "metrics.json",
                *options,
            ]
        )

    def test_visual_and_llm_parameter_groups_share_contract(self):
        for visual in (False, True):
            for llm in (False, True):
                with self.subTest(visual=visual, llm=llm):
                    model = self.model()
                    self.reference.configure_trainable_parameters(model, visual, llm)
                    for module, expected in (
                        (model.vpm, visual),
                        (model.resampler, visual),
                        (model.llm, llm),
                    ):
                        self.assertTrue(
                            all(
                                parameter.requires_grad == expected
                                for parameter in module.parameters()
                            )
                        )

    def test_llm_only_backward_does_not_retain_frozen_vision(self):
        model = self.model()
        self.reference.configure_trainable_parameters(model, False, True)
        vision = model.resampler(model.vpm(torch.ones(1, 2)))
        self.assertFalse(vision.requires_grad)
        self.reference.retain_gradient_if_requested(vision, False, "visual embedding")
        model.llm(vision).square().sum().backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in model.llm.parameters())
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in model.vpm.parameters())
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in model.resampler.parameters())
        )
        self.assertIsNone(vision.grad)

    def test_requested_visual_gradient_is_real(self):
        model = self.model()
        self.reference.configure_trainable_parameters(model, True, False)
        vision = model.resampler(model.vpm(torch.ones(1, 2)))
        self.reference.retain_gradient_if_requested(vision, True, "visual embedding")
        model.llm(vision).sum().backward()
        gradient = self.reference.gradient_array(vision, "visual embedding")
        self.assertEqual(gradient.shape, (1, 2))
        self.assertTrue(bool(torch.isfinite(torch.from_numpy(gradient)).all()))
        self.assertTrue(
            all(
                parameter.grad is not None for parameter in model.resampler.parameters()
            )
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in model.llm.parameters())
        )

    def test_request_for_frozen_output_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            self.reference.retain_gradient_if_requested(
                torch.ones(1, 2), True, "visual embedding"
            )

    def test_missing_gradient_is_not_fabricated(self):
        with self.assertRaisesRegex(RuntimeError, "no gradient"):
            self.reference.gradient_array(torch.ones(1, 2), "visual embedding")

    def test_frozen_visual_configuration_needs_no_gradient_export(self):
        args = self.parse("--no-tune-vision", "--tune-llm")
        self.assertFalse(args.tune_vision)
        self.assertTrue(args.tune_llm)
        self.assertIsNone(args.reference_grad_bin)

    def test_frozen_visual_gradient_exports_are_rejected_before_loading(self):
        for options in (
            ("--reference-grad-bin", "visual.bin"),
            ("--vpm-output-bin", "vpm.bin", "--vpm-reference-grad-bin", "grad.bin"),
        ):
            with self.subTest(options=options), contextlib.redirect_stderr(
                io.StringIO()
            ):
                with self.assertRaises(SystemExit) as error:
                    self.parse("--no-tune-vision", "--tune-llm", *options)
                self.assertEqual(error.exception.code, 2)

    def test_no_trainable_group_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
            SystemExit
        ) as error:
            self.parse("--no-tune-vision", "--no-tune-llm")
        self.assertEqual(error.exception.code, 2)

    def test_input_only_export_allows_both_groups_frozen(self):
        args = self.parse("--no-tune-vision", "--no-tune-llm", "--vpm-input-only")
        self.assertTrue(args.vpm_input_only)


if __name__ == "__main__":
    unittest.main()
