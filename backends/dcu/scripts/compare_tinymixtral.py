import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F


def read_snapshot(directory):
    directory = Path(directory).resolve()
    manifest = directory / "manifest.tsv"
    values = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"{manifest}:{number}: expected three TSV columns")
        name, shape_field, filename = fields
        if not name or name in values:
            raise ValueError(f"{manifest}:{number}: empty or duplicate key {name!r}")
        shape = tuple((int(part) for part in shape_field.split(",") if part))
        if any((dimension < 0 for dimension in shape)):
            raise ValueError(f"{manifest}:{number}: negative tensor dimension")
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"{manifest}:{number}: tensor file escapes snapshot")
        array = np.fromfile(path, dtype="<f4")
        count = math.prod(shape)
        if array.size != count or path.stat().st_size != count * 4:
            raise ValueError(
                f"{path}: expected {count} FP32 elements, found {array.size}"
            )
        values[name] = torch.from_numpy(array.copy().reshape(shape))
    return values


def expected_shapes(args):
    shapes = {
        "transformer.wte.weight": (args.vocab, args.hidden),
        "transformer.ln_f.weight": (args.hidden,),
        "lm_head.weight": (args.vocab, args.hidden),
    }
    head_dim = args.hidden // 4
    for layer in range(args.layers):
        prefix = f"transformer.h.{layer}"
        shapes.update(
            {
                prefix + ".ln_1.weight": (args.hidden,),
                prefix + ".ln_2.weight": (args.hidden,),
                prefix
                + ".attn.c_attn.weight": (args.hidden + 2 * head_dim, args.hidden),
                prefix + ".attn.c_proj.weight": (args.hidden, args.hidden),
                prefix + ".mlp.router.weight": (8, args.hidden),
            }
        )
        for expert in range(8):
            ep = prefix + f".mlp.experts.expert_{expert}"
            shapes[ep + ".c_fc.weight"] = (2 * args.ffn, args.hidden)
            shapes[ep + ".c_proj.weight"] = (args.hidden, args.ffn)
    return shapes


def inventory(actual, shapes, label, allow_missing=False):
    unexpected = sorted(set(actual) - set(shapes))
    missing = sorted(set(shapes) - set(actual)) if not allow_missing else []
    wrong_shapes = [
        f"{key}: {tuple(value.shape)} != {shapes[key]}"
        for (key, value) in actual.items()
        if key in shapes and tuple(value.shape) != shapes[key]
    ]
    if unexpected or missing or wrong_shapes:
        raise ValueError(
            f"{label}: parameter inventory mismatch: unexpected={unexpected}; missing={missing}; shape_mismatch={wrong_shapes}"
        )


def rms_norm(hidden, weight):
    return (
        hidden
        * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + 1e-05)
        * weight
    )


def rotary_adjacent(value, cos, sin):
    even, odd = (value[..., 0::2], value[..., 1::2])
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


def forward(parameters, input_ids, args):
    batch, length = input_ids.shape
    width = args.hidden
    head_dim = width // 4
    positions = torch.arange(length, dtype=torch.float32)
    inverse_frequencies = 1.0 / torch.pow(
        torch.tensor(1000000.0, dtype=torch.float32),
        torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim,
    )
    angles = positions[:, None] * inverse_frequencies[None, :]
    cos = angles.cos()[None, :, None, :]
    sin = angles.sin()[None, :, None, :]
    causal = torch.ones(length, length, dtype=torch.bool).triu(1)
    hidden = F.embedding(input_ids, parameters["transformer.wte.weight"])
    for layer in range(args.layers):
        prefix = f"transformer.h.{layer}"
        normalized = rms_norm(hidden, parameters[prefix + ".ln_1.weight"])
        qkv = F.linear(normalized, parameters[prefix + ".attn.c_attn.weight"])
        q, k, v = qkv.split((width, head_dim, head_dim), dim=-1)
        q = rotary_adjacent(q.reshape(batch, length, 4, head_dim), cos, sin)
        k = rotary_adjacent(k.reshape(batch, length, 1, head_dim), cos, sin)
        v = v.reshape(batch, length, 1, head_dim)
        q = q.transpose(1, 2)
        k = k.repeat_interleave(4, dim=2).transpose(1, 2)
        v = v.repeat_interleave(4, dim=2).transpose(1, 2)
        attention = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(head_dim))
        attention = attention.masked_fill(causal, torch.finfo(torch.float32).min)
        context = (
            (attention.softmax(dim=-1) @ v)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, length, width)
        )
        hidden = hidden + F.linear(context, parameters[prefix + ".attn.c_proj.weight"])
        normalized = rms_norm(hidden, parameters[prefix + ".ln_2.weight"])
        tokens = normalized.reshape(-1, width)
        router_logits = F.linear(tokens, parameters[prefix + ".mlp.router.weight"])
        expert_ids = torch.argsort(router_logits, dim=-1, descending=True, stable=True)[
            :, :2
        ]
        probabilities = router_logits.gather(1, expert_ids).softmax(dim=-1)
        combined = torch.zeros_like(tokens)
        for expert in range(8):
            token_indices, selected_slots = torch.where(expert_ids == expert)
            if token_indices.numel() == 0:
                continue
            expert_prefix = prefix + f".mlp.experts.expert_{expert}"
            packed = F.linear(
                tokens[token_indices], parameters[expert_prefix + ".c_fc.weight"]
            )
            gate, up = packed.chunk(2, dim=-1)
            expert_output = F.linear(
                F.silu(gate) * up, parameters[expert_prefix + ".c_proj.weight"]
            )
            weighted_output = (
                expert_output * probabilities[token_indices, selected_slots, None]
            )
            combined = combined.index_add(0, token_indices, weighted_output)
        hidden = hidden + combined.reshape(batch, length, width)
    return F.linear(
        rms_norm(hidden, parameters["transformer.ln_f.weight"]),
        parameters["lm_head.weight"],
    )


class GlobalStepAdam:

    def __init__(self, parameters, learning_rate, epsilon=1.0e-6):
        self.parameters = parameters
        self.learning_rate = float(np.float32(learning_rate))
        self.beta1 = float(np.float32(0.9))
        self.beta2 = float(np.float32(0.999))
        self.eps = float(np.float32(epsilon))
        self.m = {name: torch.zeros_like(value) for (name, value) in parameters.items()}
        self.v = {name: torch.zeros_like(value) for (name, value) in parameters.items()}

    def step(self, global_step):
        correction_m = float(np.float32(1.0 - math.pow(self.beta1, global_step)))
        correction_v = float(np.float32(1.0 - math.pow(self.beta2, global_step)))
        with torch.no_grad():
            for name, value in self.parameters.items():
                gradient = value.grad
                if gradient is None:
                    continue
                self.m[name].mul_(self.beta1).add_(gradient * (1.0 - self.beta1))
                self.v[name].mul_(self.beta2).add_(
                    gradient * (1.0 - self.beta2) * gradient
                )
                m_hat = self.m[name] / correction_m
                v_hat = self.v[name] / correction_v
                update = (
                    self.learning_rate
                    * m_hat
                    * torch.reciprocal(torch.sqrt(v_hat) + self.eps)
                )
                value.sub_(update)


def compare_tensor(actual, expected, name, phase, step, args):
    actual = actual.detach().cpu()
    expected = expected.detach().cpu()
    if actual.shape != expected.shape:
        raise ValueError(
            f"{phase}/{name}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
        )
    finite_actual = torch.isfinite(actual)
    finite_expected = torch.isfinite(expected)
    nonfinite_actual = int((~finite_actual).sum())
    nonfinite_expected = int((~finite_expected).sum())
    row = {
        "name": name,
        "phase": phase,
        "step": step,
        "shape": list(actual.shape),
        "elements": actual.numel(),
        "nonfinite_actual": nonfinite_actual,
        "nonfinite_reference": nonfinite_expected,
    }
    if nonfinite_actual or nonfinite_expected:
        row.update(
            passed=False,
            max_abs_error=None,
            max_relative_error=None,
            violations=actual.numel(),
        )
        return row
    delta = (actual.double() - expected.double()).abs()
    allowed = args.atol + args.rtol * expected.double().abs()
    relative = delta / expected.double().abs().clamp_min(1e-30)
    violations = int((delta > allowed).sum())
    row.update(
        passed=violations == 0,
        max_abs_error=float(delta.max()) if delta.numel() else 0.0,
        max_relative_error=float(relative.max()) if relative.numel() else 0.0,
        violations=violations,
    )
    return row


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    root = args.snapshot_dir.resolve()
    rank_root = (
        root
        if (root / "initial" / "manifest.tsv").is_file()
        else root / f"rank{args.rank}"
    )
    initial = read_snapshot(rank_root / "initial")
    shapes = expected_shapes(args)
    inventory(initial, shapes, "initial")
    for name, value in initial.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite initial parameter: {name}")
    parameters = {
        name: tensor.clone().requires_grad_() for (name, tensor) in initial.items()
    }
    optimizer = (
        GlobalStepAdam(parameters, args.learning_rate, args.adam_epsilon)
        if args.reference_mode == "trajectory"
        else None
    )
    checks = []
    losses = []
    for step in range(args.steps):
        step_root = rank_root / f"step{step}"
        inputs = read_snapshot(step_root / "inputs")
        if set(inputs) != {"x", "y"}:
            raise ValueError(f"{step_root}: input keys must be x,y")
        x, y = (inputs["x"], inputs["y"])
        if x.ndim != 2 or x.shape != y.shape:
            raise ValueError(
                f"{step_root}: x and y must have equal [batch, sequence] shape"
            )
        for label, tensor in (("x", x), ("y", y)):
            if not torch.isfinite(tensor).all() or not torch.equal(
                tensor, tensor.round()
            ):
                raise ValueError(
                    f"{step_root}: {label} must contain finite integral token IDs"
                )
            if tensor.numel() == 0 or tensor.min() < 0 or tensor.max() >= args.vocab:
                raise ValueError(
                    f"{step_root}: {label} token IDs out of vocabulary range"
                )
        for parameter in parameters.values():
            parameter.grad = None
        logits = forward(parameters, x.long(), args)
        loss = F.cross_entropy(
            logits.reshape(-1, args.vocab), y.long().reshape(-1), reduction="mean"
        )
        outputs = read_snapshot(step_root / "logits")
        if set(outputs) != {"logits", "loss"}:
            raise ValueError(
                f"{step_root}: logits snapshot must contain logits and loss"
            )
        checks.append(
            compare_tensor(outputs["logits"], logits, "logits", "forward", step, args)
        )
        checks.append(
            compare_tensor(
                outputs["loss"].reshape(()), loss, "loss", "forward", step, args
            )
        )
        actual_loss = float(outputs["loss"])
        reference_loss = float(loss.detach())
        losses.append(
            {
                "step": step,
                "actual": actual_loss if math.isfinite(actual_loss) else None,
                "reference": reference_loss if math.isfinite(reference_loss) else None,
            }
        )
        loss.backward()
        actual_gradients = read_snapshot(step_root / "grads")
        inventory(actual_gradients, shapes, f"step{step}/grads", allow_missing=True)
        for name, parameter in parameters.items():
            actual = actual_gradients.get(name, torch.zeros_like(parameter))
            expected = (
                parameter.grad
                if parameter.grad is not None
                else torch.zeros_like(parameter)
            )
            check = compare_tensor(actual, expected, name, "gradient", step, args)
            check["actual_gradient_present"] = name in actual_gradients
            check["reference_gradient_present"] = parameter.grad is not None
            if check["actual_gradient_present"] != check["reference_gradient_present"]:
                check["passed"] = False
                check["failure"] = "gradient presence mismatch"
            checks.append(check)
        if args.reference_mode == "matched-state":
            actual_updated = read_snapshot(step_root / "updated")
            inventory(actual_updated, shapes, f"step{step}/updated")
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(actual_updated[name])
            continue
        optimizer.step(step + 1)
        updated = read_snapshot(step_root / "updated")
        inventory(updated, shapes, f"step{step}/updated")
        for name, parameter in parameters.items():
            checks.append(
                compare_tensor(updated[name], parameter, name, "updated", step, args)
            )
    passed = all((check["passed"] for check in checks))
    return {
        "schema_version": 1,
        "passed": passed,
        "reference": "independent CPU PyTorch FP32 TinyMixtral graph",
        "reference_mode": args.reference_mode,
        "optimizer_compared": args.reference_mode == "trajectory",
        "matched_state_note": "matched-state compares forward and every gradient at the exact exported DCU weights; optimizer replay is a separate validation",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "snapshot_dir": str(rank_root),
        "initial_manifest_sha256": hashlib.sha256(
            (rank_root / "initial" / "manifest.tsv").read_bytes()
        ).hexdigest(),
        "configuration": {
            "layers": args.layers,
            "hidden": args.hidden,
            "ffn": args.ffn,
            "vocab": args.vocab,
            "q_heads": 4,
            "kv_heads": 1,
            "experts": 8,
            "topk": 2,
            "rope_theta": 1000000.0,
            "rotary_interleaved": True,
            "norm_eps": 1e-05,
            "learning_rate": args.learning_rate,
            "adam_epsilon": args.adam_epsilon,
            "steps": args.steps,
            "loss": "mean cross entropy; no router auxiliary loss",
        },
        "atol": args.atol,
        "rtol": args.rtol,
        "parameter_tensors": len(parameters),
        "checks": len(checks),
        "failed_checks": sum((not check["passed"] for check in checks)),
        "losses": losses,
        "results": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reference-mode",
        choices=("trajectory", "matched-state"),
        default="trajectory",
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--ffn", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--adam-epsilon", type=float, default=1.0e-6)
    parser.add_argument("--atol", type=float, default=2e-05)
    parser.add_argument("--rtol", type=float, default=0.002)
    args = parser.parse_args()
    if (
        min(args.steps, args.layers, args.hidden, args.ffn, args.vocab, args.threads)
        <= 0
    ):
        parser.error("steps, model dimensions and threads must be positive")
    if args.hidden % 8:
        parser.error(
            "hidden must be divisible by 8 for four heads with even RoPE head dimension"
        )
    if not math.isfinite(args.adam_epsilon) or args.adam_epsilon <= 0:
        parser.error("Adam epsilon must be finite and positive")
    if args.rank < 0:
        parser.error("rank must be non-negative")
    if not all(
        (
            math.isfinite(value) and value >= 0
            for value in (args.atol, args.rtol, args.learning_rate)
        )
    ):
        parser.error("tolerances and learning rate must be finite and non-negative")
    try:
        report = run(args)
    except Exception as error:
        report = {
            "schema_version": 1,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary = {key: value for (key, value) in report.items() if key != "results"}
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
