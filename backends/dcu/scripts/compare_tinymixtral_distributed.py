import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import numpy as np
import torch
import torch.nn.functional as F
from compare_tinymixtral import (
    GlobalStepAdam,
    compare_tensor,
    expected_shapes,
    forward,
    inventory,
    read_snapshot,
)

EXPERT_NAME = re.compile(
    "(transformer\\.h\\.\\d+\\.mlp\\.experts\\.expert_)(\\d+)(\\.(?:c_fc|c_proj)\\.weight)"
)


def global_name(local_name, rank, mode, world_size):
    match = EXPERT_NAME.fullmatch(local_name)
    if match is None or mode == "ddp":
        return local_name
    local_expert = int(match[2])
    per_rank = 8 // world_size
    if local_expert < 0 or local_expert >= per_rank:
        raise ValueError(
            f"rank{rank}: EP local expert index must be 0..{per_rank-1}: {local_name}"
        )
    return f"{match[1]}{rank * per_rank + local_expert}{match[3]}"


def local_inventory_shapes(shapes, mode, world_size):
    if mode == "ddp":
        return shapes
    return {
        name: shape
        for (name, shape) in shapes.items()
        if (match := EXPERT_NAME.fullmatch(name)) is None
        or int(match[2]) < 8 // world_size
    }


def bit_identical(lhs, rhs):
    return lhs.shape == rhs.shape and torch.equal(
        lhs.contiguous().view(torch.int32), rhs.contiguous().view(torch.int32)
    )


def require_replicated_initial(name, lhs, rhs):
    if not bit_identical(lhs, rhs):
        raise ValueError(f"Initial replicas are not bit-identical: {name}")


def replicate_check(lhs, rhs, name, phase, step, args, rank):
    row = compare_tensor(lhs, rhs, name, phase, step, args)
    row["passed"] = bool(row["passed"] and bit_identical(lhs, rhs))
    row["bit_identical_required"] = True
    row["rank"] = f"rank0_vs_rank{rank}"
    if not row["passed"]:
        row["bit_mismatches"] = int(
            (
                lhs.contiguous().view(torch.int32) != rhs.contiguous().view(torch.int32)
            ).sum()
        )
    else:
        row["bit_mismatches"] = 0
    return row


def validate_tokens(inputs, path, vocab):
    if set(inputs) != {"x", "y"}:
        raise ValueError(f"{path}: input inventory must be x,y")
    x, y = (inputs["x"], inputs["y"])
    if x.ndim != 2 or x.shape != y.shape or x.numel() == 0:
        raise ValueError(
            f"{path}: x/y must be equal nonempty [batch, sequence] tensors"
        )
    for key, value in inputs.items():
        if not torch.isfinite(value).all() or not torch.equal(value, value.round()):
            raise ValueError(f"{path}: {key} has non-finite or non-integral token IDs")
        if value.min() < 0 or value.max() >= vocab:
            raise ValueError(f"{path}: {key} has out-of-range token IDs")
    return (x.long(), y.long())


def finite_float(tensor):
    value = float(tensor.detach())
    return value if math.isfinite(value) else None


def run(args):
    if not math.isfinite(args.adam_epsilon) or args.adam_epsilon <= 0:
        raise ValueError("Adam epsilon must be finite and positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    root = args.snapshot_dir.resolve()
    present_ranks = sorted((path.name for path in root.glob("rank*") if path.is_dir()))
    if present_ranks != [f"rank{i}" for i in range(args.world_size)]:
        raise ValueError(
            f"Expected {args.world_size} consecutive rank snapshot directories, got {present_ranks}"
        )
    shapes = expected_shapes(args)
    local_shapes = local_inventory_shapes(shapes, args.mode, args.world_size)
    initial_by_rank = [
        read_snapshot(root / f"rank{rank}" / "initial")
        for rank in range(args.world_size)
    ]
    merged_initial = {}
    mappings = []
    for rank, initial in enumerate(initial_by_rank):
        inventory(initial, local_shapes, f"rank{rank}/initial")
        mapping = {}
        for name, value in initial.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite initial parameter: rank{rank}/{name}")
            name_global = global_name(name, rank, args.mode, args.world_size)
            mapping[name] = name_global
            if name_global in merged_initial:
                require_replicated_initial(
                    name_global, merged_initial[name_global], value
                )
            else:
                merged_initial[name_global] = value
        mappings.append(mapping)
    inventory(merged_initial, shapes, "merged global initial")
    parameters = {
        name: tensor.clone().requires_grad_()
        for (name, tensor) in merged_initial.items()
    }
    optimizer = GlobalStepAdam(parameters, args.learning_rate, args.adam_epsilon)
    checks = []
    losses = []
    input_hashes = []
    for step in range(args.steps):
        step_dirs = [
            root / f"rank{rank}" / f"step{step}" for rank in range(args.world_size)
        ]
        rank_inputs = [
            validate_tokens(read_snapshot(path / "inputs"), path / "inputs", args.vocab)
            for path in step_dirs
        ]
        if any(x.shape != rank_inputs[0][0].shape for x, _ in rank_inputs):
            raise ValueError(
                "This reference requires equal local batch and sequence dimensions for DP mean normalization"
            )
        all_x = torch.cat([pair[0] for pair in rank_inputs], dim=0)
        all_y = torch.cat([pair[1] for pair in rank_inputs], dim=0)
        for rank, (x, y) in enumerate(rank_inputs):
            input_hashes.append(
                {
                    "step": step,
                    "rank": rank,
                    "x_sha256_int64": hashlib.sha256(
                        x.numpy().astype("<i8").tobytes()
                    ).hexdigest(),
                    "y_sha256_int64": hashlib.sha256(
                        y.numpy().astype("<i8").tobytes()
                    ).hexdigest(),
                    "shape": list(x.shape),
                }
            )
        for parameter in parameters.values():
            parameter.grad = None
        global_logits = forward(parameters, all_x, args)
        global_loss = F.cross_entropy(
            global_logits.reshape(-1, args.vocab), all_y.reshape(-1), reduction="mean"
        )
        global_loss.backward()
        reference_gradients = {
            name: (
                parameter.grad.detach().clone()
                if parameter.grad is not None
                else torch.zeros_like(parameter)
            )
            for (name, parameter) in parameters.items()
        }
        for name, parameter in parameters.items():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        actual_gradients_by_rank = []
        offset = 0
        for rank, path in enumerate(step_dirs):
            outputs = read_snapshot(path / "logits")
            if set(outputs) != {"logits", "loss"}:
                raise ValueError(f"{path}: output inventory must be logits,loss")
            local_x, local_y = rank_inputs[rank]
            local_logits = global_logits[offset : offset + local_x.shape[0]]
            offset += local_x.shape[0]
            local_loss = F.cross_entropy(
                local_logits.reshape(-1, args.vocab),
                local_y.reshape(-1),
                reduction="mean",
            )
            for name, expected in (("logits", local_logits), ("loss", local_loss)):
                actual = outputs[name].reshape(()) if name == "loss" else outputs[name]
                row = compare_tensor(actual, expected, name, "forward", step, args)
                row["rank"] = rank
                checks.append(row)
            losses.append(
                {
                    "step": step,
                    "rank": rank,
                    "actual_local_loss": finite_float(outputs["loss"]),
                    "reference_local_loss": finite_float(local_loss),
                    "reference_global_loss": finite_float(global_loss),
                }
            )
            actual_gradients = read_snapshot(path / "grads")
            inventory(
                actual_gradients,
                local_shapes,
                f"rank{rank}/step{step}/grads",
                allow_missing=True,
            )
            actual_gradients_by_rank.append(actual_gradients)
            for local_name, global_key in mappings[rank].items():
                reference = reference_gradients[global_key]
                actual = actual_gradients.get(local_name, torch.zeros_like(reference))
                row = compare_tensor(
                    actual, reference, global_key, "gradient", step, args
                )
                row.update(
                    rank=rank,
                    local_name=local_name,
                    actual_gradient_present=local_name in actual_gradients,
                )
                if local_name not in actual_gradients and torch.count_nonzero(
                    reference
                ):
                    row["passed"] = False
                    row["failure"] = "missing nonzero gradient"
                checks.append(row)
        for name, shape in local_shapes.items():
            if args.mode == "ep" and EXPERT_NAME.fullmatch(name):
                continue
            lhs = actual_gradients_by_rank[0].get(
                name, torch.zeros(shape, dtype=torch.float32)
            )
            for rank in range(1, args.world_size):
                rhs = actual_gradients_by_rank[rank].get(name, torch.zeros_like(lhs))
                checks.append(
                    replicate_check(
                        lhs, rhs, name, "replica_gradient", step, args, rank
                    )
                )
        optimizer.step(step + 1)
        updated_by_rank = [read_snapshot(path / "updated") for path in step_dirs]
        for rank, updated in enumerate(updated_by_rank):
            inventory(updated, local_shapes, f"rank{rank}/step{step}/updated")
            for local_name, global_key in mappings[rank].items():
                row = compare_tensor(
                    updated[local_name],
                    parameters[global_key],
                    global_key,
                    "updated",
                    step,
                    args,
                )
                row.update(rank=rank, local_name=local_name)
                checks.append(row)
        for name in local_shapes:
            if args.mode == "ep" and EXPERT_NAME.fullmatch(name):
                continue
            for rank in range(1, args.world_size):
                checks.append(
                    replicate_check(
                        updated_by_rank[0][name],
                        updated_by_rank[rank][name],
                        name,
                        "replica_updated",
                        step,
                        args,
                        rank,
                    )
                )
    return {
        "schema_version": 1,
        "passed": all((check["passed"] for check in checks)),
        "mode": args.mode,
        "reference": "independent CPU PyTorch full-batch FP32 graph; global-step Adam with DDP unused zero-grad semantics",
        "gradient_normalization": "global concatenated batch token mean; no fitted scaling",
        "expert_gradient_scaling_source": "InfiniTrain distributed_data_parallel.cc GradientScalingFactorForParameter: SUM / dense_DP; AVG * EDP / dense_DP",
        "snapshot_dir": str(root),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "world_size": args.world_size,
        "dense_dp_size": args.world_size,
        "expert_parallel_size": args.world_size if args.mode == "ep" else 1,
        "expert_data_parallel_size": 1 if args.mode == "ep" else args.world_size,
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
        "global_parameter_tensors": len(parameters),
        "local_parameter_tensors": len(local_shapes),
        "atol": args.atol,
        "rtol": args.rtol,
        "checks": len(checks),
        "failed_checks": sum((not check["passed"] for check in checks)),
        "input_sha256": input_hashes,
        "losses": losses,
        "results": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir", type=Path)
    parser.add_argument("--mode", required=True, choices=("ddp", "ep"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--ffn", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--atol", type=float, default=2e-05)
    parser.add_argument("--rtol", type=float, default=0.002)
    parser.add_argument("--adam-epsilon", type=float, default=1.0e-6)
    args = parser.parse_args()
    if (
        min(args.steps, args.layers, args.hidden, args.ffn, args.vocab, args.threads)
        <= 0
    ):
        parser.error("steps, model dimensions and threads must be positive")
    if args.hidden % 8:
        parser.error("hidden must be divisible by 8")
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
            "mode": args.mode,
            "error": f"{type(error).__name__}: {error}",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for (key, value) in report.items() if key != "results"},
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
