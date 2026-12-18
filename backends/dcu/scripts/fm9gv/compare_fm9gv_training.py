#!/usr/bin/env python3

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def load_array(path):
    values = np.fromfile(path, dtype=np.float32).astype(np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"empty or non-finite tensor snapshot: {path}")
    return values


def cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator:
        return float(np.dot(left, right) / denominator)
    return 1.0 if np.array_equal(left, right) else 0.0


def relative_error(actual, reference):
    denominator = np.linalg.norm(reference)
    return (
        float(np.linalg.norm(actual - reference) / denominator)
        if denominator
        else float(np.linalg.norm(actual - reference))
    )


def paired_paths(parser, args, left_name, right_name):
    left = getattr(args, left_name)
    right = getattr(args, right_name)
    if bool(left) != bool(right):
        parser.error(
            f"--{left_name.replace('_', '-')} and --{right_name.replace('_', '-')} must be used together"
        )
    return left, right


def verify_replicas(name, metrics):
    if metrics.get("rank_consistency_verified") is not True:
        raise ValueError(
            f"{name} did not verify its complete final parameter/gradient replicas"
        )
    for key in (
        "rank_max_parameter_difference",
        "rank_max_gradient_difference",
    ):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value != 0:
            raise ValueError(f"{name} replicas are not identical: {key}={value}")


def rank_paths(args, rank):
    actual, reference = args.infinitrain_json, args.pytorch_json
    if rank:
        actual = actual.with_name(f"{actual.name}.rank{rank}")
        reference = reference.with_name(
            f"{reference.stem}.rank{rank}{reference.suffix}"
        )
    sample = (
        Path(args.sample_bin.replace("{rank}", str(rank))) if args.sample_bin else None
    )
    return actual, reference, sample


def sample_proof(path, metrics):
    header = struct.Struct("<8sqqqq")
    with path.open("rb") as stream:
        magic, batch, seq, visual, hidden = header.unpack(stream.read(header.size))
        if (
            magic != b"FM9MM001"
            or batch != 1
            or min(seq, visual, hidden) <= 0
            or seq != metrics["sequence_length"]
            or visual != metrics["visual_tokens"]
            or hidden != metrics["hidden_size"]
            or path.stat().st_size != header.size + 16 * seq + visual * (8 + 4 * hidden)
        ):
            raise ValueError(f"invalid sample shape or byte count: {path}")
        tokens, labels = stream.read(seq * 8), stream.read(seq * 8)
        positions = np.frombuffer(stream.read(visual * 8), dtype="<i8")
        if (
            np.any(positions < 0)
            or np.any(positions >= seq)
            or np.unique(positions).size != visual
        ):
            raise ValueError(f"invalid visual token positions: {path}")
    valid = int(np.count_nonzero(np.frombuffer(labels, dtype="<i8") != -100))
    if valid != metrics["valid_labels"]:
        raise ValueError(f"sample label count mismatch: {path}")
    proof = {
        "input_ids_sha256": hashlib.sha256(tokens).hexdigest(),
        "labels_sha256": hashlib.sha256(labels).hexdigest(),
    }
    supplied = any(key in metrics for key in proof)
    if supplied and not all(metrics.get(k) == v for k, v in proof.items()):
        raise ValueError(f"sample token or label digest mismatch: {path}")
    return {**proof, "export_hashes_verified": supplied}


def validate_steps(name, metrics, losses):
    if (
        losses.ndim != 1
        or losses.size == 0
        or not np.all(np.isfinite(losses))
        or np.any(losses < 0)
    ):
        raise ValueError(f"{name} losses must be a non-empty finite nonnegative vector")
    if metrics.get("iterations", losses.size) != losses.size:
        raise ValueError(f"{name} declared iteration count differs from its losses")
    timing = "elapsed_ms_per_step" if "elapsed_ms_per_step" in metrics else "elapsed_ms"
    keys = ["grad_norms", "clip_scales", "local_losses"]
    if isinstance(metrics.get(timing), list):
        keys.append(timing)
    for key in keys:
        if key in metrics:
            values = np.asarray(metrics[key], dtype=np.float64)
            if (
                values.shape != losses.shape
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(
                    f"{name} {key} must match the finite nonnegative loss vector"
                )
    if not np.isfinite(metrics["mean_elapsed_ms"]) or metrics["mean_elapsed_ms"] <= 0:
        raise ValueError(f"{name} mean_elapsed_ms must be finite and positive")


def audit_ranks(args, infini, torch, configuration_keys):
    world = infini["world_size"]
    total = infini["global_valid_tokens"]
    if type(total) is not int or total <= 0:
        raise ValueError("invalid global valid-token count")
    rows = []
    weighted = np.zeros(len(infini["losses"]), dtype=np.float64)
    for rank in range(world):
        actual_path, reference_path, sample_path = rank_paths(args, rank)
        actual = json.loads(actual_path.read_text(encoding="utf-8")) if rank else infini
        reference = (
            json.loads(reference_path.read_text(encoding="utf-8")) if rank else torch
        )
        for side, metrics, root in (
            ("InfiniTrain", actual, infini),
            ("PyTorch", reference, torch),
        ):
            if (
                metrics["rank"] != rank
                or metrics["world_size"] != world
                or metrics["iterations"] != len(root["losses"])
                or metrics["loss_reduction"] != "global_valid_token_mean"
                or any(metrics.get(k) != root.get(k) for k in configuration_keys)
            ):
                raise ValueError(f"{side} rank {rank} training configuration mismatch")
            if world > 1:
                verify_replicas(f"{side} rank {rank}", metrics)
            if metrics["losses"] != root["losses"]:
                raise ValueError(f"{side} rank {rank} global losses differ from rank 0")
            if rank:
                validate_steps(
                    f"{side} rank {rank}", metrics, np.asarray(metrics["losses"])
                )
        local = actual["local_valid_tokens"]
        if (
            type(local) is not int
            or local <= 0
            or actual["global_valid_tokens"] != total
            or reference["global_valid_labels"] != total
            or reference["valid_labels"] != local
        ):
            raise ValueError(f"rank {rank} valid-token count mismatch")
        weighted += np.asarray(actual["local_losses"], dtype=np.float64) * local
        if (
            actual["device_index"] != rank
            or reference["sample_index"] != torch["sample_index"] + rank
        ):
            raise ValueError(f"rank {rank} device or sample mapping mismatch")
        row = {
            "rank": rank,
            "logical_device": actual["device_index"],
            "sample_index": reference["sample_index"],
            "valid_labels": local,
        }
        if sample_path:
            row.update(sample_proof(sample_path, reference))
        rows.append(row)
    if sum(row["valid_labels"] for row in rows) != total:
        raise ValueError("global valid-token count differs from sum over ranks")
    weighted /= total
    if not np.allclose(weighted, infini["losses"], rtol=1e-6, atol=1e-7):
        raise ValueError("global loss differs from token-weighted local losses")
    return {
        "global_valid_labels": total,
        "max_reduction_error": float(np.max(np.abs(weighted - infini["losses"]))),
        "ranks": rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare matched FM9G4B-V multi-step training runs."
    )
    parser.add_argument("--infinitrain-json", type=Path, required=True)
    parser.add_argument("--pytorch-json", type=Path, required=True)
    parser.add_argument("--infinitrain-initial", type=Path)
    parser.add_argument("--pytorch-initial", type=Path)
    parser.add_argument("--infinitrain-final", type=Path)
    parser.add_argument("--pytorch-final", type=Path)
    parser.add_argument("--infinitrain-grad", type=Path)
    parser.add_argument("--pytorch-grad", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--expected-steps", type=int)
    parser.add_argument("--expected-world-size", type=int)
    parser.add_argument("--require-update", action="store_true")
    parser.add_argument(
        "--sample-bin", help="exported sample path, with {rank} for multiple ranks"
    )
    parser.add_argument("--loss-atol", type=float, default=0.05)
    parser.add_argument("--initial-atol", type=float, default=0.0)
    args = parser.parse_args()
    if args.expected_world_size is not None and args.expected_world_size <= 0:
        parser.error("--expected-world-size must be positive")
    if args.sample_bin and not args.expected_world_size:
        parser.error("--sample-bin requires --expected-world-size")
    if (
        args.sample_bin
        and args.expected_world_size > 1
        and "{rank}" not in args.sample_bin
    ):
        parser.error("distributed sample path must contain {rank}")
    if args.output_json:
        inputs = [
            getattr(args, name)
            for name in (
                "infinitrain_json",
                "pytorch_json",
                "infinitrain_initial",
                "pytorch_initial",
                "infinitrain_final",
                "pytorch_final",
                "infinitrain_grad",
                "pytorch_grad",
            )
        ]
        for rank in range(args.expected_world_size or 1):
            inputs.extend(rank_paths(args, rank))
        if args.output_json.resolve() in {
            path.resolve() for path in inputs if path is not None
        }:
            parser.error("--output-json must differ from every input file")
        args.output_json.unlink(missing_ok=True)
    if args.loss_atol < 0 or not np.isfinite(args.loss_atol):
        parser.error("--loss-atol must be finite and non-negative")
    if args.initial_atol < 0 or not np.isfinite(args.initial_atol):
        parser.error("--initial-atol must be finite and non-negative")
    if args.expected_steps is not None and args.expected_steps <= 0:
        parser.error("--expected-steps must be positive")
    initial_paths = paired_paths(parser, args, "infinitrain_initial", "pytorch_initial")
    final_paths = paired_paths(parser, args, "infinitrain_final", "pytorch_final")
    grad_paths = paired_paths(parser, args, "infinitrain_grad", "pytorch_grad")
    if args.require_update and not initial_paths[0]:
        parser.error("--require-update requires parameter snapshots")
    if bool(initial_paths[0]) != bool(final_paths[0]):
        parser.error("initial and final parameter snapshots must be supplied together")

    infini = json.loads(args.infinitrain_json.read_text(encoding="utf-8"))
    torch = json.loads(args.pytorch_json.read_text(encoding="utf-8"))
    infini_world = infini.get("world_size", 1)
    torch_world = torch.get("world_size", 1)
    if any(
        not isinstance(world, int) or isinstance(world, bool) or world <= 0
        for world in (infini_world, torch_world)
    ):
        raise ValueError("world_size must be a positive integer")
    if infini_world != torch_world:
        raise ValueError(
            f"training world_size mismatch: {infini_world} vs {torch_world}"
        )
    if (
        args.expected_world_size is not None
        and infini_world != args.expected_world_size
    ):
        raise ValueError(
            f"expected {args.expected_world_size} ranks, found {infini_world}"
        )
    if infini_world > 1:
        verify_replicas("InfiniTrain", infini)
        verify_replicas("PyTorch", torch)
    infini_losses = np.asarray(infini["losses"], dtype=np.float64)
    torch_losses = np.asarray(torch["losses"], dtype=np.float64)
    for name, metrics, losses in (
        ("InfiniTrain", infini, infini_losses),
        ("PyTorch", torch, torch_losses),
    ):
        validate_steps(name, metrics, losses)
        if args.expected_steps is not None and losses.size != args.expected_steps:
            raise ValueError(
                f"{name} completed {losses.size} steps; expected {args.expected_steps}"
            )
    configuration_keys = (
        "dtype",
        "warmup_iterations",
        "learning_rate",
        "adam_beta2",
        "weight_decay",
        "max_grad_norm",
        "fp32_master_weights",
        "tune_vision",
        "tune_llm",
        "trainable_parameters",
    )
    for key in configuration_keys:
        if key in infini and key in torch and infini[key] != torch[key]:
            raise ValueError(
                f"training configuration mismatch for {key}: {infini[key]} vs {torch[key]}"
            )
    if infini_losses.shape != torch_losses.shape:
        raise RuntimeError(
            f"loss shape mismatch: {infini_losses.shape} vs {torch_losses.shape}"
        )
    loss_error = np.abs(infini_losses - torch_losses)
    failures = []
    if np.max(loss_error) > args.loss_atol:
        failures.append("loss absolute error exceeds tolerance")
    result = {
        "steps": int(infini_losses.size),
        "world_size": infini_world,
        "rank_consistency": {
            name: {
                key: metrics.get(key)
                for key in (
                    "rank_consistency_verified",
                    "rank_max_parameter_difference",
                    "rank_max_gradient_difference",
                )
            }
            for name, metrics in (("infinitrain", infini), ("pytorch", torch))
        },
        "loss": {
            "infinitrain": infini_losses.tolist(),
            "pytorch": torch_losses.tolist(),
            "absolute_error": loss_error.tolist(),
            "max_absolute_error": float(loss_error.max()),
            "mean_absolute_error": float(loss_error.mean()),
        },
        "performance": {
            "infinitrain_mean_ms": float(infini["mean_elapsed_ms"]),
            "pytorch_mean_ms": float(torch["mean_elapsed_ms"]),
            "infinitrain_over_pytorch": float(
                infini["mean_elapsed_ms"] / torch["mean_elapsed_ms"]
            ),
        },
        "memory": {
            "infinitrain_peak_used_mb": float(infini["peak_used_mb"]),
            "pytorch_peak_allocated_mb": float(torch["peak_allocated_mb"]),
            "used_over_allocated": float(
                infini["peak_used_mb"] / torch["peak_allocated_mb"]
            ),
            "infinitrain_peak_reserved_mb": float(infini["peak_reserved_mb"]),
            "pytorch_peak_reserved_mb": float(torch["peak_reserved_mb"]),
            "reserved_ratio": float(
                infini["peak_reserved_mb"] / torch["peak_reserved_mb"]
            ),
        },
    }

    if args.expected_world_size is not None:
        result["rank_audit"] = audit_ranks(args, infini, torch, configuration_keys)

    if initial_paths[0]:
        infini_initial, torch_initial = map(load_array, initial_paths)
        infini_final, torch_final = map(load_array, final_paths)
        if not (
            infini_initial.shape
            == torch_initial.shape
            == infini_final.shape
            == torch_final.shape
        ):
            raise RuntimeError("parameter snapshot shape mismatch")
        infini_delta = infini_final - infini_initial
        torch_delta = torch_final - torch_initial
        result["parameter_update"] = {
            "elements": int(infini_delta.size),
            "initial_max_absolute_error": float(
                np.max(np.abs(infini_initial - torch_initial))
            ),
            "infinitrain_l2": float(np.linalg.norm(infini_delta)),
            "pytorch_l2": float(np.linalg.norm(torch_delta)),
            "cosine_similarity": cosine(infini_delta, torch_delta),
            "relative_error": relative_error(infini_delta, torch_delta),
        }
        if result["parameter_update"]["initial_max_absolute_error"] > args.initial_atol:
            failures.append("initial parameter snapshots differ")
        if args.require_update:
            for side in ("infinitrain", "pytorch"):
                if result["parameter_update"][f"{side}_l2"] <= 0:
                    failures.append(f"{side} parameter snapshot did not change")

    if grad_paths[0]:
        infini_grad, torch_grad = map(load_array, grad_paths)
        if infini_grad.shape != torch_grad.shape:
            raise RuntimeError("gradient snapshot shape mismatch")
        result["gradient"] = {
            "elements": int(infini_grad.size),
            "infinitrain_l2": float(np.linalg.norm(infini_grad)),
            "pytorch_l2": float(np.linalg.norm(torch_grad)),
            "cosine_similarity": cosine(infini_grad, torch_grad),
            "relative_error": relative_error(infini_grad, torch_grad),
            "sign_agreement": float(
                np.mean(np.signbit(infini_grad) == np.signbit(torch_grad))
            ),
        }

    result["validation"] = {
        "passed": not failures,
        "loss_atol": args.loss_atol,
        "initial_atol": args.initial_atol,
        "failures": failures,
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(rendered, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
