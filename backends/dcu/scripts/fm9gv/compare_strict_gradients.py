#!/usr/bin/env python3
DESCRIPTION = """Fail-closed comparison of complete, first-backward parameter gradients.

Unlike trajectory diagnostics, this requires identical initial parameters and
checks every trainable element before clipping or any optimizer update. Files
are read in bounded chunks so full FM9G visual gradients need little host RAM.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def inventories(directory):
    root = Path(directory)
    paths = (
        [root / "manifest.json"]
        if (root / "manifest.json").is_file()
        else sorted(root.glob("rank*/manifest.json"))
    )
    if not paths:
        raise ValueError(f"no rank manifests: {directory}")
    results = {}
    for path in paths:
        manifest = json.loads(path.read_text())
        rank = manifest.get("rank")
        if not isinstance(rank, int) or rank in results:
            raise ValueError(f"invalid or duplicate rank in {path}")
        if (
            manifest.get("schema_version") != 1
            or manifest.get("stage") != "before_clip"
        ):
            raise ValueError(f"not a before-clip gradient snapshot: {path}")
        if manifest.get("optimizer_step") != 0:
            raise ValueError(f"snapshot was taken after an optimizer update: {path}")
        if manifest.get("loss_reduction") != "global_valid_token_mean":
            raise ValueError(f"loss reduction is not global_valid_token_mean: {path}")
        hashes = manifest.get("input_sha256", {})
        if set(hashes) != {"sample", "vpm"} or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
            for value in hashes.values()
        ):
            raise ValueError(f"missing or invalid sample/VPM SHA256 proof: {path}")
        entries = {}
        for entry in manifest.get("parameters", []):
            name = entry.get("name")
            shape = entry.get("shape")
            if not isinstance(name, str) or name in entries:
                raise ValueError(f"invalid or duplicate parameter in {path}: {name}")
            if not isinstance(shape, list) or any(
                not isinstance(dim, int) or dim <= 0 for dim in shape
            ):
                raise ValueError(f"invalid shape for {name}: {shape}")
            if not entry.get("initial_file") or not entry.get("gradient_file"):
                raise ValueError(
                    f"missing initial value or trainable gradient: {name} ({path})"
                )
            entries[name] = entry
        if not entries:
            raise ValueError(f"empty trainable inventory: {path}")
        results[rank] = (path.parent.resolve(), manifest, entries)
    sizes = {manifest.get("world_size") for _, manifest, _ in results.values()}
    if sizes != {len(results)} or set(results) != set(range(len(results))):
        raise ValueError(
            f"incomplete ranks/world_size in {directory}: {sorted(results)}, {sizes}"
        )
    return results


def array(directory, entry, field):
    path = (directory / entry[field]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"tensor path escapes snapshot: {path}")
    expected = math.prod(entry["shape"])
    if path.stat().st_size != expected * 4:
        raise ValueError(f"wrong FP32 tensor byte count: {path}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(expected,))


def exact_difference(actual, reference):
    maximum = 0.0
    for start in range(0, actual.size, 1 << 20):
        left = actual[start : start + (1 << 20)]
        right = reference[start : start + (1 << 20)]
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("non-finite tensor snapshot")
        if not np.array_equal(left, right):
            delta = left.astype(np.float64) - right
            maximum = max(maximum, float(np.max(np.abs(delta))))
    return maximum


def statistics(actual, reference, *, atol, rtol):
    totals = {
        "actual_squared_l2": 0.0,
        "reference_squared_l2": 0.0,
        "difference_squared_l2": 0.0,
        "dot": 0.0,
        "max_absolute_error": 0.0,
        "mismatched_elements": 0,
        "elements": int(actual.size),
    }
    for start in range(0, actual.size, 1 << 20):
        left = np.asarray(actual[start : start + (1 << 20)], dtype=np.float64)
        right = np.asarray(reference[start : start + (1 << 20)], dtype=np.float64)
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise ValueError("non-finite tensor snapshot")
        delta = left - right
        totals["actual_squared_l2"] += float(np.dot(left, left))
        totals["reference_squared_l2"] += float(np.dot(right, right))
        totals["difference_squared_l2"] += float(np.dot(delta, delta))
        totals["dot"] += float(np.dot(left, right))
        totals["max_absolute_error"] = max(
            totals["max_absolute_error"], float(np.max(np.abs(delta), initial=0))
        )
        totals["mismatched_elements"] += int(
            np.count_nonzero(np.abs(delta) > atol + rtol * np.abs(right))
        )
    return totals


def derived(stats):
    norm = math.sqrt(stats["reference_squared_l2"])
    difference = math.sqrt(stats["difference_squared_l2"])
    denominator = math.sqrt(stats["actual_squared_l2"]) * norm
    return {
        "relative_l2_error": difference / norm if norm else difference,
        "cosine_similarity": (
            max(-1.0, min(1.0, stats["dot"] / denominator))
            if denominator
            else (1.0 if difference == 0 else 0.0)
        ),
    }


def compare(
    actual_dir,
    reference_dir,
    *,
    atol=1e-5,
    rtol=1e-3,
    relative_l2=1e-3,
    min_cosine=0.999999,
    expected_world_size=None,
):
    actual = inventories(actual_dir)
    reference = inventories(reference_dir)
    if set(actual) != set(reference):
        raise ValueError("actual/reference rank inventories differ")
    if expected_world_size is not None and len(actual) != expected_world_size:
        raise ValueError(f"expected {expected_world_size} ranks, found {len(actual)}")
    if expected_world_size is not None:
        for inventory in (actual, reference):
            samples = set()
            counts = []
            for _, manifest, _ in inventory.values():
                if manifest.get("dtype") != "float32":
                    raise ValueError(
                        "strict FP32 comparison requires float32 snapshots"
                    )
                samples.add(manifest["input_sha256"]["sample"])
                count = manifest.get("local_valid_tokens")
                if type(count) is not int or count <= 0:
                    raise ValueError("missing or invalid local valid-token count")
                counts.append(count)
            if len(samples) != expected_world_size:
                raise ValueError("strict comparison requires distinct rank samples")
            if any(
                manifest.get("global_valid_tokens") != sum(counts)
                for _, manifest, _ in inventory.values()
            ):
                raise ValueError("invalid global valid-token count")
    failures = []
    rows = []
    aggregate = {
        key: 0
        for key in (
            "actual_squared_l2",
            "reference_squared_l2",
            "difference_squared_l2",
            "dot",
            "elements",
            "mismatched_elements",
        )
    }
    aggregate["max_absolute_error"] = 0.0
    initial_max = 0.0
    replica_max = 0.0
    for rank in sorted(actual):
        directory, manifest, entries = actual[rank]
        ref_directory, ref_manifest, ref_entries = reference[rank]
        if manifest.get("dtype") != ref_manifest.get("dtype"):
            raise ValueError(f"dtype mismatch at rank {rank}")
        if manifest["input_sha256"] != ref_manifest["input_sha256"]:
            raise ValueError(f"consumed sample/VPM input hashes differ at rank {rank}")
        for field in ("local_valid_tokens", "global_valid_tokens"):
            if field in manifest or field in ref_manifest:
                if manifest.get(field) != ref_manifest.get(field):
                    raise ValueError(
                        f"supervised-token count differs at rank {rank}: {field}"
                    )
        if set(entries) != set(ref_entries):
            raise ValueError(
                f"parameter coverage mismatch at rank {rank}: actual_only={sorted(set(entries)-set(ref_entries))}, reference_only={sorted(set(ref_entries)-set(entries))}"
            )
        for name, entry in entries.items():
            if entry["shape"] != ref_entries[name]["shape"]:
                raise ValueError(f"shape mismatch at rank {rank}: {name}")
        for side, inventory in (("actual", actual), ("reference", reference)):
            zero_entries = inventory[0][2]
            rank_entries = inventory[rank][2]
            if set(zero_entries) != set(rank_entries) or any(
                zero_entries[name]["shape"] != rank_entries[name]["shape"]
                for name in zero_entries
            ):
                raise ValueError(
                    f"{side} rank {rank} has a different parameter inventory"
                )

    for name in sorted(actual[0][2]):
        zero = {}
        for rank in sorted(actual):
            directory, _, entries = actual[rank]
            ref_directory, _, ref_entries = reference[rank]
            arrays = {
                side: {
                    field: array(folder, items[name], field)
                    for field in ("initial_file", "gradient_file")
                }
                for side, folder, items in (
                    ("actual", directory, entries),
                    ("reference", ref_directory, ref_entries),
                )
            }
            if not rank:
                zero = arrays
            entry = entries[name]
            initial = exact_difference(
                arrays["actual"]["initial_file"],
                arrays["reference"]["initial_file"],
            )
            initial_max = max(initial_max, initial)
            if initial:
                failures.append(
                    f"initial parameter is not identical: rank{rank}/{name}"
                )
            stats = statistics(
                arrays["actual"]["gradient_file"],
                arrays["reference"]["gradient_file"],
                atol=atol,
                rtol=rtol,
            )
            if stats["mismatched_elements"]:
                failures.append(
                    f"gradient exceeds elementwise tolerance: rank{rank}/{name}"
                )
            rows.append(
                {
                    "rank": rank,
                    "name": name,
                    "shape": entry["shape"],
                    **stats,
                    **derived(stats),
                }
            )
            for key, value in stats.items():
                if key == "max_absolute_error":
                    aggregate[key] = max(aggregate[key], value)
                else:
                    aggregate[key] += value
            if rank:
                for side in ("actual", "reference"):
                    for field in ("initial_file", "gradient_file"):
                        replica = exact_difference(
                            arrays[side][field], zero[side][field]
                        )
                        replica_max = max(replica_max, replica)
                        if replica:
                            failures.append(
                                f"{side} replicas differ: rank{rank}/{name}/{field}"
                            )
    rows.sort(key=lambda row: (row["rank"], row["name"]))
    global_stats = {**aggregate, **derived(aggregate)}
    if global_stats["relative_l2_error"] > relative_l2:
        failures.append("complete gradient relative L2 error exceeds threshold")
    if global_stats["cosine_similarity"] < min_cosine:
        failures.append("complete gradient cosine is below threshold")
    return {
        "validation": {
            "passed": not failures,
            "failures": failures,
            "gradient_atol": atol,
            "gradient_rtol": rtol,
            "maximum_relative_l2": relative_l2,
            "minimum_cosine": min_cosine,
            "initial_atol": 0,
            "replica_atol": 0,
            "optimizer_step": 0,
            "stage": "before_clip",
        },
        "world_size": len(actual),
        "parameters_per_rank": len(actual[0][2]),
        "input_sha256": {
            rank: actual[rank][1]["input_sha256"] for rank in sorted(actual)
        },
        "valid_tokens": {
            rank: {
                key: actual[rank][1].get(key)
                for key in ("local_valid_tokens", "global_valid_tokens")
            }
            for rank in sorted(actual)
        },
        "initial_max_absolute_error": initial_max,
        "replica_max_absolute_error": replica_max,
        "complete_gradient": global_stats,
        "parameters": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-world-size", type=int)
    parser.add_argument("--gradient-atol", type=float, default=1e-5)
    parser.add_argument("--gradient-rtol", type=float, default=1e-3)
    parser.add_argument("--maximum-relative-l2", type=float, default=1e-3)
    parser.add_argument("--minimum-cosine", type=float, default=0.999999)
    args = parser.parse_args()
    output = args.output_json.resolve()
    for directory in (args.actual, args.reference):
        if output.is_relative_to(directory.resolve()):
            parser.error("--output-json must be outside both snapshot directories")
    args.output_json.unlink(missing_ok=True)
    for value in (args.gradient_atol, args.gradient_rtol, args.maximum_relative_l2):
        if not math.isfinite(value) or value < 0:
            parser.error("tolerances must be finite and non-negative")
    if not math.isfinite(args.minimum_cosine) or not -1 <= args.minimum_cosine <= 1:
        parser.error("minimum-cosine must be finite and in [-1, 1]")
    try:
        result = compare(
            args.actual,
            args.reference,
            atol=args.gradient_atol,
            rtol=args.gradient_rtol,
            relative_l2=args.maximum_relative_l2,
            min_cosine=args.minimum_cosine,
            expected_world_size=args.expected_world_size,
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        result = {"validation": {"passed": False, "failures": [str(error)]}}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "parameters"},
            indent=2,
        )
    )
    raise SystemExit(0 if result["validation"]["passed"] else 1)


if __name__ == "__main__":
    main()
