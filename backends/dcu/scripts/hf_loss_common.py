import argparse
import json
import math
from pathlib import Path
import re
import struct

FORMATS = {"gpt2": (20240520, "H", 1024), "llama": (20240801, "I", 8192)}
FIRST_STEP = re.compile(r"\bstep\s+1/[1-9]\d*\s*\|\s*train loss\b([^|]*)")


def read_dcu_loss(path):
    value = None
    with path.open(encoding="utf-8") as log:
        for line in log:
            for match in FIRST_STEP.finditer(line):
                if value is not None:
                    raise ValueError(f"multiple first-step training losses in {path}")
                value = float(match.group(1))
    if value is None:
        raise ValueError(f"missing first-step training loss in {path}")
    return value


def first_batch(path, sequence_length, model_type):
    magic, fmt, limit = FORMATS[model_type]
    if not 1 <= sequence_length <= limit:
        raise ValueError(f"sequence length must be between 1 and {limit}")
    with path.open("rb") as stream:
        header = stream.read(1024)
        if len(header) != 1024:
            raise ValueError(f"truncated token header: {path}")
        identifier, _version, count = struct.unpack_from("<iii", header)
        if identifier != magic:
            raise ValueError(f"unexpected token data magic: {identifier}")
        if count < 2 * sequence_length:
            raise ValueError("the data file needs at least two packed sequences")
        if path.stat().st_size < 1024 + count * struct.calcsize("<" + fmt):
            raise ValueError(f"truncated token payload: {path}")
        batch = struct.Struct(f"<{sequence_length + 1}{fmt}")
        raw = stream.read(batch.size)
        if len(raw) != batch.size:
            raise ValueError(f"incomplete first batch: {path}")
    tokens = batch.unpack(raw)
    return tokens[:-1], tokens[1:]


def reference_loss(model_dir, model_type, inputs, targets):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if model.config.model_type != model_type:
        raise ValueError(
            f"expected {model_type} weights, got {model.config.model_type}"
        )
    if max(max(inputs), max(targets)) >= model.config.vocab_size:
        raise ValueError("token outside the model vocabulary")
    model.eval().to("cuda:0")
    input_ids = torch.tensor([inputs], dtype=torch.long, device="cuda:0")
    labels = torch.tensor(targets, dtype=torch.long, device="cuda:0")
    with torch.inference_mode():
        logits = model(input_ids=input_ids, use_cache=False).logits.float()
        return F.cross_entropy(logits[0], labels, reduction="mean").item()


def compare(description, model_type):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input-bin", required=True, type=Path)
    parser.add_argument("--sequence-length", type=int, default=8)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dcu-log", type=Path, help="InfiniTrain training log")
    source.add_argument("--dcu-loss", type=float, help="manual first-step loss")
    parser.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance")
    args = parser.parse_args()
    try:
        observed = read_dcu_loss(args.dcu_log) if args.dcu_log else args.dcu_loss
        for name, value in (
            ("DCU loss", observed),
            ("atol", args.atol),
            ("rtol", args.rtol),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        inputs, targets = first_batch(args.input_bin, args.sequence_length, model_type)
        expected = reference_loss(args.model_dir, model_type, inputs, targets)
        if not math.isfinite(expected) or expected < 0:
            raise ValueError("PyTorch loss must be finite and nonnegative")
        limit = args.atol + args.rtol * abs(expected)
        if not math.isfinite(limit):
            raise ValueError("non-finite comparison tolerance")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    difference = abs(expected - observed)
    result = {
        "reference": f"Hugging Face Transformers FP32, {model_type}",
        "sequence_length": args.sequence_length,
        "pytorch_loss": expected,
        "dcu_loss": observed,
        "absolute_difference": difference,
        "relative_difference": difference / max(abs(expected), 1e-12),
        "atol": args.atol,
        "rtol": args.rtol,
        "passed": difference <= limit,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1
