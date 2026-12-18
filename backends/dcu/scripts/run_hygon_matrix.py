#!/usr/bin/env python3

import argparse
import collections
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time
import uuid

import check_training_loss

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FRAMEWORK = ROOT / "third_party/InfiniTrain"
MODELS = ("gpt2", "llama3", "mixtral")
PROBE = """import ctypes,sys
hip=ctypes.CDLL("libamdhip64.so")
n=ctypes.c_int()
status=hip.hipGetDeviceCount(ctypes.byref(n))
print(n.value)
sys.exit(status != 0)
"""


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(path):
    path = path.resolve()
    info = path.stat()
    if not path.is_file() or not info.st_size:
        raise ValueError(f"missing or empty file: {path}")
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def expand(config):
    cases = []
    for model in MODELS:
        tags = config["variables"][model.upper() + "_TEST_GROUPS"].split(",")
        for group in config["test_groups"]:
            tag = group["tag"]
            if tag not in tags:
                continue
            processes = group.get("infini_run_args", {}).get("nproc_per_node", 1)
            for test in group["tests"]:
                flags = dict(test["args"])
                threads = flags.get("nthread_per_process", 1)
                cases.append(
                    {
                        "id": "/".join((model, tag, test["id"])),
                        "model": model,
                        "processes": processes,
                        "threads": threads,
                        "cards": processes * threads,
                        "args": flags,
                    }
                )
    return cases


def saved_artifacts(case, attempt):
    flags = case["args"]
    if "save" not in flags:
        return []
    final = int(flags["num_iteration"])
    first = int(flags["load"].rsplit("_", 1)[1]) + 1 if "load" in flags else 1
    interval = int(flags["save_interval"])
    steps = [s for s in range(first, final) if s % interval == 0] + [final]
    keep = int(flags.get("max_checkpoint_keep", 3))
    artifacts = []
    for step in steps[-keep:]:
        directory = attempt / "checkpoints" / f"checkpoint_step_{step:06d}"
        for rank in range(case["cards"]):
            part = directory if case["cards"] == 1 else directory / f"rank_{rank:06d}"
            state = part / "trainer_state.json"
            metadata = json.loads(state.read_text())
            if not isinstance(metadata, dict) or metadata.get("global_step") != step:
                raise ValueError(f"unexpected checkpoint step in {state}")
            artifacts.extend((identity(state), identity(part / "model.ckpt")))
            if case["model"] == "llama3" and flags.get("save_optimizer_state", True):
                artifacts.append(identity(part / "optimizer.ckpt"))
    return artifacts


def reusable(case, record, signature):
    if (
        not isinstance(record, dict)
        or record.get("status") != "passed"
        or record.get("signature") != signature
    ):
        return False
    try:
        attempt = Path(record["attempt"])
        return identity(attempt / "training.log") == record.get(
            "log"
        ) and saved_artifacts(case, attempt) == record.get("checkpoints")
    except (KeyError, OSError, ValueError, TypeError):
        return False


def terminate(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


class Blocked(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Run pinned InfiniTrain model cases on Hygon DCUs"
    )
    parser.add_argument(
        "--framework",
        type=Path,
        default=DEFAULT_FRAMEWORK,
        help="same pinned InfiniTrain source tree as CMake INFINITRAIN_SOURCE_DIR",
    )
    parser.add_argument("--build", type=Path)
    parser.add_argument(
        "--assets",
        type=Path,
        help="JSON model -> input, weights, optional lora (paths relative to JSON)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new result directory, or existing directory with --resume",
    )
    parser.add_argument(
        "--models",
        default=",".join(MODELS),
        help="comma-separated subset of %(default)s",
    )
    parser.add_argument(
        "--case", action="append", help="shell pattern MODEL/GROUP/ID; may repeat"
    )
    parser.add_argument("--cards", default="1,8")
    parser.add_argument(
        "--devices", help="ordered HIP device IDs, for example 0,1,2,3,4,5,6,7"
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse matching successful cases, retry all others",
    )
    parser.add_argument("--list", action="store_true")
    opt = parser.parse_args()
    models = set(opt.models.split(","))
    if not models or models - set(MODELS):
        parser.error("supported models: " + ", ".join(MODELS))
    try:
        cards = {int(v) for v in opt.cards.split(",")}
    except ValueError:
        parser.error("--cards requires comma-separated positive integers")
    if min(cards) < 1 or opt.timeout < 1:
        parser.error("card counts and timeout must be positive")
    framework = opt.framework.resolve()
    verifier = ROOT / "scripts/verify_pinned_infinitrain.py"
    check = subprocess.run(
        [sys.executable, "-B", str(verifier), str(framework)],
        capture_output=True,
        text=True,
    )
    if check.returncode:
        parser.error(check.stderr.strip() or "unable to verify InfiniTrain sources")
    config_path = framework / "scripts/test_config.json"
    config_data = config_path.read_bytes()
    all_cases = expand(json.loads(config_data))
    cases = [
        c
        for c in all_cases
        if c["model"] in models
        and c["cards"] in cards
        and (not opt.case or any(fnmatch.fnmatchcase(c["id"], p) for p in opt.case))
    ]
    if not cases:
        parser.error("no cases matched")
    if opt.list:
        for c in cases:
            print(f'{c["id"]}\t{c["cards"]}\t{c["processes"]}x{c["threads"]}')
        return 0
    if not all((opt.assets, opt.build, opt.output)):
        parser.error("execution requires --build, --assets, --output")
    try:
        asset_cfg = json.loads(opt.assets.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"invalid asset manifest: {exc}")
    if not isinstance(asset_cfg, dict):
        parser.error("the asset manifest must map model names to objects")
    device_ids = (
        opt.devices
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or ",".join(map(str, range(max(cards))))
    ).split(",")
    if not all(re.fullmatch(r"0|[1-9][0-9]*", v) for v in device_ids) or len(
        set(device_ids)
    ) != len(device_ids):
        parser.error("--devices requires distinct numeric IDs")
    build = opt.build.resolve()
    out = opt.output.resolve()
    if opt.resume:
        if not (out / "suite.json").is_file():
            parser.error("--resume requires an existing matrix output with suite.json")
    else:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot create --output: {exc}")
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("matrix output already in use")
        base_hash = hashlib.sha256(config_data).hexdigest()
        run_hash = hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(check_training_loss.__file__).read_bytes()
        ).hexdigest()
        if opt.resume:
            try:
                manifest = json.loads((out / "suite.json").read_text())
                if (manifest["config_sha256"], manifest["runner_sha256"]) != (
                    base_hash,
                    run_hash,
                ):
                    parser.error(
                        "suite or runner has changed; use a new --output directory"
                    )
            except (KeyError, OSError, TypeError, ValueError) as exc:
                parser.error(f"invalid suite.json: {exc}")
        else:
            write_json(
                out / "suite.json",
                {
                    "config": str(config_path),
                    "config_sha256": base_hash,
                    "runner_sha256": run_hash,
                    "created": time.time(),
                },
            )
        return run_cases(
            opt,
            cases,
            all_cases,
            asset_cfg,
            device_ids,
            build,
            out,
            base_hash,
            run_hash,
        )


def run_cases(
    opt, cases, all_cases, asset_cfg, device_ids, build, out, base_hash, run_hash
):
    count_by_mask = {}
    counts = collections.Counter()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for case in cases:
        case_dir = out / case["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        result_path = case_dir / "result.json"
        attempt = case_dir / ("attempt-" + uuid.uuid4().hex[:12])
        start = time.monotonic()
        rec = dict(case, status="blocked")
        try:
            n = case["cards"]
            selected = device_ids[:n]
            if len(selected) != n:
                raise Blocked(f"{n} devices required, {len(selected)} selected")
            env = dict(
                os.environ,
                HIP_VISIBLE_DEVICES=",".join(selected),
                DCU_VISIBLE_DEVICES=",".join(selected),
                INFINI_RUN_ID=uuid.uuid4().hex,
            )
            for field in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
                env.pop(field, None)
            mask = env["HIP_VISIBLE_DEVICES"]
            rec["devices"] = mask
            if mask not in count_by_mask:
                probe = subprocess.run(
                    [sys.executable, "-c", PROBE],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                count_by_mask[mask] = (
                    int(probe.stdout.strip()) if probe.returncode == 0 else 0,
                    probe.stderr.strip()[-400:],
                )
            detected, diagnostic = count_by_mask[mask]
            rec["detected_devices"] = detected
            if detected != n:
                raise Blocked(f"HIP reports {detected}/{n} devices: {diagnostic}")
            model = case["model"]
            flags = dict(case["args"])
            entries = asset_cfg.get(model, {})
            if not isinstance(entries, dict):
                raise Blocked(f"invalid asset mapping: {model}")
            rec["asset_note"] = entries.get("note", "")
            assets = {}
            for key in (
                "input",
                "weights",
                *(("lora",) if "lora_load_path" in flags else ()),
            ):
                if not isinstance(entries.get(key), str) or not entries[key].strip():
                    raise Blocked(f"missing asset mapping: {model}.{key}")
                assets[key] = identity(
                    opt.assets.resolve().parent / Path(entries[key]).expanduser()
                )
            rec["assets"] = assets
            binary = identity(build / model)
            if not os.access(binary["path"], os.X_OK):
                raise Blocked("model binary is not executable")
            rec["binary"] = binary
            cmd = [binary["path"]]
            launcher = None
            if case["processes"] > 1:
                launcher = identity(build / "infini_run")
                if not os.access(launcher["path"], os.X_OK):
                    raise Blocked("infini_run is not executable")
                cmd[:0] = [
                    launcher["path"],
                    "--nproc_per_node=" + str(case["processes"]),
                ]
            context = [
                assets,
                binary,
                launcher,
                selected,
                env.get("DTK_PATH"),
                env.get("LD_LIBRARY_PATH"),
                base_hash,
                run_hash,
            ]
            ckpt = None
            first = 1
            if "load" in flags:
                match = re.fullmatch(
                    r"(@CKPT_ROOT_DIR@/[\w-]+)/(checkpoint_step_(\d+))", flags["load"]
                )
                if not match:
                    raise Blocked(f"unknown checkpoint path: {flags['load']}")
                precursor = next(
                    (
                        c
                        for c in all_cases
                        if c["model"] == model and c["args"].get("save") == match[1]
                    ),
                    None,
                )
                if precursor is None:
                    raise Blocked(f"no matching producer for {flags['load']}")
                manifest_path = out / precursor["id"] / "result.json"
                if not manifest_path.exists():
                    raise Blocked(
                        f"run prerequisite {precursor['id']} in the same output first"
                    )
                prior = json.loads(manifest_path.read_text())
                if not reusable(precursor, prior, digest([precursor, context, None])):
                    raise Blocked(
                        f"missing matching successful prerequisite {precursor['id']}"
                    )
                ckpt = Path(prior["attempt"]) / "checkpoints" / match[2]
                if not ckpt.is_dir():
                    raise Blocked(f"checkpoint is missing: {ckpt}")
                flags["load"] = str(ckpt)
                first = int(match[3]) + 1
            sig = digest([case, context, str(ckpt) if ckpt else None])
            if opt.resume and result_path.exists():
                try:
                    previous = json.loads(result_path.read_text())
                except ValueError:
                    previous = None
                if reusable(case, previous, sig):
                    counts["skipped_passed"] += 1
                    print("SKIP", case["id"], flush=True)
                    continue
            rec.update(signature=sig, attempt=str(attempt))
            attempt.mkdir()
            if "lora_load_path" in flags:
                flags["lora_load_path"] = assets["lora"]["path"]
            if "save" in flags:
                if not re.fullmatch(r"@CKPT_ROOT_DIR@/[\w-]+", flags["save"]):
                    raise Blocked("unsupported checkpoint destination")
                flags["save"] = str(attempt / "checkpoints")
            cmd.extend(
                [
                    "--device=dcu",
                    "--input_bin=" + assets["input"]["path"],
                    "--llmc_filepath=" + assets["weights"]["path"],
                ]
            )
            cmd.extend(
                "--" + k + "=" + (str(v).lower() if isinstance(v, bool) else str(v))
                for k, v in flags.items()
            )
            rec["command"] = cmd
            rec["status"] = "running"
            write_json(attempt / "result.json", rec)
            write_json(result_path, rec)
            log = attempt / "training.log"
            print("RUN", case["id"], str(attempt), flush=True)
            timed_out = False
            with log.open("xb") as stream:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    cwd=attempt,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                )
                try:
                    code = proc.wait(timeout=opt.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    terminate(proc)
                    rec.update(
                        status="failed",
                        reason=f"timed out after {opt.timeout}s",
                        exit_code=proc.returncode,
                    )
                except BaseException:
                    terminate(proc)
                    raise
                else:
                    rec["exit_code"] = code
                    rec["status"] = "failed"
                    rec["reason"] = (
                        f"exit {code}"
                        if code
                        else "invalid or incomplete finite loss trace"
                    )
            last = int(flags.get("num_iteration", 10))
            trace = check_training_loss.summarize_log(log, first, last)
            rec["trace"] = trace
            if (
                not timed_out
                and rec["exit_code"] == 0
                and not trace["missing_steps"]
                and not trace["unexpected"]
            ):
                try:
                    rec["log"] = identity(log)
                    rec["checkpoints"] = saved_artifacts(case, attempt)
                except (OSError, ValueError) as exc:
                    rec.update(
                        status="failed", reason=f"incomplete training artifacts: {exc}"
                    )
                else:
                    rec.update(status="passed")
                    rec.pop("reason", None)
        except (Blocked, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            rec.update(status="blocked", reason=str(exc))
        rec["elapsed_s"] = round(time.monotonic() - start, 3)
        if not attempt.exists():
            attempt.mkdir()
        rec["attempt"] = str(attempt)
        write_json(attempt / "result.json", rec)
        write_json(result_path, rec)
        counts[rec["status"]] += 1
        print(rec["status"].upper(), case["id"], rec.get("reason", ""), flush=True)
        write_json(out / "summary.json", dict(counts))
    all_counts = collections.Counter()
    for result in out.glob("*/*/*/result.json"):
        all_counts[json.loads(result.read_text())["status"]] += 1
    write_json(
        out / "summary.json",
        {"last_invocation": dict(counts), "all_latest": dict(all_counts)},
    )
    return 1 if counts["failed"] or counts["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
