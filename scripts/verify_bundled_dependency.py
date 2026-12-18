#!/usr/bin/env python3
DESCRIPTION = (
    """Verify a bundled dependency without changing its files or Git metadata."""
)

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("component", choices=("eigen", "gflags", "glog", "googletest"))
    parser.add_argument("--gitlink-commit")
    args = parser.parse_args()
    repo_dir = Path(__file__).resolve().parent.parent
    revision = (repo_dir / "third_party/InfiniTrain.version").read_text().strip()
    lock = json.loads(
        (repo_dir / "third_party/InfiniTrain.dependencies.json").read_text()
    )
    if lock["framework_commit"] != revision:
        raise ValueError("Dependency lock does not match InfiniTrain.version")
    dependency = next(
        item
        for item in lock["dependencies"]
        if item["path"] == f"third_party/{args.component}"
    )
    commit = dependency["commit"]
    if args.gitlink_commit is not None and args.gitlink_commit != commit:
        raise ValueError(
            f"{args.component}: dependency lock does not match the framework gitlink"
        )
    source = args.source_dir / dependency["path"]
    if source.is_symlink():
        raise ValueError(f"Bundled dependency root must not be a symlink: {source}")
    if not source.is_dir():
        raise ValueError(f"Missing bundled dependency directory: {source}")
    if (source / ".git").exists():
        actual = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            [
                "git",
                "-C",
                str(source),
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ],
            text=True,
        ).strip()
        if actual != commit or dirty:
            raise ValueError(f"{source}: Git dependency must be clean and at {commit}")
        print(f"Verified Git dependency {args.component} at {commit}")
        return
    entries = []
    for path in source.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and not path.is_file()):
            raise ValueError(f"Unsupported source entry: {path}")
        if path.is_file():
            entries.append((path.relative_to(source).as_posix(), path))
    digest = hashlib.sha256()
    for name, path in sorted(entries):
        digest.update(
            name.encode("utf-8")
            + b"\0"
            + hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii")
            + b"\n"
        )
    if digest.hexdigest() != dependency["source_tree_sha256"]:
        raise ValueError(
            f"{source}: bundled source checksum mismatch; directory preserved. Expected source commit {commit}"
        )
    print(
        f"Verified bundled {args.component} sources ({len(entries)} files; expected commit {commit})"
    )


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        StopIteration,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Dependency verification failed: {error}", file=sys.stderr)
        sys.exit(1)
