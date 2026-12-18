#!/usr/bin/env python3
DESCRIPTION = (
    """Verify the exact framework pin for Git checkouts and Git-free source bundles."""
)

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def framework_digest(source, dependency_paths):
    entries = []
    for directory, children, names in os.walk(source, followlinks=False):
        directory = Path(directory)
        children[:] = [
            name
            for name in children
            if name != ".git"
            and (directory / name).relative_to(source).as_posix()
            not in dependency_paths
        ]
        for name in children:
            if (directory / name).is_symlink():
                raise ValueError(
                    f"Framework source directory must not be a symlink: {directory / name}"
                )
        for name in names:
            path = directory / name
            if name == ".git":
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unsupported framework source entry: {path}")
            entries.append((path.relative_to(source).as_posix(), path))
    digest = hashlib.sha256()
    for name, path in sorted(entries):
        digest.update(
            name.encode("utf-8")
            + b"\0"
            + hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii")
            + b"\n"
        )
    return digest.hexdigest(), len(entries)


def verify(source, repo_dir):
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Framework source must be a real directory: {source}")
    revision = (repo_dir / "third_party/InfiniTrain.version").read_text().strip()
    lock = json.loads(
        (repo_dir / "third_party/InfiniTrain.dependencies.json").read_text()
    )
    if (
        not re.fullmatch(r"[0-9a-f]{40}", revision)
        or lock["framework_commit"] != revision
    ):
        raise ValueError("Framework dependency lock does not match InfiniTrain.version")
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
                "--ignore-submodules=all",
            ],
            text=True,
        ).strip()
        if actual != revision or dirty:
            raise ValueError(
                f"InfiniTrain must be clean and at {revision}; actual HEAD is {actual}"
            )
    dependency_paths = {item["path"] for item in lock["dependencies"]}
    actual_digest, count = framework_digest(source, dependency_paths)
    if actual_digest != lock["framework_source_sha256"]:
        raise ValueError(
            f"Framework source checksum mismatch; expected exact revision {revision}. Directory preserved."
        )
    tag = lock.get("framework_tag")
    if tag:
        version = tag.removeprefix("v")
        cmake = (source / "CMakeLists.txt").read_text()
        if not re.search(
            r"project\s*\(\s*infini_train\s+VERSION\s+"
            + re.escape(version)
            + r"(?:\s|\))",
            cmake,
        ):
            raise ValueError(f"InfiniTrain CMake project version must match {tag}")
    print(
        f"Verified InfiniTrain {tag or revision} at {revision} ({count} framework files)"
    )


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("source_dir", type=Path)
    args = parser.parse_args()
    verify(args.source_dir.absolute(), Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Framework verification failed: {error}", file=sys.stderr)
        sys.exit(1)
