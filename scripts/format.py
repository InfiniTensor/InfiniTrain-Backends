import argparse
import os
from pathlib import Path
import subprocess
import sys

SUPPORTED_FILES = {
    ".h": "c",
    ".hh": "c",
    ".hpp": "c",
    ".c": "c",
    ".cc": "c",
    ".cpp": "c",
    ".cxx": "c",
    ".cu": "c",
    ".cuh": "c",
    ".hip": "c",
    ".cl": "c",
    ".py": "py",
}


def format_file(file: Path, check: bool, formatter) -> bool:
    file = Path(file)
    if not file.is_file():
        print(f"error: source file does not exist: {file}", file=sys.stderr)
        return False

    language = SUPPORTED_FILES.get(file.suffix.lower())
    if language is None:
        return True
    executable = formatter.get(language)
    if not executable:
        print(f"error: no formatter configured for {file}", file=sys.stderr)
        return False

    if language == "c":
        command = [str(executable), "-style=file"]
        command += ["--dry-run", "--Werror"] if check else ["-i"]
    else:
        command = [str(executable)]
        if check:
            command.append("--check")
    command.append(str(file))

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (OSError, ValueError) as error:
        print(f"error: could not run formatter for {file}: {error}", file=sys.stderr)
        return False

    if result.returncode != 0:
        print(
            f"error: formatter exited with status {result.returncode} for {file}",
            file=sys.stderr,
        )
        for output in (result.stdout, result.stderr):
            if output:
                print(
                    output, file=sys.stderr, end="" if output.endswith("\n") else "\n"
                )
        return False

    if not check:
        print(f"Formatted: {file}")
    return True


def _git_output(arguments):
    try:
        result = subprocess.run(
            ["git", *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(f"could not run Git: {error}") from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Git exited with status {result.returncode}: {detail}")
    return result.stdout


def git_added_files():
    names = _git_output(
        ["diff", "--cached", "--diff-filter=AMR", "--name-only", "-z", "--"]
    )
    return [Path(name) for name in names.split("\0") if name]


def git_modified_since_ref(ref):
    commit = _git_output(
        ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"]
    ).strip()
    if len(commit) not in (40, 64) or any(
        character not in "0123456789abcdefABCDEF" for character in commit
    ):
        raise RuntimeError(f"Git did not resolve a commit for {ref}")
    names = _git_output(
        ["diff", commit, "HEAD", "--diff-filter=AMR", "--name-only", "-z", "--"]
    )
    return [Path(name) for name in names.split("\0") if name]


def _validate_paths(paths):
    paths = [Path(path) for path in paths]
    for path in paths:
        if not path.is_file() and not path.is_dir():
            raise FileNotFoundError(f"not a file or directory: {path}")
    return paths


def list_files(paths):

    def fail_walk(error):
        raise error

    for path in _validate_paths(paths):
        if path.is_file():
            yield path
        else:
            for directory, directories, filenames in os.walk(path, onerror=fail_walk):
                directories[:] = sorted(
                    name for name in directories if name not in {".git", "__pycache__"}
                )
                for name in sorted(filenames):
                    yield Path(directory) / name


def filter_in_path(file: Path, paths) -> bool:
    file = file.resolve()
    return any(file.is_relative_to(Path(path).resolve()) for path in paths)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ref", type=str, help="Git reference (commit hash) to compare against."
    )
    parser.add_argument(
        "--path", nargs="+", type=Path, help="Files or directories to format or check."
    )
    parser.add_argument(
        "--check", action="store_true", help="Check files without modifying them."
    )
    parser.add_argument(
        "--c", default="clang-format-16", help="C formatter (default: clang-format-16)"
    )
    parser.add_argument(
        "--py", default="black", help="Python formatter (default: black)"
    )
    args = parser.parse_args(argv)

    try:
        if args.path is not None:
            _validate_paths(args.path)
        if args.ref is not None:
            files = git_modified_since_ref(args.ref)
            if args.path is not None:
                files = [file for file in files if filter_in_path(file, args.path)]
        elif args.path is not None:
            files = list(list_files(args.path))
        else:
            files = git_added_files()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: could not select source files: {error}", file=sys.stderr)
        return 2

    formatted = True
    for file in dict.fromkeys(files):
        if not format_file(file, args.check, {"c": args.c, "py": args.py}):
            formatted = False
    return 0 if formatted else 1


if __name__ == "__main__":
    raise SystemExit(main())
