import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "format.py"
SPEC = importlib.util.spec_from_file_location("backend_format_runner", SCRIPT)
formatter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(formatter)


class FormatFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.diagnostics = io.StringIO()
        self.output = io.StringIO()

    def source(self, name):
        path = self.root / name
        path.write_text("source text\n", encoding="utf-8")
        return path

    def run_formatter(self, path, completed, *, check=True, tools=None):
        with mock.patch.object(
            formatter.subprocess, "run", return_value=completed
        ) as run:
            with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(
                self.diagnostics
            ):
                result = formatter.format_file(
                    path, check, tools or {"c": "clang-format", "py": "black"}
                )
        return result, run

    def test_black_successful_stderr_is_success(self):
        path = self.source("valid.py")
        result, run = self.run_formatter(
            path,
            subprocess.CompletedProcess(
                [], 0, "", "All done! 1 file left unchanged.\n"
            ),
        )
        self.assertTrue(result)
        self.assertEqual(run.call_args.args[0], ["black", "--check", str(path)])

    def test_black_unformatted_failure_propagates(self):
        result, _ = self.run_formatter(
            self.source("invalid.py"),
            subprocess.CompletedProcess([], 1, "", "would reformat invalid.py\n"),
        )
        self.assertFalse(result)
        self.assertIn("status 1", self.diagnostics.getvalue())

    def test_silent_formatter_failure_propagates(self):
        result, _ = self.run_formatter(
            self.source("broken.cc"), subprocess.CompletedProcess([], 2, "", "")
        )
        self.assertFalse(result)

    def test_clang_check_is_strict_and_does_not_mutate(self):
        path = self.source("kernel.hip")
        before = path.read_bytes()
        result, run = self.run_formatter(
            path, subprocess.CompletedProcess([], 0, "", "")
        )
        self.assertTrue(result)
        self.assertEqual(
            run.call_args.args[0],
            ["clang-format", "-style=file", "--dry-run", "--Werror", str(path)],
        )
        self.assertEqual(path.read_bytes(), before)

    def test_clang_error_diagnostic_is_failure(self):
        result, _ = self.run_formatter(
            self.source("invalid.hip"),
            subprocess.CompletedProcess([], 1, "", "invalid option\n"),
        )
        self.assertFalse(result)
        self.assertIn("invalid option", self.diagnostics.getvalue())

    def test_absolute_python_formatter_path_is_executed(self):
        tool = str(self.root / "tools" / "black.exe")
        path = self.source("example.py")
        result, run = self.run_formatter(
            path, subprocess.CompletedProcess([], 0, "", ""), tools={"py": tool}
        )
        self.assertTrue(result)
        self.assertEqual(run.call_args.args[0][0], tool)

    def test_format_mode_uses_mutating_clang_command(self):
        path = self.source("example.cc")
        result, run = self.run_formatter(
            path, subprocess.CompletedProcess([], 0, "", ""), check=False
        )
        self.assertTrue(result)
        self.assertEqual(
            run.call_args.args[0], ["clang-format", "-style=file", "-i", str(path)]
        )

    def test_format_mode_nonzero_exit_is_failure(self):
        result, _ = self.run_formatter(
            self.source("example.py"),
            subprocess.CompletedProcess([], 123, "", "parse error"),
            check=False,
        )
        self.assertFalse(result)

    def test_missing_formatter_is_failure(self):
        with mock.patch.object(
            formatter.subprocess, "run", side_effect=FileNotFoundError("missing")
        ):
            with contextlib.redirect_stderr(self.diagnostics):
                self.assertFalse(
                    formatter.format_file(
                        self.source("example.py"), True, {"py": "absent-black"}
                    )
                )

    def test_missing_file_is_failure_before_subprocess(self):
        with mock.patch.object(formatter.subprocess, "run") as run:
            with contextlib.redirect_stderr(self.diagnostics):
                self.assertFalse(
                    formatter.format_file(
                        self.root / "missing.py", True, {"py": "black"}
                    )
                )
        run.assert_not_called()

    def test_supported_language_without_configured_formatter_is_failure(self):
        with contextlib.redirect_stderr(self.diagnostics):
            self.assertFalse(
                formatter.format_file(self.source("example.hip"), True, {})
            )

    def test_existing_unsupported_file_is_skipped(self):
        with mock.patch.object(formatter.subprocess, "run") as run:
            self.assertTrue(formatter.format_file(self.source("example.md"), True, {}))
        run.assert_not_called()


class SourceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_git_nul_paths_preserve_spaces_and_unicode(self):
        completed = subprocess.CompletedProcess([], 0, " space name.py\0模型.hip\0", "")
        with mock.patch.object(formatter.subprocess, "run", return_value=completed):
            self.assertEqual(
                formatter.git_added_files(), [Path(" space name.py"), Path("模型.hip")]
            )

    def test_git_failure_is_not_an_empty_success(self):
        completed = subprocess.CompletedProcess([], 128, "", "not a git repository")
        with mock.patch.object(formatter.subprocess, "run", return_value=completed):
            with self.assertRaisesRegex(RuntimeError, "status 128"):
                formatter.git_added_files()

    def test_bad_ref_is_reported_without_running_diff(self):
        completed = subprocess.CompletedProcess([], 128, "", "unknown revision")
        with mock.patch.object(
            formatter.subprocess, "run", return_value=completed
        ) as run:
            with self.assertRaises(RuntimeError):
                formatter.git_modified_since_ref("--bad-ref")
        self.assertEqual(run.call_count, 1)
        command = run.call_args.args[0]
        self.assertIn("--end-of-options", command)

    def test_valid_ref_is_resolved_before_diff(self):
        commit = "a" * 40
        with mock.patch.object(
            formatter.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, commit + "\n", ""),
                subprocess.CompletedProcess([], 0, "new file.cc\0", ""),
            ],
        ) as run:
            self.assertEqual(
                formatter.git_modified_since_ref("main"), [Path("new file.cc")]
            )
        self.assertEqual(run.call_args.args[0][2:4], [commit, "HEAD"])

    def test_directory_walk_failure_propagates(self):
        with mock.patch.object(
            formatter.os, "walk", side_effect=PermissionError("unreadable")
        ):
            with self.assertRaises(PermissionError):
                list(formatter.list_files([self.root]))

    def test_absent_path_is_error_even_with_no_supported_files(self):
        with self.assertRaises(FileNotFoundError):
            list(formatter.list_files([self.root / "absent"]))

    def test_absolute_and_relative_scope_comparison(self):
        selected = Path("backends/dcu/src/kernels/cast.hip")
        self.assertTrue(
            formatter.filter_in_path(selected.resolve(), [Path("backends/dcu")])
        )
        self.assertFalse(
            formatter.filter_in_path(selected.resolve(), [Path("backends/other")])
        )


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.stderr = io.StringIO()
        self.stdout = io.StringIO()

    def main(self, args):
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(
            self.stderr
        ):
            return formatter.main(args)

    def test_no_arguments_checks_staged_files(self):
        with mock.patch.object(formatter, "git_added_files", return_value=[]) as added:
            self.assertEqual(self.main(["--check"]), 0)
        added.assert_called_once()

    def test_bad_path_returns_nonzero_before_formatting(self):
        with mock.patch.object(formatter, "format_file") as check:
            self.assertEqual(
                self.main(["--path", str(self.root / "absent"), "--check"]), 2
            )
        check.assert_not_called()

    def test_bad_ref_returns_nonzero(self):
        with mock.patch.object(
            formatter, "git_modified_since_ref", side_effect=RuntimeError("bad ref")
        ):
            self.assertEqual(self.main(["--ref", "unknown", "--check"]), 2)

    def test_invalid_scoped_path_cannot_hide_a_bad_ref(self):
        self.assertEqual(
            self.main(
                ["--ref", "unknown", "--path", str(self.root / "absent"), "--check"]
            ),
            2,
        )

    def test_explicit_path_requires_an_argument(self):
        with self.assertRaises(SystemExit) as raised:
            self.main(["--path", "--check"])
        self.assertEqual(raised.exception.code, 2)

    def test_formatter_failure_makes_overall_result_fail(self):
        path = self.root / "example.py"
        path.write_text("source", encoding="utf-8")
        with mock.patch.object(formatter, "format_file", return_value=False):
            self.assertEqual(self.main(["--path", str(path), "--check"]), 1)

    def test_all_selected_files_are_checked_after_a_failure(self):
        for name in ("first.py", "second.py"):
            (self.root / name).write_text("source", encoding="utf-8")
        with mock.patch.object(
            formatter, "format_file", side_effect=[False, True]
        ) as check:
            self.assertEqual(self.main(["--path", str(self.root), "--check"]), 1)
        self.assertEqual(check.call_count, 2)


if __name__ == "__main__":
    unittest.main()
