from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
COMPONENTS = ("eigen", "gflags", "glog", "googletest")


def command(*args: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(
        args, cwd=cwd, text=True, stderr=subprocess.STDOUT
    ).strip()


def tree_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(directory).parts
    )
    for path in files:
        relative = path.relative_to(directory).as_posix()
        digest.update(
            relative.encode()
            + b"\0"
            + hashlib.sha256(path.read_bytes()).hexdigest().encode()
            + b"\n"
        )
    return digest.hexdigest()


class BootstrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sandbox = tempfile.TemporaryDirectory(
            prefix="infinitrain-bootstrap-fixtures-"
        )
        cls.shared = Path(cls.sandbox.name)
        cls.lock_entries = []
        for component in COMPONENTS:
            origin = cls.shared / (component + "-origin")
            origin.mkdir()
            command("git", "init", "--initial-branch=main", str(origin))
            command(
                "git",
                "-C",
                str(origin),
                "config",
                "user.email",
                "fixture@example.invalid",
            )
            command(
                "git", "-C", str(origin), "config", "user.name", "Bootstrap Fixture"
            )
            (origin / "include").mkdir()
            (origin / "CMakeLists.txt").write_text(f"# fixture {component}\n")
            (origin / "include" / (component + ".h")).write_text(
                f"// pinned fixture {component}\n"
            )
            command("git", "-C", str(origin), "add", ".")
            command("git", "-C", str(origin), "commit", "-m", "Pinned fixture")
            cls.lock_entries.append(
                {
                    "path": "third_party/" + component,
                    "repository": origin.as_uri(),
                    "commit": command("git", "-C", str(origin), "rev-parse", "HEAD"),
                    "archive_sha256": "0" * 64,
                    "source_tree_sha256": tree_digest(origin),
                }
            )
        cls.core_template = cls.shared / "core-template"
        cls.core_template.mkdir()
        core = cls.core_template
        command("git", "init", "--initial-branch=main", str(core))
        command(
            "git", "-C", str(core), "config", "user.email", "fixture@example.invalid"
        )
        command("git", "-C", str(core), "config", "user.name", "Bootstrap Fixture")
        (core / "CMakeLists.txt").write_text(
            "project(infini_train VERSION 0.7.0 LANGUAGES CXX)\n"
        )
        header = core / "infini_train/include/core/privateuse1_backend.h"
        header.parent.mkdir(parents=True)
        header.write_text("// fixture privateuse1\n")
        (core / ".gitmodules").write_text(
            "\n".join(
                f'[submodule "{entry["path"]}"]\n\tpath = {entry["path"]}\n\turl = {entry["repository"]}'
                for entry in cls.lock_entries
            )
            + "\n"
        )
        command("git", "-C", str(core), "add", ".")
        for entry in cls.lock_entries:
            command(
                "git",
                "-C",
                str(core),
                "update-index",
                "--add",
                "--cacheinfo",
                f'160000,{entry["commit"]},{entry["path"]}',
            )
        command("git", "-C", str(core), "commit", "-m", "Pinned core fixture")
        cls.pin = command("git", "-C", str(core), "rev-parse", "HEAD")
        cls.framework_digest = tree_digest(core)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sandbox.cleanup()

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(
            prefix=self.id().rsplit(".", 1)[-1] + "-", dir=self.shared
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.core = self.root / "third_party/InfiniTrain"
        self.core.parent.mkdir()
        shutil.copytree(self.core_template, self.core)
        scripts = self.root / "scripts"
        scripts.mkdir()
        for path in (REPO / "scripts").iterdir():
            if path.is_file():
                shutil.copyfile(path, scripts / path.name)
        self.lock = {
            "framework_commit": self.pin,
            "framework_tag": "v0.7.0",
            "framework_source_sha256": self.framework_digest,
            "dependencies": self.lock_entries,
        }
        (self.root / "third_party/InfiniTrain.version").write_text(self.pin + "\n")
        self.write_lock()
        self.offline_dependencies()

    def write_lock(self) -> None:
        (self.root / "third_party/InfiniTrain.dependencies.json").write_text(
            json.dumps(self.lock)
        )

    def offline_dependencies(self) -> None:
        for entry in self.lock_entries:
            component = Path(entry["path"]).name
            destination = self.core / entry["path"]
            shutil.copytree(
                self.shared / (component + "-origin"),
                destination,
                ignore=shutil.ignore_patterns(".git"),
            )

    def make_git_dependency(self, component: str) -> Path:
        path = self.core / "third_party" / component
        shutil.rmtree(path)
        result = self.bootstrap()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertTrue((path / ".git").exists(), result.stdout)
        return path

    def bootstrap(self) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.update(
            {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "protocol.file.allow",
                "GIT_CONFIG_VALUE_0": "always",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_SYSTEM": "/dev/null",
            }
        )
        return subprocess.run(
            ["bash", str(self.root / "scripts/bootstrap_infinitrain.sh")],
            cwd=self.root,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )

    def assert_success(self) -> subprocess.CompletedProcess:
        result = self.bootstrap()
        self.assertEqual(result.returncode, 0, result.stdout)
        return result

    def assert_failure(
        self, expected: str | None = None
    ) -> subprocess.CompletedProcess:
        result = self.bootstrap()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        if expected:
            self.assertIn(expected.lower(), result.stdout.lower())
        return result

    def test_mixed_git_core_offline_dependencies(self) -> None:
        before = [tree_digest(self.core / entry["path"]) for entry in self.lock_entries]
        self.assert_success()
        self.assertEqual(
            before,
            [tree_digest(self.core / entry["path"]) for entry in self.lock_entries],
        )
        self.assertFalse((self.core / "third_party/eigen/.git").exists())

    def test_repeat_is_idempotent(self) -> None:
        self.assert_success()
        before = tree_digest(self.core)
        self.assert_success()
        self.assertEqual(before, tree_digest(self.core))

    def test_missing_dependency_uses_git_without_replacing_offline_others(self) -> None:
        path = self.core / "third_party/eigen"
        shutil.rmtree(path)
        self.assert_success()
        self.assertTrue((path / ".git").exists())
        self.assertEqual(
            command("git", "-C", str(path), "rev-parse", "HEAD"),
            self.lock_entries[0]["commit"],
        )
        self.assertFalse((self.core / "third_party/gflags/.git").exists())

    def test_empty_dependency_uses_git(self) -> None:
        path = self.core / "third_party/eigen"
        shutil.rmtree(path)
        path.mkdir()
        self.assert_success()
        self.assertTrue((path / ".git").exists())

    def test_existing_git_dependency_can_be_reused(self) -> None:
        path = self.make_git_dependency("eigen")
        self.assert_success()
        self.assertEqual(
            command("git", "-C", str(path), "rev-parse", "HEAD"),
            self.lock_entries[0]["commit"],
        )

    def test_clean_git_dependency_returns_to_pinned_revision(self) -> None:
        path = self.make_git_dependency("eigen")
        command(
            "git", "-C", str(path), "config", "user.email", "fixture@example.invalid"
        )
        command("git", "-C", str(path), "config", "user.name", "Bootstrap Fixture")
        (path / "CMakeLists.txt").write_text("# other clean Git revision\n")
        command("git", "-C", str(path), "add", "CMakeLists.txt")
        command("git", "-C", str(path), "commit", "-m", "Other fixture revision")
        self.assert_success()
        self.assertEqual(
            command("git", "-C", str(path), "rev-parse", "HEAD"),
            self.lock_entries[0]["commit"],
        )

    def test_changed_offline_source_fails_and_preserves_it(self) -> None:
        path = self.core / "third_party/eigen/include/eigen.h"
        path.write_text("// user change\n")
        self.assert_failure()
        self.assertEqual(path.read_text(), "// user change\n")

    def test_incomplete_offline_source_fails_without_cloning(self) -> None:
        path = self.core / "third_party/eigen/include/eigen.h"
        path.unlink()
        self.assert_failure()
        self.assertFalse(path.exists())
        self.assertFalse((path.parent.parent / ".git").exists())

    def test_extra_offline_source_fails_and_preserves_it(self) -> None:
        path = self.core / "third_party/eigen/extra-file.txt"
        path.write_text("keep\n")
        self.assert_failure()
        self.assertEqual(path.read_text(), "keep\n")

    def test_dirty_core_fails_without_checkout(self) -> None:
        path = self.core / "CMakeLists.txt"
        path.write_text("# user core change\n")
        self.assert_failure()
        self.assertEqual(path.read_text(), "# user core change\n")

    def test_dirty_git_dependency_fails_without_overwriting(self) -> None:
        path = self.make_git_dependency("eigen") / "CMakeLists.txt"
        path.write_text("# user dep change\n")
        self.assert_failure()
        self.assertEqual(path.read_text(), "# user dep change\n")

    def test_untracked_git_dependency_file_is_preserved(self) -> None:
        path = self.make_git_dependency("eigen") / "user-file.txt"
        path.write_text("keep\n")
        self.assert_failure()
        self.assertEqual(path.read_text(), "keep\n")

    def test_git_free_framework_and_dependencies(self) -> None:
        shutil.rmtree(self.core / ".git")
        self.assert_success()
        self.assertFalse((self.core / ".git").exists())

    def test_git_free_framework_incomplete_dependency_fails(self) -> None:
        shutil.rmtree(self.core / ".git")
        (self.core / "third_party/eigen/include/eigen.h").unlink()
        self.assert_failure()

    def test_git_free_framework_with_standalone_git_dependency(self) -> None:
        path = self.core / "third_party/eigen"
        shutil.rmtree(path)
        command("git", "clone", str(self.shared / "eigen-origin"), str(path))
        shutil.rmtree(self.core / ".git")
        self.assert_success()
        self.assertTrue((path / ".git").is_dir())

    def test_symlink_in_offline_dependency_fails(self) -> None:
        path = self.core / "third_party/eigen/include/eigen.h"
        path.unlink()
        path.symlink_to(self.shared / "eigen-origin/include/eigen.h")
        self.assert_failure()
        self.assertTrue(path.is_symlink())

    def test_offline_dependency_directory_symlink_fails(self) -> None:
        path = self.core / "third_party/eigen"
        target = self.root / "external-eigen"
        shutil.move(str(path), str(target))
        path.symlink_to(target, target_is_directory=True)
        self.assert_failure()
        self.assertTrue(path.is_symlink())
        self.assertTrue((target / "include/eigen.h").is_file())

    def test_framework_symlink_is_rejected_before_git_checkout(self) -> None:
        target = self.root / "external-infinitrain"
        self.core.rename(target)
        self.core.symlink_to(target, target_is_directory=True)
        self.assert_failure("symlink")
        self.assertEqual(
            command("git", "-C", str(target), "branch", "--show-current"), "main"
        )

    def test_lock_framework_revision_disagreement_fails(self) -> None:
        self.lock["framework_commit"] = "1" * 40
        self.write_lock()
        self.assert_failure()

    def test_lock_dependency_revision_disagreement_fails(self) -> None:
        self.lock["dependencies"] = [dict(entry) for entry in self.lock_entries]
        self.lock["dependencies"][0]["commit"] = "2" * 40
        self.write_lock()
        self.assert_failure()

    def test_lock_disagreement_with_git_dependency_fails(self) -> None:
        self.make_git_dependency("eigen")
        self.lock["dependencies"] = [dict(entry) for entry in self.lock_entries]
        self.lock["dependencies"][0]["commit"] = "2" * 40
        self.write_lock()
        self.assert_failure("dependency lock does not match the framework gitlink")

    def test_git_free_framework_modified_source_is_preserved(self) -> None:
        shutil.rmtree(self.core / ".git")
        path = self.core / "infini_train/include/core/privateuse1_backend.h"
        path.write_text("// different implementation at the same declared version\n")
        self.assert_failure("framework source checksum mismatch")
        self.assertEqual(
            path.read_text(),
            "// different implementation at the same declared version\n",
        )

    def test_git_free_framework_extra_file_is_preserved(self) -> None:
        shutil.rmtree(self.core / ".git")
        path = self.core / "user-header.h"
        path.write_text("// preserve extra framework file\n")
        self.assert_failure("framework source checksum mismatch")
        self.assertTrue(path.is_file())

    def test_git_free_framework_missing_file_is_rejected(self) -> None:
        shutil.rmtree(self.core / ".git")
        (self.core / ".gitmodules").unlink()
        self.assert_failure("framework source checksum mismatch")

    def test_framework_tag_must_match_declared_project_version(self) -> None:
        self.lock["framework_tag"] = "v0.6.0"
        self.write_lock()
        self.assert_failure("CMake project version must match")


if __name__ == "__main__":
    unittest.main(verbosity=2)
