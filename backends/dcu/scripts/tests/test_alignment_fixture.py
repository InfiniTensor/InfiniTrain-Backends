import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "fm9gv/prepare_alignment_fixture.py"
SPEC = importlib.util.spec_from_file_location("dcu_alignment_fixture", SCRIPT)
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)


class AlignmentFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="dcu-alignment-fixture-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.image = self.root / "image with spaces.jpg"
        self.image.write_bytes(b"readable image fixture")
        self.source = self.root / "source.json"
        self.record = {
            "id": "0",
            "image": self.image.name,
            "conversations": [
                {"role": "user", "content": "<image>\nWhat style of food is this?"},
                {"role": "assistant", "content": "Sandwich."},
                {"role": "user", "content": "What kind of meat?"},
                {"role": "assistant", "content": "Ham."},
                {"role": "user", "content": "Why was it only partially eaten?"},
                {"role": "assistant", "content": "Someone was too full to finish it"},
            ],
        }
        self.write_source()

    def write_source(self, records=None):
        self.source.write_text(
            json.dumps(records if records is not None else [self.record]),
            encoding="utf-8",
        )

    def test_preserves_input_and_rank0_and_creates_distinct_rank1(self):
        before = self.source.read_bytes()
        output = self.root / "dataset with spaces" / "two-records.json"
        report = FIXTURE.write_fixture(self.source, output)
        records = json.loads(output.read_text())
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(self.image.read_bytes(), b"readable image fixture")
        self.assertEqual(records[0]["conversations"], self.record["conversations"])
        self.assertEqual(records[0]["image"], str(self.image.resolve()))
        self.assertEqual(records[1]["image"], records[0]["image"])
        self.assertEqual(
            records[1]["conversations"][1]["content"], FIXTURE.FIRST_ANSWER
        )
        self.assertEqual(records[1]["conversations"][3]["content"], "Ham.")
        self.assertEqual(
            records[1]["conversations"][-1]["content"], FIXTURE.LAST_ANSWER
        )
        self.assertNotEqual(records[0]["conversations"], records[1]["conversations"])
        self.assertFalse(report["production_training_dataset"])
        self.assertTrue(report["distinct_conversations"])

    def test_one_and_eight_rank_fixtures(self):
        source = json.loads(self.source.read_text())[0]
        for size in (1, 8):
            output = self.root / f"fixture-{size}.json"
            report = FIXTURE.write_fixture(self.source, output, world_size=size)
            rows = json.loads(output.read_text())
            self.assertEqual(report["records"], size)
            self.assertEqual(rows[0]["conversations"], source["conversations"])
            self.assertEqual(
                len({json.dumps(row["conversations"]) for row in rows}), size
            )
            self.assertEqual(len({row["id"] for row in rows}), size)
            self.assertEqual(len({row["image"] for row in rows}), 1)
            self.assertEqual("rank1_first_answer" in report, size > 1)
        with self.assertRaises(ValueError):
            FIXTURE.build_records(self.source, world_size=3)

    def test_same_input_creates_identical_dataset_bytes(self):
        first, second = self.root / "first.json", self.root / "second.json"
        a = FIXTURE.write_fixture(self.source, first)
        b = FIXTURE.write_fixture(self.source, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(a["output_sha256"], b["output_sha256"])

    def test_existing_output_is_not_overwritten(self):
        output = self.root / "existing.json"
        output.write_text("user data", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            FIXTURE.write_fixture(self.source, output)
        self.assertEqual(output.read_text(), "user data")

    def test_existing_broken_symlink_output_is_rejected(self):
        output = self.root / "output.json"
        target = self.root / "absent-target.json"
        try:
            os.symlink(target, output)
        except OSError as error:
            self.skipTest(f"symlink creation unavailable: {error}")
        with self.assertRaises(FileExistsError):
            FIXTURE.write_fixture(self.source, output)
        self.assertTrue(output.is_symlink())
        self.assertFalse(target.exists())

    def test_source_or_image_cannot_be_output(self):
        for output in (self.source, self.image):
            with self.subTest(output=output), self.assertRaises(ValueError):
                FIXTURE.write_fixture(self.source, output)

    def test_missing_or_empty_image_is_rejected_before_output(self):
        for image in ("absent.jpg", "empty.jpg"):
            with self.subTest(image=image):
                if image == "empty.jpg":
                    (self.root / image).write_bytes(b"")
                self.record["image"] = image
                self.write_source()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    FIXTURE.write_fixture(self.source, self.root / "output.json")
                self.assertFalse((self.root / "output.json").exists())

    def test_bad_schema_and_insufficient_assistant_turns_are_rejected(self):
        invalid = [
            {},
            {**self.record, "image": {}},
            {**self.record, "conversations": self.record["conversations"][:2]},
            {**self.record, "conversations": [{"role": "assistant", "content": "x"}]},
            {**self.record, "conversations": [{"role": "invalid", "content": "x"}]},
            {**self.record, "conversations": ["not a message object"]},
            {
                **self.record,
                "conversations": [
                    self.record["conversations"][0],
                    *self.record["conversations"],
                ],
            },
        ]
        for record in invalid:
            with self.subTest(record=record):
                self.write_source([record])
                with self.assertRaises((ValueError, TypeError)):
                    FIXTURE.write_fixture(self.source, self.root / "output.json")
                self.assertFalse((self.root / "output.json").exists())

    def test_invalid_record_indices_are_rejected(self):
        for index in (-1, 1, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                FIXTURE.write_fixture(self.source, self.root / "output.json", index)

    def test_already_equal_probe_answers_cannot_fake_distinct_ranks(self):
        self.record["conversations"][1]["content"] = FIXTURE.FIRST_ANSWER
        self.record["conversations"][-1]["content"] = FIXTURE.LAST_ANSWER
        self.write_source()
        with self.assertRaises(ValueError):
            FIXTURE.write_fixture(self.source, self.root / "output.json")

    def test_selected_record_can_be_chosen_explicitly(self):
        other = copy.deepcopy(self.record)
        other["id"] = "1"
        other["conversations"][1]["content"] = "Different original answer."
        self.write_source([self.record, other])
        output = self.root / "output.json"
        FIXTURE.write_fixture(self.source, output, 1)
        records = json.loads(output.read_text())
        self.assertEqual(
            records[0]["conversations"][1]["content"], "Different original answer."
        )
        self.assertNotEqual(records[0]["id"], records[1]["id"])


if __name__ == "__main__":
    unittest.main()
