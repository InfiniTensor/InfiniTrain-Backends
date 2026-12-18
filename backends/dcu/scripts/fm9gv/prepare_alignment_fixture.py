#!/usr/bin/env python3
DESCRIPTION = """Create a controlled one-image probe for one, two or eight local ranks.

The source JSON and image stay unchanged. Each additional rank receives
different supervision for the first and last turns of the dialogue.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

FIRST_ANSWER = "A ham sandwich with vegetables."
LAST_ANSWER = "The meal was shared."


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


EIGHT_RANK_ANSWERS = (
    ("A sandwich.", "They were too full."),
    ("A ham sandwich.", "They were already full and could not finish."),
    ("A sandwich with ham.", "The person had eaten enough and left the rest."),
    ("Ham sandwich.", "They could not finish because they felt full."),
    (
        "A partially eaten sandwich.",
        "Someone had enough to eat before the sandwich was finished.",
    ),
    (
        "A partly eaten ham sandwich.",
        "They may have stopped eating after they were full.",
    ),
    (
        "A sandwich containing ham.",
        "Someone may have eaten as much as they wanted and left the remainder of the sandwich.",
    ),
)


def build_records(data_json, record_index=0, world_size=2):
    source = Path(data_json).resolve(strict=True)
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("the source dataset must be a non-empty JSON list")
    if (
        isinstance(record_index, bool)
        or not isinstance(record_index, int)
        or not 0 <= record_index < len(records)
    ):
        raise ValueError(f"record index is outside the dataset: {record_index}")
    record = records[record_index]
    if not isinstance(record, dict):
        raise ValueError("the selected dataset record must be an object")
    image = record.get("image")
    if not isinstance(image, str) or not image:
        raise ValueError(
            "the controlled probe requires one image filename, not an image mapping"
        )
    image_path = Path(image)
    if not image_path.is_absolute():
        image_path = source.parent / image_path
    image_path = image_path.resolve(strict=True)
    if not image_path.is_file():
        raise ValueError(f"image is not a regular file: {image_path}")
    with image_path.open("rb") as stream:
        if not stream.read(1):
            raise ValueError(f"image file is empty: {image_path}")

    conversations = record.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("the selected record must contain conversations")
    assistants = []
    image_markers = 0
    first_dialogue = (
        1
        if isinstance(conversations[0], dict)
        and conversations[0].get("role") == "system"
        else 0
    )
    for index, message in enumerate(conversations):
        if not isinstance(message, dict) or message.get("role") not in {
            "system",
            "user",
            "assistant",
        }:
            raise ValueError(f"conversation {index} has an invalid role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"conversation {index} must contain non-empty text")
        expected_role = "user" if (index - first_dialogue) % 2 == 0 else "assistant"
        if index >= first_dialogue and message["role"] != expected_role:
            raise ValueError(
                "conversations must alternate user and assistant after an optional initial system message"
            )
        if message["role"] == "assistant":
            assistants.append(index)
        elif message["role"] == "user":
            image_markers += content.count("<image>")
    if image_markers != 1:
        raise ValueError(
            "the controlled probe requires exactly one <image> marker in user messages"
        )
    if len(assistants) < 2:
        raise ValueError(
            "the controlled probe requires at least two assistant responses"
        )
    if conversations[-1]["role"] != "assistant":
        raise ValueError(
            "the controlled probe requires a completed final assistant response"
        )

    first = copy.deepcopy(record)
    first["image"] = str(image_path)
    if type(world_size) is not int or world_size not in (1, 2, 8):
        raise ValueError("world_size must be 1, 2 or 8")
    probe = [first]
    variants = {1: (), 2: ((FIRST_ANSWER, LAST_ANSWER),), 8: EIGHT_RANK_ANSWERS}
    for rank, (start, end) in enumerate(variants[world_size], 1):
        item = copy.deepcopy(first)
        identity = "1" if world_size == 2 else f"fm9gv-8rank-controlled-{rank}"
        item["id"] = (
            identity
            if str(first.get("id", "")) != identity
            else f"dcu-alignment-rank{rank}"
        )
        item["conversations"][assistants[0]]["content"] = start
        item["conversations"][assistants[-1]]["content"] = end
        if first["conversations"] == item["conversations"]:
            raise ValueError(
                "the selected record already has both probe answers; choose a different source record"
            )
        probe.append(item)
    return probe, source, image_path, assistants


def write_fixture(data_json, output_json, record_index=0, world_size=2):
    records, source, image, assistant_indices = build_records(
        data_json, record_index, world_size
    )
    requested = Path(output_json)
    if requested.is_symlink():
        raise FileExistsError(
            f"output is an existing symlink; choose a new output path: {requested}"
        )
    destination = requested.resolve()
    if destination in {source, image}:
        raise ValueError(
            "output JSON must differ from both the source dataset and image"
        )
    contents = (
        json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"output already exists; choose a new output path: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with destination.open("xb") as stream:
            created = True
            stream.write(contents)
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
    report = {
        "fixture_kind": {
            1: "controlled_one_record_alignment_probe",
            2: "controlled_two_record_alignment_probe",
            8: "controlled_eight_record_alignment_probe",
        }[world_size],
        "production_training_dataset": False,
        "source_dataset": str(source),
        "source_sha256": sha256(source),
        "source_record_index": record_index,
        "output_dataset": str(destination),
        "output_sha256": hashlib.sha256(contents).hexdigest(),
        "records": world_size,
        "shared_image": str(image),
        "image_sha256": sha256(image),
        "rank0_conversations_preserved": True,
        "distinct_conversations": True,
        "note": "The original image is shared intentionally. The tokenizer/preprocessor determines actual supervised-token counts.",
    }

    if world_size > 1:
        start, end = assistant_indices[0], assistant_indices[-1]
        report.update(
            rank1_changed_assistant_indices=[start, end],
            rank1_first_answer=records[1]["conversations"][start]["content"],
            rank1_last_answer=records[1]["conversations"][end]["content"],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--data-json",
        type=Path,
        required=True,
        help="official-format source dataset (read only)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="new output filename; existing files are rejected",
    )
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--world-size", type=int, choices=(1, 2, 8), default=2)
    args = parser.parse_args()
    try:
        report = write_fixture(
            args.data_json, args.output_json, args.record_index, args.world_size
        )
    except (ValueError, OSError, TypeError) as error:
        parser.exit(2, f"alignment fixture: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
