"""Reading and splitting text-classification datasets (DC-11, FR-089)."""

import csv
import io
import json
import random
from dataclasses import dataclass

from training.catalog import SPLIT_SEED, TRAINING_SHARE

FORMATS = {".csv": "CSV", ".jsonl": "JSON Lines"}
MINIMUM_EXAMPLES = 10


class UnreadableDataset(Exception):
    """The file breaks the format. The message never quotes its content."""


@dataclass(frozen=True)
class Examples:
    texts: list[str]
    labels: list[str]

    def __len__(self) -> int:
        return len(self.texts)

    def label_names(self) -> list[str]:
        return sorted(set(self.labels))


def read_examples(content: bytes, file_format: str) -> Examples:
    """Read a UTF-8 CSV or JSON Lines file with a `text` and a `label` field."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UnreadableDataset("The file is not UTF-8 text") from None
    if file_format == "CSV":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        rows = [(row.get("text"), row.get("label")) for row in reader]
    else:
        rows = [_json_row(line, n) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
    texts, labels = [], []
    for number, (value, label) in enumerate(rows, 1):
        if not isinstance(value, str) or not isinstance(label, str):
            raise UnreadableDataset(f"Example {number} has no text or no label")
        if not value.strip() or not label.strip():
            raise UnreadableDataset(f"Example {number} has an empty text or label")
        texts.append(value)
        labels.append(label.strip())
    examples = Examples(texts, labels)
    if len(examples) < MINIMUM_EXAMPLES:
        raise UnreadableDataset(f"The file needs at least {MINIMUM_EXAMPLES} examples")
    if len(examples.label_names()) < 2:
        raise UnreadableDataset("The file needs at least two different labels")
    return examples


def _json_row(line: str, number: int) -> tuple[object, object]:
    try:
        row = json.loads(line)
        return row.get("text"), row.get("label")
    except (ValueError, AttributeError):
        raise UnreadableDataset(f"Line {number} is not a JSON object") from None


def split(examples: Examples, seed: int = SPLIT_SEED) -> tuple[Examples, Examples]:
    """80% for training and 20% for validation, the same for every run with one seed."""
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    cut = round(len(order) * TRAINING_SHARE)
    return _select(examples, order[:cut]), _select(examples, order[cut:])


def sample(examples: Examples, size: int, seed: int = SPLIT_SEED) -> Examples:
    """At most `size` examples with the same share of every label, equal for one seed."""
    count = len(examples)
    order = list(range(count))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda index: examples.labels[index])
    size = min(size, count)
    return _select(examples, [order[step * count // size] for step in range(size)])


def _select(examples: Examples, indexes: list[int]) -> Examples:
    return Examples(
        [examples.texts[index] for index in indexes], [examples.labels[index] for index in indexes]
    )
