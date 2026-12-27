"""The experiment's data: equal parts, and a test set that no node has seen."""

import csv
import io
import json
import sys
from collections import Counter

import pytest

from scripts import prepare_data
from scripts.prepare_data import divide, parse


def test_parts_have_the_same_labels_and_share_no_example() -> None:
    rows = [(f"text {number}", "sports" if number % 3 else "health") for number in range(300)]
    parts = divide(rows + rows[:20], 5)

    assert [len(part) for part in parts] == [60] * 5
    assert len({row for part in parts for row in part}) == 300
    counts = [Counter(label for _, label in part) for part in parts]
    assert all(count == counts[0] for count in counts)


def test_an_article_is_its_headline_and_text_without_the_address() -> None:
    source = 'category\theadline\ttext\turl\nsports\tርዕስ\t"ጽሑፍ  ""አንድ"""\thttps://x.example\n'
    assert parse(source) == [('ርዕስ ጽሑፍ "አንድ"', "sports")]


def test_test_examples_are_removed_from_the_training_data(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = [(f"text {number}", "sports" if number % 2 else "health") for number in range(60)]
    test = training[:10]
    monkeypatch.setattr(prepare_data, "load", lambda source: ("Sample", training, test))
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--folder", str(tmp_path), "--parts", "3"])

    prepare_data.main()

    def texts(file: str) -> set[str]:
        content = (tmp_path / file).read_text(encoding="utf-8")
        return {row["text"] for row in csv.DictReader(io.StringIO(content))}

    held_out = texts("evaluation/test.csv")
    assert held_out == {text for text, _ in test}
    assert json.loads((tmp_path / "evaluation/dataset.json").read_text()) == {"name": "Sample"}
    parts = [texts(f"parts/amharic-news-{number}.csv") for number in (1, 2, 3)]
    assert set.union(*parts) == texts("evaluation/train.csv")
    assert not set.union(*parts) & held_out
