import hashlib
import io
import json

import numpy as np
import pytest

from tests.samples import csv_file, make_rows
from training.catalog import C2D_PARAMETERS, FL_PARAMETERS, OWN_DESIGN, TEMPLATES, problem_with
from training.data import UnreadableDataset, read_examples, sample, split
from training.engine import Trainer
from training.metrics import Counts
from training.model_file import read_model, write_model

req = pytest.mark.req
SETTINGS = {"epochs": 8, "learningRate": 0.01, "batchSize": 32}


@req("DC-11")
def test_both_file_formats_give_the_same_examples() -> None:
    lines = [json.dumps({"text": t, "label": n}, ensure_ascii=False) for t, n in make_rows(40, 1)]
    from_lines = read_examples("\n".join(lines).encode(), "JSON Lines")
    assert from_lines == read_examples(csv_file(40), "CSV")
    assert from_lines.label_names() == ["business", "health", "politics", "sports"]


@req("FR-105")
def test_a_sample_keeps_the_share_of_every_label() -> None:
    examples = read_examples(csv_file(200), "CSV")
    chosen = sample(examples, 80)
    assert chosen == sample(examples, 80) and len(set(chosen.texts)) <= len(chosen) == 80
    for label in examples.label_names():
        share = chosen.labels.count(label) / 80
        assert share == pytest.approx(examples.labels.count(label) / 200, abs=0.02)
    assert len(sample(examples, 500)) == 200


@req("DC-11", "NFR-SEC-004")
@pytest.mark.parametrize(
    "content",
    [
        b"\xff\xfe",
        b"text,label\nsecret words,\n" * 9,
        b"text\nsecret words\n" * 20,
        b"text,label\n",
    ],
)
def test_a_broken_file_is_refused_without_quoting_it(content: bytes) -> None:
    with pytest.raises(UnreadableDataset) as error:
        read_examples(content, "CSV")
    assert "secret" not in str(error.value)


@req("FR-089")
def test_the_split_is_eighty_to_twenty_and_repeatable() -> None:
    examples = read_examples(csv_file(100), "CSV")
    training, validation = split(examples)
    assert (len(training), len(validation)) == (80, 20)
    assert not set(training.texts) & set(validation.texts)
    assert split(examples) == (training, validation) != split(examples, seed=1)


@req("FR-097b")
def test_scores_come_from_the_summed_counts() -> None:
    first = Counts.of([0, 0, 1, 1], [0, 1, 1, 1], 2)
    second = Counts.of([0, 1], [0, 0], 2)
    total = Counts.total([first, second])
    assert (total.true_positives, total.false_positives) == ([2, 2], [1, 1])
    assert total.accuracy == pytest.approx(4 / 6)
    # Both labels: precision 2/3 and recall 2/3.
    assert total.macro_f1 == pytest.approx(2 / 3)
    assert total == Counts.of([0, 0, 1, 1, 0, 1], [0, 1, 1, 1, 0, 0], 2)


@req("FR-079a", "FR-079b", "DC-7")
def test_settings_outside_the_template_are_refused() -> None:
    assert problem_with("text-cnn", SETTINGS, C2D_PARAMETERS) is None
    assert "not installed" in str(problem_with("own-code", SETTINGS, C2D_PARAMETERS))
    assert problem_with("text-cnn", SETTINGS, FL_PARAMETERS)
    for change in ({"epochs": 21}, {"epochs": 1.5}, {"learningRate": 0}, {"batchSize": True}):
        assert problem_with("text-cnn", SETTINGS | change, C2D_PARAMETERS)


@req("FR-090", "SI-5", "DC-7")
@pytest.mark.training
@pytest.mark.parametrize("template_id", sorted(TEMPLATES.keys() - {OWN_DESIGN}))
def test_each_template_learns_and_repeats_exactly(template_id: str) -> None:
    training, validation = split(read_examples(csv_file(400), "CSV"))

    def train() -> tuple[float, bytes]:
        trainer = Trainer(template_id, training.label_names(), SETTINGS)
        trainer.train(trainer.encode(training), 8, seed=1)
        return trainer.score(trainer.encode(validation)).counts.accuracy, write_model(
            trainer, template_id
        )

    accuracy, model = train()
    assert accuracy > 0.9
    assert hashlib.sha256(train()[1]).digest() == hashlib.sha256(model).digest()

    description, arrays = read_model(model)
    assert description["templateId"] == template_id and len(description["labelNames"]) == 4
    with np.load(io.BytesIO(model), allow_pickle=False) as opened:
        assert set(arrays) <= set(opened.files)
    copy = Trainer(template_id, training.label_names(), SETTINGS)
    copy.load(list(arrays.values()))
    assert copy.score(copy.encode(validation)).counts.accuracy == accuracy


@req("NFR-SEC-008", "FR-091")
def test_the_model_file_holds_no_examples() -> None:
    examples = read_examples(csv_file(40), "CSV")
    trainer = Trainer("text-embedding-bag", examples.label_names(), SETTINGS)
    trainer.train(trainer.encode(examples), 1, seed=1)
    model = write_model(trainer, "text-embedding-bag")
    for text in examples.texts:
        for word in text.split()[:-1]:
            assert word.encode() not in model
