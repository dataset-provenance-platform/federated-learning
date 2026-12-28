"""A researcher's design: its rules, the network that is built from it, and its files."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from tests import samples
from tests.samples import DESIGNS, csv_file, design
from training import package as packages
from training.catalog import OWN_DESIGN
from training.data import read_examples, split
from training.design import MAX_NUMBERS, ModelDesign, arrays_of, follow, output_arrays
from training.engine import Trainer
from training.model_file import read_model, write_model
from training.models import build
from training.package import BadPackage, Package, fingerprint, read, read_result, read_weights
from training.pytorch_code import write_code

req = pytest.mark.req
SETTINGS = {"epochs": 8, "learningRate": 0.005, "batchSize": 32}
LABELS = ["business", "health", "politics", "sports"]
TEXTS = ["ሰላም ዓለም", "የጤና ሚኒስቴር አዲስ ሆስፒታል ከፈተ " * 9, "a", "", "Mixed ሰላም   text, with 123!"]


def trainer_for(name: str, **changes: Any) -> Trainer:
    own = Package(DESIGNS[name], "salt", **changes)
    return Trainer(OWN_DESIGN, LABELS, SETTINGS, own)


# Rules


def problems_of(value: ModelDesign) -> dict[str, str]:
    return {problem.place: problem.message for problem in follow(value)[1]}


@req("OM-02", "OM-03")
@pytest.mark.parametrize(
    ("layers", "place", "words"),
    [
        ([samples.DENSE, samples.AVERAGE], "layers.0", "Start with an embedding"),
        ([samples.EMBEDDING, samples.EMBEDDING, samples.AVERAGE], "layers.1", "Only the first"),
        ([samples.EMBEDDING, samples.DENSE], "layers", "Add a pooling layer"),
        ([samples.EMBEDDING, samples.AVERAGE, samples.MAXIMUM], "layers.2", "already combined"),
        ([samples.EMBEDDING, samples.AVERAGE, samples.GRU], "layers.2", "before the pooling"),
        (
            [samples.EMBEDDING, samples.ATTENTION | {"heads": 5}, samples.AVERAGE],
            "layers.1",
            "cannot be divided",
        ),
    ],
)
def test_layers_in_a_wrong_order_are_explained(layers: list, place: str, words: str) -> None:
    assert words in problems_of(design(*layers))[place]


@req("OM-03")
def test_the_size_of_a_design_is_limited() -> None:
    wide = samples.EMBEDDING | {"size": 256}
    assert (
        "The limit is 2,000,000"
        in problems_of(design(wide, samples.AVERAGE, entries=50_000))["layers"]
    )
    long = design(samples.EMBEDDING, samples.ATTENTION, samples.AVERAGE, length=1_500)
    assert "intermediate results" in problems_of(long)["layers"]
    assert "text.length" in problems_of(
        design(samples.EMBEDDING, samples.AVERAGE, method="words", length=2_000)
    )


@req("OM-02", "FR-079a", "DC-7")
@pytest.mark.parametrize(
    "layer",
    [
        {"type": "python", "code": "print(1)"},
        {"type": "dense", "units": 32, "code": "print(1)"},
        {"type": "dense", "units": "32"},
        {"type": "dense", "units": 100_000},
        {"type": "activation", "function": "__import__"},
        {"type": "convolution", "filters": 16, "widths": [99]},
    ],
)
def test_nothing_except_known_layers_and_settings_is_accepted(layer: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        design(samples.EMBEDDING, layer, samples.AVERAGE)


# The network


@req("OM-03", "OM-06")
@pytest.mark.parametrize("name", DESIGNS)
def test_the_network_has_exactly_the_calculated_size(name: str) -> None:
    stages, problems = follow(DESIGNS[name])
    assert not problems
    model = build(OWN_DESIGN, 4, DESIGNS[name])
    built = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    assert built == arrays_of(stages) | output_arrays(stages, 4)
    assert list(built) == list(arrays_of(stages) | output_arrays(stages, 4))
    outputs = model.eval()(*model.batch(model.encode(TEXTS)))
    assert outputs.shape == (len(TEXTS), 4)


@req("OM-17")
@pytest.mark.parametrize("name", DESIGNS)
def test_an_answer_does_not_depend_on_the_texts_beside_it(name: str) -> None:
    model = build(OWN_DESIGN, 4, DESIGNS[name]).eval()
    with torch.no_grad():
        together = model(*model.batch(model.encode(TEXTS)))
        alone = torch.cat([model(*model.batch(model.encode([text]))) for text in TEXTS])
    assert torch.allclose(together, alone, atol=1e-5)


@req("OM-01", "OM-16", "FR-090")
@pytest.mark.training
@pytest.mark.parametrize("name", DESIGNS)
def test_every_design_learns_and_repeats_exactly(name: str) -> None:
    training, validation = split(read_examples(csv_file(400), "CSV"))

    def train() -> tuple[float, bytes]:
        trainer = trainer_for(name)
        trainer.train(trainer.encode(training), 8, seed=1)
        score = trainer.score(trainer.encode(validation))
        return score.counts.accuracy, write_model(trainer, OWN_DESIGN)

    accuracy, model = train()
    assert accuracy > 0.9
    assert train() == (accuracy, model)
    assert read_model(model)[0]["design"] == DESIGNS[name].model_dump(by_alias=True)


@pytest.mark.training
def test_an_unstable_training_stops_early() -> None:
    trainer = trainer_for("average")
    examples = trainer.encode(read_examples(csv_file(40), "CSV"))
    with torch.no_grad():
        trainer.model.output.weight.fill_(float("inf"))
    epochs: list[int] = []
    loss = trainer.train(examples, 3, 1, lambda epoch, _: epochs.append(epoch))
    assert not np.isfinite(loss) and epochs == []


# Files


def raw_file(description: Any, **arrays: Any) -> bytes:
    """What someone could upload, without the checks of the platform."""
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    if description is not None:
        with zipfile.ZipFile(buffer, "a") as target:
            text = description if isinstance(description, str) else json.dumps(description)
            target.writestr("model.json", text)
    return buffer.getvalue()


def weights_of(trainer: Trainer) -> dict[str, np.ndarray]:
    return dict(zip(trainer.parameter_names(), trainer.parameters(), strict=True))


@req("OM-06")
def test_a_package_returns_unchanged_and_has_one_fingerprint() -> None:
    weights = weights_of(trainer_for("convolution"))
    package = Package(DESIGNS["convolution"], "salt", weights, LABELS)
    content = packages.write(package)
    opened = read(content)
    assert (opened.design, opened.salt, opened.label_names) == (package.design, "salt", LABELS)
    assert all(np.array_equal(opened.weights[name], value) for name, value in weights.items())
    assert packages.write(opened) == content
    assert fingerprint(content) == hashlib.sha256(content).hexdigest()
    # The same design by another researcher cannot be recognized from its fingerprint.
    other = packages.write(Package(package.design, "other salt", weights, LABELS))
    assert fingerprint(other) != fingerprint(content)


@req("OM-05")
def test_starting_weights_are_used_and_the_output_only_for_the_same_labels() -> None:
    start = {name: value + 1 for name, value in weights_of(trainer_for("average")).items()}
    same = weights_of(trainer_for("average", weights=start, label_names=LABELS))
    assert all(np.array_equal(same[name], value) for name, value in start.items())
    other = weights_of(trainer_for("average", weights=start, label_names=[*LABELS[:3], "other"]))
    assert np.array_equal(other["embedding_1.weight"], start["embedding_1.weight"])
    assert not np.array_equal(other["output.weight"], start["output.weight"])


@req("OM-05", "OM-18")
def test_weights_from_other_programs_and_from_results_are_read() -> None:
    trainer = trainer_for("average")
    names = weights_of(trainer)
    halves = {name: value.astype(np.float16) for name, value in names.items()}
    weights, labels = read_weights(raw_file(None, **halves), trainer.design)
    # Without label names, the meaning of the outputs is not known.
    assert set(weights) == {"embedding_1.weight"} and labels is None
    assert weights["embedding_1.weight"].dtype == np.float32
    weights, labels = read_weights(raw_file({"labelNames": LABELS}, **names), trainer.design)
    assert set(weights) == set(names) and labels == LABELS
    found, weights, labels = read_result(write_model(trainer, OWN_DESIGN))
    assert (found, set(weights), labels) == (trainer.design, set(names), LABELS)


@req("OM-05", "OM-03", "NFR-SEC-008")
def test_bad_weights_are_refused_with_a_reason() -> None:
    own = DESIGNS["average"]
    good = np.zeros((2_000, 24), np.float32)
    broken = good.copy()
    broken[0, 0] = np.nan
    cases = {
        "not a NumPy": b"not a file",
        "no arrays": raw_file({"labelNames": LABELS}),
        "does not have": raw_file(None, **{"embedding_1.weight": good, "extra": good}),
        "no array with the name": raw_file(None, **{"output.weight": good}),
        "has the shape 2,000 × 9": raw_file(None, **{"embedding_1.weight": good[:, :9]}),
        "not a finite": raw_file(None, **{"embedding_1.weight": broken}),
        "decimal numbers": raw_file(None, **{"embedding_1.weight": good.astype(np.int64)}),
        "cannot be read": raw_file("{", **{"embedding_1.weight": good}),
        "label names": raw_file({"labelNames": "x"}, **{"embedding_1.weight": good}),
    }
    for words, content in cases.items():
        with pytest.raises(BadPackage) as error:
            read_weights(content, own)
        assert words in str(error.value), words
    objects = raw_file(None, **{"embedding_1.weight": np.array([print], dtype=object)})
    with pytest.raises(BadPackage, match="decimal numbers"):
        read_weights(objects, own)


@req("OM-03")
def test_a_file_that_grows_when_unpacked_is_refused() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        target.writestr("embedding_1.weight.npy", bytes(packages.MAX_BYTES + 1))
    assert len(buffer.getvalue()) < 100_000
    with pytest.raises(BadPackage, match="unpacked"):
        read_weights(buffer.getvalue(), DESIGNS["average"])
    with pytest.raises(BadPackage, match="larger"):
        read_weights(bytes(packages.MAX_BYTES + 1), DESIGNS["average"])


@req("OM-03", "OM-13")
def test_a_package_with_a_bad_design_is_refused() -> None:
    good = {"salt": "", "design": DESIGNS["average"].model_dump(by_alias=True)}
    unknown = json.loads(json.dumps(good))
    unknown["design"]["layers"][1]["type"] = "python"
    unfinished = json.loads(json.dumps(good))
    unfinished["design"]["layers"][1] = samples.DENSE
    assert read(raw_file(good)).design == DESIGNS["average"]
    for description in (unknown, unfinished, {}, [], "{", None):
        with pytest.raises(BadPackage):
            read(raw_file(description))


# The PyTorch code


def imported(code: str, folder: Path) -> ModuleType:
    file = folder / "model.py"
    file.write_text(code, encoding="utf-8")
    module = ModuleType("model")
    exec(compile(code, str(file), "exec"), module.__dict__)
    return module


@req("OM-17")
@pytest.mark.parametrize("name", [*DESIGNS, "text-embedding-bag", "text-cnn"])
def test_the_written_code_gives_the_same_scores(name: str, tmp_path: Path) -> None:
    if name in DESIGNS:
        trainer, template_id = trainer_for(name), OWN_DESIGN
    else:
        trainer, template_id = Trainer(name, LABELS, SETTINGS), name
    code = write_code(template_id, trainer.design)
    assert max(map(len, code.splitlines())) <= 100
    module = imported(code, tmp_path)
    result = tmp_path / "result.npz"
    result.write_bytes(write_model(trainer, template_id))
    model, labels = module.load(result)
    mine, texts = trainer.model.eval(), [*TEXTS, *read_examples(csv_file(40), "CSV").texts]
    with torch.no_grad():
        expected = mine(*mine.batch(mine.encode(texts)))
        assert torch.equal(model(*module.batch(texts)), expected)
    assert labels == LABELS
    assert [label for label, _ in module.predict(model, labels, texts)] == [
        LABELS[index] for index in expected.argmax(dim=1)
    ]
    # Weights that were prepared with the written code are accepted by the platform.
    if trainer.design:
        module.save(model, tmp_path / "weights.npz", labels)
        content = (tmp_path / "weights.npz").read_bytes()
        weights, found = read_weights(content, trainer.design)
        assert found == LABELS and set(weights) == set(trainer.parameter_names())


@req("OM-17")
def test_the_written_code_runs_as_a_program(tmp_path: Path) -> None:
    import subprocess

    trainer = trainer_for("convolution")
    (tmp_path / "model.py").write_text(write_code(OWN_DESIGN, trainer.design), encoding="utf-8")
    (tmp_path / "result.npz").write_bytes(write_model(trainer, OWN_DESIGN))
    ran = subprocess.run(
        [sys.executable, "model.py", "result.npz", "ሰላም ዓለም"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ሰላም ዓለም" in ran.stdout and any(label in ran.stdout for label in LABELS)


def test_the_largest_model_fits_into_a_package() -> None:
    assert 4 * MAX_NUMBERS < packages.MAX_BYTES
