"""Trains the centralized baseline and scores both models on one held-out set (FR-105)."""

import json
import time
from pathlib import Path

from common.worker import JobFailed, Worker, run
from evaluator.config import FL_MODEL_FILE
from training.catalog import SPLIT_SEED
from training.data import Examples, UnreadableDataset, read_examples, sample
from training.engine import Trainer
from training.model_file import read_model, write_model


def work(worker: Worker) -> None:
    order, settings = worker.order, worker.order["hyperparameters"]
    folder, labels = Path(order["dataDir"]), order["labelNames"]
    training, test = _read(folder / "train.csv", labels), _read(folder / "test.csv", labels)
    training = sample(training, order["trainingExamples"])
    description, arrays = read_model((worker.folder / FL_MODEL_FILE).read_bytes())
    if description["templateId"] != order["templateId"] or description["labelNames"] != labels:
        raise JobFailed("the trained model does not belong to this job")

    federated = Trainer(order["templateId"], labels, settings)
    federated.load([arrays[name] for name in federated.parameter_names()])
    test_set = federated.encode(test)

    # As many passes over the data as each node made in the federated job.
    baseline = Trainer(order["templateId"], labels, settings)
    training_set, epochs = (
        baseline.encode(training),
        int(settings["rounds"] * settings["localEpochs"]),
    )
    started = time.perf_counter()
    baseline.train(training_set, epochs, SPLIT_SEED)
    seconds = time.perf_counter() - started

    federated_score, baseline_score = federated.score(test_set), baseline.score(test_set)
    worker.complete(
        write_model(baseline, order["templateId"]),
        {
            "federated": federated_score.values(),
            "baseline": baseline_score.values()
            | {
                "trainingSeconds": round(seconds, 3),
                # Central training first has to copy the raw data to one place.
                "communicationBytes": sum(len(text.encode()) for text in training.texts),
            },
            "testExamples": len(test),
            "trainingExamples": len(training),
            "dataset": json.loads((folder / "dataset.json").read_text())["name"],
        },
    )


def _read(path: Path, labels: list[str]) -> Examples:
    try:
        examples = read_examples(path.read_bytes(), "CSV")
    except (UnreadableDataset, OSError) as error:
        raise JobFailed("the evaluation dataset could not be read") from error
    if examples.label_names() != labels:
        raise JobFailed("the evaluation dataset has other labels than this job")
    return examples


if __name__ == "__main__":
    run(work)
