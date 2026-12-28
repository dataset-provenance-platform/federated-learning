"""One Compute-to-Data job: train here, report only metrics and the model (FR-089 to 091)."""

import time

from common.own_model import package_of
from common.worker import JobFailed, Worker, check_stable, run
from node_agent.vault import load_working_copy
from training.catalog import SPLIT_SEED
from training.data import UnreadableDataset, split
from training.engine import Trainer
from training.model_file import write_model


def work(worker: Worker) -> None:
    order, settings = worker.order, worker.order["hyperparameters"]
    try:
        examples = load_working_copy(order)
    except (UnreadableDataset, OSError) as error:
        raise JobFailed("the dataset could not be read", dataset_unavailable=True) from error
    training, validation = split(examples)
    own = package_of(worker.private)
    trainer = Trainer(order["templateId"], examples.label_names(), settings, own)
    training_set, validation_set = trainer.encode(training), trainer.encode(validation)
    started, last = time.perf_counter(), {}

    def after_epoch(epoch: int, seconds: float) -> None:
        nonlocal last
        score = trainer.score(validation_set)
        check_stable(score.loss)
        last = score.values()
        worker.report(
            "metrics",
            epoch=epoch,
            exampleCount=score.examples,
            durationSeconds=round(seconds, 3),
            **last,
        )

    check_stable(trainer.train(training_set, int(settings["epochs"]), SPLIT_SEED, after_epoch))
    worker.complete(
        write_model(trainer, order["templateId"]),
        last
        | {
            "trainingSeconds": round(time.perf_counter() - started, 3),
            "trainingExamples": len(training),
            "validationExamples": len(validation),
            "splitSeed": SPLIT_SEED,
        },
    )


if __name__ == "__main__":
    run(work)
