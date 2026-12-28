"""One way to train and score a model, used by the nodes and by the baseline."""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from training import models
from training.data import Examples
from training.metrics import Counts
from training.package import Package

# Limits each correction of an own design, because deep and recurrent networks need it.
LARGEST_CORRECTION = 1.0


@dataclass(frozen=True)
class Encoded:
    """Examples in the form that a model reads."""

    inputs: list[Tensor]
    targets: list[int]

    def __len__(self) -> int:
        return len(self.inputs)


@dataclass(frozen=True)
class Score:
    counts: Counts
    loss: float
    examples: int

    def values(self) -> dict[str, float]:
        return {
            "accuracy": self.counts.accuracy,
            "macroF1": self.counts.macro_f1,
            "loss": self.loss,
        }


class Trainer:
    def __init__(
        self,
        template_id: str,
        label_names: list[str],
        settings: dict[str, Any],
        own: Package | None = None,
    ) -> None:
        torch.use_deterministic_algorithms(True)
        self.label_names = label_names
        self.design = own.design if own else None
        self.model = models.build(template_id, len(label_names), self.design)
        if own:
            self._start_from(own)
        self._batch_size = int(settings["batchSize"])
        self._learning_rate = float(settings["learningRate"])
        self._loss = nn.CrossEntropyLoss()

    def _start_from(self, own: Package) -> None:
        """Use the researcher's starting weights, and the output layer only for equal labels."""
        chosen = {
            name: torch.from_numpy(value.copy())
            for name, value in own.weights.items()
            if own.label_names == self.label_names or not name.startswith("output.")
        }
        self.model.load_state_dict(self.model.state_dict() | chosen, strict=True)

    def encode(self, examples: Examples) -> Encoded:
        positions = {name: index for index, name in enumerate(self.label_names)}
        return Encoded(
            self.model.encode(examples.texts), [positions[label] for label in examples.labels]
        )

    def train(
        self,
        examples: Encoded,
        epochs: int,
        seed: int,
        after_epoch: Callable[[int, float], None] = lambda epoch, seconds: None,
    ) -> float:
        """Train and return the mean training loss of the last epoch.

        An unstable training stops early, and its loss is not a finite number.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self._learning_rate)
        shuffler, mean_loss = random.Random(seed), 0.0
        for epoch in range(1, epochs + 1):
            started, total = time.perf_counter(), 0.0
            self.model.train()
            order = list(range(len(examples)))
            shuffler.shuffle(order)
            for start in range(0, len(order), self._batch_size):
                chosen = order[start : start + self._batch_size]
                optimizer.zero_grad()
                loss = self._loss(*self._forward(examples, chosen))
                loss.backward()
                if self.design:
                    nn.utils.clip_grad_norm_(self.model.parameters(), LARGEST_CORRECTION)
                optimizer.step()
                total += loss.item() * len(chosen)
            mean_loss = total / len(order)
            if not math.isfinite(mean_loss):
                break
            after_epoch(epoch, time.perf_counter() - started)
        return mean_loss

    @torch.no_grad()
    def score(self, examples: Encoded) -> Score:
        self.model.eval()
        predicted: list[int] = []
        total = 0.0
        for start in range(0, len(examples), 256):
            chosen = list(range(start, min(start + 256, len(examples))))
            answers, targets = self._forward(examples, chosen)
            total += self._loss(answers, targets).item() * len(chosen)
            predicted += answers.argmax(dim=1).tolist()
        counts = Counts.of(examples.targets, predicted, len(self.label_names))
        return Score(counts, total / len(examples), len(examples))

    def _forward(self, examples: Encoded, chosen: list[int]) -> tuple[Tensor, Tensor]:
        inputs = self.model.batch([examples.inputs[index] for index in chosen])
        return self.model(*inputs), torch.tensor([examples.targets[index] for index in chosen])

    # Parameters, in the fixed order of the model

    def parameters(self) -> list[np.ndarray]:
        return [value.detach().numpy().copy() for value in self.model.state_dict().values()]

    def parameter_names(self) -> list[str]:
        return list(self.model.state_dict())

    def load(self, parameters: list[np.ndarray]) -> None:
        names = self.parameter_names()
        values = {
            name: torch.from_numpy(value.copy())
            for name, value in zip(names, parameters, strict=True)
        }
        self.model.load_state_dict(values, strict=True)
