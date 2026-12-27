"""Accuracy and macro F1-score from per-label counts (FR-097)."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Counts:
    """True positives, false positives and false negatives of each label."""

    true_positives: list[int]
    false_positives: list[int]
    false_negatives: list[int]

    @classmethod
    def of(cls, expected: Sequence[int], predicted: Sequence[int], label_count: int) -> "Counts":
        right, extra, missed = ([0] * label_count for _ in range(3))
        for wanted, given in zip(expected, predicted, strict=True):
            if wanted == given:
                right[wanted] += 1
            else:
                extra[given] += 1
                missed[wanted] += 1
        return cls(right, extra, missed)

    @classmethod
    def total(cls, parts: Iterable["Counts"]) -> "Counts":
        """The sum over several clients, label by label."""
        items = list(parts)
        return cls(
            [sum(column) for column in zip(*(p.true_positives for p in items), strict=True)],
            [sum(column) for column in zip(*(p.false_positives for p in items), strict=True)],
            [sum(column) for column in zip(*(p.false_negatives for p in items), strict=True)],
        )

    @property
    def accuracy(self) -> float:
        examples = sum(self.true_positives) + sum(self.false_negatives)
        return sum(self.true_positives) / examples if examples else 0.0

    @property
    def macro_f1(self) -> float:
        """The mean F1-score of the labels that occur, each with the same weight."""
        scores = []
        for right, extra, missed in zip(
            self.true_positives, self.false_positives, self.false_negatives, strict=True
        ):
            if right + extra + missed:
                scores.append(2 * right / (2 * right + extra + missed))
        return sum(scores) / len(scores) if scores else 0.0
