"""The two installed text classifiers (DC-7), and the way to models that researchers designed."""

from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor, nn

from training.design import ModelDesign
from training.designed import DesignedClassifier
from training.features import character_groups, characters

INITIAL_SEED = 7


class TextModel(Protocol):
    """A model that also knows how to turn text into its input."""

    def encode(self, texts: Sequence[str]) -> list[Tensor]: ...
    def batch(self, encoded: Sequence[Tensor]) -> tuple[Tensor, ...]: ...


class EmbeddingBagClassifier(nn.Module):
    """Averages the vectors of all character groups of a text."""

    BUCKETS, SIZE = 2**14, 32

    def __init__(self, label_count: int) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(self.BUCKETS, self.SIZE, mode="mean")
        self.output = nn.Linear(self.SIZE, label_count)

    def encode(self, texts: Sequence[str]) -> list[Tensor]:
        return [torch.tensor(character_groups(text, self.BUCKETS)) for text in texts]

    def batch(self, encoded: Sequence[Tensor]) -> tuple[Tensor, ...]:
        lengths = torch.tensor([0, *(len(item) for item in encoded[:-1])])
        return torch.cat(list(encoded)), lengths.cumsum(0)

    def forward(self, groups: Tensor, offsets: Tensor) -> Tensor:
        return self.output(self.embedding(groups, offsets))


class ConvolutionalClassifier(nn.Module):
    """Finds character patterns of length 3 to 5 anywhere in the start of a text."""

    BUCKETS, SIZE, FILTERS, LENGTH = 2_048, 32, 48, 600

    def __init__(self, label_count: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(self.BUCKETS, self.SIZE, padding_idx=0)
        self.filters = nn.ModuleList(
            nn.Conv1d(self.SIZE, self.FILTERS, width) for width in (3, 4, 5)
        )
        self.output = nn.Linear(3 * self.FILTERS, label_count)

    def encode(self, texts: Sequence[str]) -> list[Tensor]:
        return [torch.tensor(characters(text, self.BUCKETS, self.LENGTH)) for text in texts]

    def batch(self, encoded: Sequence[Tensor]) -> tuple[Tensor, ...]:
        return (torch.stack(list(encoded)),)

    def forward(self, text: Tensor) -> Tensor:
        embedded = self.embedding(text).transpose(1, 2)
        found = [torch.relu(layer(embedded)).amax(dim=2) for layer in self.filters]
        return self.output(torch.cat(found, dim=1))


_CLASSES: dict[str, type[nn.Module]] = {
    "text-embedding-bag": EmbeddingBagClassifier,
    "text-cnn": ConvolutionalClassifier,
}


def build(template_id: str, label_count: int, design: ModelDesign | None = None) -> nn.Module:
    """A new model. Every party starts from the same values."""
    torch.manual_seed(INITIAL_SEED)
    if design is not None:
        return DesignedClassifier(design, label_count)
    return _CLASSES[template_id](label_count)
