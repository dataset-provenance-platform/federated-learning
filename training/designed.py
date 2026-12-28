"""Builds the network of a researcher's own model from its design.

Nothing that a researcher wrote is executed: each layer of the design selects one of the classes
below. `training/pytorch_code.py` writes the same network as readable code, and a test compares
the two.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from training import design as parts
from training.design import ModelDesign, Stage, TextSettings, follow
from training.features import character_groups, normalize, numbered

_ACTIVATIONS = {"relu": torch.relu, "gelu": functional.gelu, "tanh": torch.tanh}


def to_numbers(text: str, settings: TextSettings) -> list[int]:
    """The first pieces of a text as numbers from 1. Zero means that there is no piece."""
    if settings.method == "letter-groups":
        found = [1 + item for item in character_groups(text, settings.entries - 1)]
        return found[: settings.length]
    clean = normalize(text)
    pieces = list(clean) if settings.method == "characters" else clean.split(" ")
    # An empty text has no characters, but the network needs one position.
    return numbered(pieces[: settings.length], settings.entries) or [0]


class AttentionBlock(nn.Module):
    """Every position looks at all others. Then a small network works on each position."""

    def __init__(self, size: int, heads: int, units: int) -> None:
        super().__init__()
        self.heads = heads
        self.before, self.after = nn.LayerNorm(size), nn.LayerNorm(size)
        self.mix, self.join = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.widen, self.narrow = nn.Linear(size, units), nn.Linear(units, size)

    def forward(self, values: Tensor, present: Tensor) -> Tensor:
        batch, length, size = values.shape
        mixed = self.mix(self.before(values)).view(batch, length, 3, self.heads, -1)
        query, key, value = mixed.permute(2, 0, 3, 1, 4)
        seen = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=present.view(batch, 1, 1, length)
        )
        values = values + self.join(seen.transpose(1, 2).reshape(batch, length, size))
        return values + self.narrow(functional.gelu(self.widen(self.after(values))))


class DesignedClassifier(nn.Module):
    """The layers of a design, followed by one output for each label."""

    def __init__(self, design: ModelDesign, label_count: int) -> None:
        super().__init__()
        self._text = design.text
        self._stages, problems = follow(design)
        if problems:
            raise ValueError(problems[0].message)
        for stage in self._stages:
            module = _module(stage, design.text)
            if module is not None:
                self.add_module(stage.name, module)
        self.output = nn.Linear(self._stages[-1].size, label_count)

    def encode(self, texts: Sequence[str]) -> list[Tensor]:
        return [torch.tensor(to_numbers(text, self._text)) for text in texts]

    def batch(self, encoded: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """Texts of different lengths side by side. Zeros fill up the shorter ones."""
        return (pad_sequence(list(encoded), batch_first=True),)

    def forward(self, numbers: Tensor) -> Tensor:
        present = (numbers > 0).unsqueeze(2)
        present[:, 0] = True
        values = numbers
        for stage in self._stages:
            values = self._apply(stage, values, present)
            if values.dim() == 3:
                # Without this, the result for a text would depend on the others beside it.
                values = values * present
        return self.output(values)

    def _apply(self, stage: Stage, values: Tensor, present: Tensor) -> Tensor:
        match stage.layer:
            case parts.PositionLayer():
                return values + self.get_submodule(stage.name).weight[: values.shape[1]]
            case parts.ConvolutionLayer():
                columns = values.transpose(1, 2)
                found = [layer(columns) for layer in self.get_submodule(stage.name)]
                return torch.cat(found, dim=1).transpose(1, 2)
            case parts.RecurrentLayer():
                return _in_order(self.get_submodule(stage.name), values, present)
            case parts.AttentionLayer():
                return self.get_submodule(stage.name)(values, present)
            case parts.ActivationLayer():
                return _ACTIVATIONS[stage.layer.function](values)
            case parts.PoolingLayer():
                if stage.layer.method == "average":
                    return values.sum(dim=1) / present.sum(dim=1)
                return values.masked_fill(~present, -torch.inf).amax(dim=1)
            case _:
                return self.get_submodule(stage.name)(values)


def _module(stage: Stage, text: TextSettings) -> nn.Module | None:
    """The class that learns or changes values for one layer. None when a function is enough."""
    layer, size = stage.layer, stage.inputs
    match layer:
        case parts.EmbeddingLayer():
            return nn.Embedding(text.entries, layer.size, padding_idx=0)
        case parts.PositionLayer():
            return nn.Embedding(text.length, size)
        case parts.ConvolutionLayer():
            return nn.ModuleList(
                nn.Conv1d(size, layer.filters, width, padding="same") for width in layer.widths
            )
        case parts.RecurrentLayer():
            kind = nn.GRU if layer.cell == "gru" else nn.LSTM
            return kind(size, layer.units, batch_first=True, bidirectional=layer.both_directions)
        case parts.AttentionLayer():
            return AttentionBlock(size, layer.heads, layer.units)
        case parts.NormalizationLayer():
            return nn.LayerNorm(size)
        case parts.DropoutLayer():
            return nn.Dropout(layer.share)
        case parts.DenseLayer():
            return nn.Linear(size, layer.units)
    return None


def _in_order(network: nn.Module, values: Tensor, present: Tensor) -> Tensor:
    """Run a recurrent layer over the real length of each text, in both directions."""
    lengths = present.sum(dim=1).flatten()
    packed = pack_padded_sequence(values, lengths, batch_first=True, enforce_sorted=False)
    answer, _ = network(packed)
    return pad_packed_sequence(answer, batch_first=True, total_length=values.shape[1])[0]
