"""Writes a model of the platform as plain PyTorch code.

A researcher needs this for two things: to use a trained result inside their own program, and to
prepare starting weights on their own computer. The written file does not need the platform.

This file is the same in both repositories, `api` and `federated-learning`. A test compares the
two copies, and another one checks that the written code gives the same answers as the platform.
"""

from collections.abc import Iterator

from . import design as parts
from .design import ModelDesign, Stage, TextSettings, follow


def write_code(template_id: str, design: ModelDesign | None = None) -> str:
    """The code of an installed template, or of a researcher's design."""
    if design is not None:
        title, constants, reading, network = _own(design)
    else:
        title, constants, reading, network = _INSTALLED[template_id]
    sections = [_HEAD.format(title=title), constants, reading, network, _TOOLS]
    return "\n\n\n".join(section.strip("\n") for section in sections) + "\n"


_HEAD = '''
"""{title}

This file works without the platform: pip install torch numpy

    python model.py result.npz "a text to classify"

In your own program:

    from model import load, predict
    model, labels = load("result.npz")
    print(predict(model, labels, ["a text to classify"]))
"""

import json
import sys
import unicodedata
import zipfile
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
'''

_CLEAN = 'clean = " ".join(unicodedata.normalize("NFC", text).lower().split())[:1_500]'

_IN_ORDER = f'''
def to_numbers(text):
    """The platform turns every text into numbers in exactly this way."""
    {_CLEAN}
    pieces = {{pieces}}
    return [1 + zlib.crc32(piece.encode()) % (ENTRIES - 1) for piece in pieces[:LENGTH]] or [0]
'''

_GROUPS = f'''
def to_numbers(text):
    """The platform turns every text into numbers in exactly this way."""
    {_CLEAN}
    numbers = []
    for word in clean.split(" "):
        marked = f"<{{{{word}}}}>"
        for size in (2, 3, 4):
            for start in range(max(1, len(marked) - size + 1)):
                piece = marked[start : start + size]
                numbers.append({{number}})
    return numbers{{cut}}
'''

_SIDE_BY_SIDE = '''
def batch(texts):
    """Texts of different lengths side by side. Zeros fill up the shorter ones."""
    rows = [torch.tensor(to_numbers(text)) for text in texts]
    return (pad_sequence(rows, batch_first=True),)
'''

_TOOLS = '''
def load(path):
    """The trained model and its labels, from a result file of the platform."""
    with zipfile.ZipFile(path) as file:
        labels = json.loads(file.read("model.json"))["labelNames"]
    model = Model(len(labels))
    with np.load(path) as arrays:
        weights = {name: torch.from_numpy(arrays[name]) for name in model.state_dict()}
    model.load_state_dict(weights)
    return model.eval(), labels


def save(model, path, labels):
    """A file that the platform accepts as starting weights. The labels are in output order."""
    with zipfile.ZipFile(path, "w") as file:
        file.writestr("model.json", json.dumps({"labelNames": labels}, ensure_ascii=False))
        for name, value in model.state_dict().items():
            with file.open(f"{name}.npy", "w") as part:
                np.lib.format.write_array(part, value.cpu().numpy(), allow_pickle=False)


@torch.no_grad()
def predict(model, labels, texts):
    """The most likely label of each text, with its share between 0 and 1."""
    shares = model(*batch(texts)).softmax(dim=1)
    return [(labels[int(row.argmax())], float(row.max())) for row in shares]


if __name__ == "__main__":
    trained, names = load(sys.argv[1])
    for given, (label, share) in zip(sys.argv[2:], predict(trained, names, sys.argv[2:])):
        print(f"{label} ({share:.0%}): {given[:60]}")
'''


# A researcher's own design


def _own(design: ModelDesign) -> tuple[str, str, str, str]:
    stages, _ = follow(design)
    text = design.text
    constants = f"ENTRIES = {text.entries:_}\nLENGTH = {text.length:_}"
    helpers = [_reading(text), _SIDE_BY_SIDE]
    kinds = {type(stage.layer) for stage in stages}
    if parts.RecurrentLayer in kinds:
        helpers.append(_RECURRENT)
    if parts.AttentionLayer in kinds:
        helpers.append(_ATTENTION)
    lines = [
        "class Model(nn.Module):",
        "    def __init__(self, label_count):",
        "        super().__init__()",
    ]
    for stage in stages:
        module = _module(stage)
        if module:
            lines.append(f"        self.{stage.name} = {module}")
    lines += [
        f"        self.output = nn.Linear({stages[-1].size}, label_count)",
        "",
        "    def forward(self, numbers):",
        "        # Shorter texts end with zeros. Those positions must not change the answer.",
        "        present = (numbers > 0).unsqueeze(2)",
        "        present[:, 0] = True",
    ]
    for stage in stages:
        lines += [f"        {line}" for line in _steps(stage)]
    lines.append("        return self.output(values)")
    reading = "\n\n\n".join(helper.strip("\n") for helper in helpers)
    return "A model designed on the platform.", constants, reading, "\n".join(lines)


def _reading(text: TextSettings) -> str:
    if text.method == "letter-groups":
        number = "1 + zlib.crc32(piece.encode()) % (ENTRIES - 1)"
        return _GROUPS.format(number=number, cut="[:LENGTH]")
    pieces = "list(clean)" if text.method == "characters" else 'clean.split(" ")'
    return _IN_ORDER.format(pieces=pieces)


def _module(stage: Stage) -> str | None:
    layer, size = stage.layer, stage.inputs
    match layer:
        case parts.EmbeddingLayer():
            return f"nn.Embedding(ENTRIES, {layer.size}, padding_idx=0)"
        case parts.PositionLayer():
            return f"nn.Embedding(LENGTH, {size})"
        case parts.ConvolutionLayer():
            widths = "".join(f"{width}, " for width in layer.widths).strip()
            return (
                "nn.ModuleList(\n"
                f'            nn.Conv1d({size}, {layer.filters}, width, padding="same")'
                f" for width in ({widths})\n        )"
            )
        case parts.RecurrentLayer():
            both = ", bidirectional=True" if layer.both_directions else ""
            return f"nn.{layer.cell.upper()}({size}, {layer.units}, batch_first=True{both})"
        case parts.AttentionLayer():
            return f"AttentionBlock({size}, {layer.heads}, {layer.units})"
        case parts.NormalizationLayer():
            return f"nn.LayerNorm({size})"
        case parts.DropoutLayer():
            return f"nn.Dropout({layer.share})"
        case parts.DenseLayer():
            return f"nn.Linear({size}, {layer.units})"
    return None


def _steps(stage: Stage) -> Iterator[str]:
    """The lines of `forward` for one layer."""
    layer, name = stage.layer, f"self.{stage.name}"
    present = " * present" if stage.length is not None else ""
    match layer:
        case parts.EmbeddingLayer():
            yield f"values = {name}(numbers) * present"
        case parts.PositionLayer():
            yield f"values = (values + {name}.weight[: values.shape[1]]) * present"
        case parts.ConvolutionLayer():
            yield f"found = [layer(values.transpose(1, 2)) for layer in {name}]"
            yield "values = torch.cat(found, dim=1).transpose(1, 2) * present"
        case parts.RecurrentLayer():
            yield f"values = in_order({name}, values, present) * present"
        case parts.AttentionLayer():
            yield f"values = {name}(values, present) * present"
        case parts.ActivationLayer():
            function = "torch.tanh" if layer.function == "tanh" else f"functional.{layer.function}"
            yield f"values = {function}(values)"
        case parts.DropoutLayer():
            yield f"values = {name}(values)"
        case parts.PoolingLayer(method="average"):
            yield "values = values.sum(dim=1) / present.sum(dim=1)"
        case parts.PoolingLayer():
            yield "values = values.masked_fill(~present, -torch.inf).amax(dim=1)"
        case _:
            yield f"values = {name}(values){present}"


_RECURRENT = '''
def in_order(network, values, present):
    """Runs a recurrent layer over the real length of each text."""
    lengths = present.sum(dim=1).flatten()
    packed = pack_padded_sequence(values, lengths, batch_first=True, enforce_sorted=False)
    answer, _ = network(packed)
    return pad_packed_sequence(answer, batch_first=True, total_length=values.shape[1])[0]
'''

_ATTENTION = '''
class AttentionBlock(nn.Module):
    """Every position looks at all others. Then a small network works on each position."""

    def __init__(self, size, heads, units):
        super().__init__()
        self.heads = heads
        self.before, self.after = nn.LayerNorm(size), nn.LayerNorm(size)
        self.mix, self.join = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.widen, self.narrow = nn.Linear(size, units), nn.Linear(units, size)

    def forward(self, values, present):
        batch, length, size = values.shape
        mixed = self.mix(self.before(values)).view(batch, length, 3, self.heads, -1)
        query, key, value = mixed.permute(2, 0, 3, 1, 4)
        seen = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=present.view(batch, 1, 1, length)
        )
        values = values + self.join(seen.transpose(1, 2).reshape(batch, length, size))
        return values + self.narrow(functional.gelu(self.widen(self.after(values))))
'''


# The installed templates

_BAG = '''
class Model(nn.Module):
    """Averages the learned values of all letter groups of a text."""

    def __init__(self, label_count):
        super().__init__()
        self.embedding = nn.EmbeddingBag(ENTRIES, 32, mode="mean")
        self.output = nn.Linear(32, label_count)

    def forward(self, numbers, starts):
        return self.output(self.embedding(numbers, starts))
'''

_BAG_BATCH = '''
def batch(texts):
    """All numbers in one row, and the place where each text starts."""
    rows = [to_numbers(text) for text in texts]
    starts = [sum(len(row) for row in rows[:index]) for index in range(len(rows))]
    return torch.tensor(sum(rows, [])), torch.tensor(starts)
'''

_CNN = '''
class Model(nn.Module):
    """Finds patterns of 3 to 5 characters anywhere in the start of a text."""

    def __init__(self, label_count):
        super().__init__()
        self.embedding = nn.Embedding(ENTRIES, 32, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(32, 48, width) for width in (3, 4, 5))
        self.output = nn.Linear(3 * 48, label_count)

    def forward(self, numbers):
        values = self.embedding(numbers).transpose(1, 2)
        found = [functional.relu(layer(values)).amax(dim=2) for layer in self.filters]
        return self.output(torch.cat(found, dim=1))
'''

_CNN_BATCH = '''
def batch(texts):
    """Every text has the same length. Zeros fill up the shorter ones."""
    rows = [to_numbers(text) for text in texts]
    return (torch.tensor([row + [0] * (LENGTH - len(row)) for row in rows]),)
'''

_INSTALLED = {
    "text-embedding-bag": (
        "The embedding-bag text classifier of the platform, version 1.0.",
        "ENTRIES = 16_384",
        _GROUPS.format(number="zlib.crc32(piece.encode()) % ENTRIES", cut="").strip("\n")
        + "\n\n"
        + _BAG_BATCH,
        _BAG,
    ),
    "text-cnn": (
        "The convolutional text classifier of the platform, version 1.0.",
        "ENTRIES = 2_048\nLENGTH = 600",
        _IN_ORDER.format(pieces="list(clean)").strip("\n") + "\n\n" + _CNN_BATCH,
        _CNN,
    ),
}
