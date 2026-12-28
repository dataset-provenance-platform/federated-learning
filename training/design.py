"""The design of a researcher's own model: how it reads a text, and a list of layers.

A design is data, never program code. Only the layers below exist, and every setting has limits.
A node can therefore build the network itself, and knows its size before it starts to train.

The backend checks a design when it is saved, and every node checks it again. This file is the
same in both repositories, `api` and `federated-learning`. A test compares the two copies.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import prod
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

MAX_LAYERS = 16
# Learned numbers of all layers together. Four bytes each, so a model file has at most 8 MB.
MAX_NUMBERS = 2_000_000
# Intermediate results for one text. A training step holds them for up to 128 texts at once,
# so this limit keeps the training process below about 1 GB of memory.
MAX_VALUES = 250_000
# How many pieces of one text a model can read. Texts are cut after 1,500 characters.
MAX_LENGTH = {"characters": 1_500, "words": 750, "letter-groups": 4_500}

Size = Annotated[int, Field(ge=4, le=256)]
Width = Annotated[int, Field(ge=1, le=15)]
Shape = tuple[int, ...]


class Part(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid", strict=True, frozen=True
    )


class TextSettings(Part):
    """How a text becomes a row of whole numbers."""

    method: Literal["characters", "words", "letter-groups"]
    entries: int = Field(ge=64, le=50_000, description="Different numbers that a piece can get")
    length: int = Field(ge=16, le=4_500, description="Pieces that are read from each text")


class EmbeddingLayer(Part):
    """Gives every number of the text a row of learned values."""

    type: Literal["embedding"]
    size: Size


class PositionLayer(Part):
    """Adds learned values that tell the model where in the text a piece stands."""

    type: Literal["position"]


class ConvolutionLayer(Part):
    """Looks for patterns of a few neighbouring pieces, with one group of filters per width."""

    type: Literal["convolution"]
    filters: Size
    widths: list[Width] = Field(min_length=1, max_length=4)


class RecurrentLayer(Part):
    """Reads the text in order and remembers what came before."""

    type: Literal["recurrent"]
    cell: Literal["gru", "lstm"]
    units: Size
    both_directions: bool


class AttentionLayer(Part):
    """Lets every piece of the text look at all others: one transformer encoder block."""

    type: Literal["attention"]
    heads: int = Field(ge=1, le=8)
    units: int = Field(ge=8, le=1_024, description="Width of the small network inside the block")


class NormalizationLayer(Part):
    """Keeps the values in a steady range, which makes deep designs easier to train."""

    type: Literal["normalization"]


class ActivationLayer(Part):
    """Bends the values, so that the next layer can learn more than straight lines."""

    type: Literal["activation"]
    function: Literal["relu", "gelu", "tanh"]


class DropoutLayer(Part):
    """Hides some values at random during training, against learning by heart."""

    type: Literal["dropout"]
    share: float = Field(ge=0.05, le=0.8)


class PoolingLayer(Part):
    """Combines all positions of the text into one row."""

    type: Literal["pooling"]
    method: Literal["average", "maximum"]


class DenseLayer(Part):
    """Connects every value with every unit."""

    type: Literal["dense"]
    units: int = Field(ge=2, le=512)


Layer = Annotated[
    EmbeddingLayer
    | PositionLayer
    | ConvolutionLayer
    | RecurrentLayer
    | AttentionLayer
    | NormalizationLayer
    | ActivationLayer
    | DropoutLayer
    | PoolingLayer
    | DenseLayer,
    Field(discriminator="type"),
]


class ModelDesign(Part):
    """The output layer is not listed: it follows from the labels of the dataset."""

    text: TextSettings
    layers: list[Layer] = Field(min_length=2, max_length=MAX_LAYERS)


@dataclass(frozen=True)
class Stage:
    """A layer inside its design: what reaches it, what leaves it, and what it learns."""

    # Also the name of the layer in the network and in the model file, such as "dense_4".
    name: str
    layer: Layer
    inputs: int
    # Positions of the text after this layer. None once pooling has combined them.
    length: int | None
    size: int
    arrays: dict[str, Shape]
    # Intermediate results that training has to keep for one text
    values: int

    @property
    def numbers(self) -> int:
        return sum(prod(shape) for shape in self.arrays.values())


@dataclass(frozen=True)
class Problem:
    """Why a design cannot work, and the place in the design."""

    place: str
    message: str


def follow(design: ModelDesign) -> tuple[list[Stage], list[Problem]]:
    """Send one text through the layers. Without problems, the design can be trained."""
    stages: list[Stage] = []
    problems: list[Problem] = []
    method, length = design.text.method, design.text.length
    if length > MAX_LENGTH[method]:
        limit = f"Enter {MAX_LENGTH[method]:,} or less. A text has no more {_PIECES[method]}."
        problems.append(Problem("text.length", limit))
    positions: int | None = length
    size = 0
    for index, layer in enumerate(design.layers):
        problem = _misplaced(index, layer, positions, size)
        if problem:
            problems.append(Problem(f"layers.{index}", problem))
            continue
        stage = _stage(f"{layer.type}_{index + 1}", layer, positions, size, design.text)
        stages.append(stage)
        positions, size = stage.length, stage.size
    if not problems and positions is not None:
        problems.append(
            Problem(
                "layers",
                "Add a pooling layer. It combines the positions of a text into one row, "
                "which the output layer needs.",
            )
        )
    numbers = sum(stage.numbers for stage in stages)
    if numbers > MAX_NUMBERS:
        text = f"The layers learn {numbers:,} numbers. The limit is {MAX_NUMBERS:,}."
        problems.append(Problem("layers", text))
    values = sum(stage.values for stage in stages)
    if values > MAX_VALUES:
        text = (
            f"The layers need {values:,} intermediate results for one text. The limit is "
            f"{MAX_VALUES:,}. Read fewer pieces of each text, or use smaller layers."
        )
        problems.append(Problem("layers", text))
    return stages, problems


def arrays_of(stages: list[Stage]) -> dict[str, Shape]:
    """Name and shape of everything that the listed layers learn."""
    return {
        f"{stage.name}.{name}": shape for stage in stages for name, shape in stage.arrays.items()
    }


def output_arrays(stages: list[Stage], label_count: int) -> dict[str, Shape]:
    return {"output.weight": (label_count, stages[-1].size), "output.bias": (label_count,)}


_PIECES = {"characters": "characters", "words": "words", "letter-groups": "letter groups"}
_NEEDS_POSITIONS = (PositionLayer, ConvolutionLayer, RecurrentLayer, AttentionLayer)


def _misplaced(index: int, layer: Layer, positions: int | None, size: int) -> str | None:
    if index == 0 and not isinstance(layer, EmbeddingLayer):
        return "Start with an embedding layer. It turns the text into values that can be learned."
    if index > 0 and isinstance(layer, EmbeddingLayer):
        return "Only the first layer can be an embedding."
    if positions is None and isinstance(layer, PoolingLayer):
        return "The positions are already combined. Use one pooling layer."
    if positions is None and isinstance(layer, _NEEDS_POSITIONS):
        return "This layer works on the positions of the text. Put it before the pooling layer."
    if isinstance(layer, AttentionLayer) and size % layer.heads:
        return f"{size} values for each position cannot be divided among {layer.heads} heads."
    return None


def _stage(
    name: str, layer: Layer, positions: int | None, inputs: int, text: TextSettings
) -> Stage:
    rows = positions or 1
    length, size, arrays, values = positions, inputs, {}, rows * inputs
    match layer:
        case EmbeddingLayer():
            size = layer.size
            arrays, values = {"weight": (text.entries, size)}, rows * size
        case PositionLayer():
            arrays = {"weight": (rows, inputs)}
        case ConvolutionLayer():
            size = layer.filters * len(layer.widths)
            arrays = dict(_convolution_arrays(layer, inputs))
            values = rows * size
        case RecurrentLayer():
            size = layer.units * (2 if layer.both_directions else 1)
            arrays = dict(_recurrent_arrays(layer, inputs))
            values = rows * size * (_GATES[layer.cell] + 1)
        case AttentionLayer():
            arrays = _attention_arrays(layer, inputs)
            values = layer.heads * rows**2 + rows * (6 * inputs + 2 * layer.units)
        case NormalizationLayer():
            arrays = {"weight": (inputs,), "bias": (inputs,)}
        case PoolingLayer():
            length, values = None, inputs
        case DenseLayer():
            size = layer.units
            arrays, values = {"weight": (size, inputs), "bias": (size,)}, rows * size
    return Stage(name, layer, inputs, length, size, arrays, values)


_GATES = {"gru": 3, "lstm": 4}


def _convolution_arrays(layer: ConvolutionLayer, inputs: int) -> Iterator[tuple[str, Shape]]:
    for index, width in enumerate(layer.widths):
        yield f"{index}.weight", (layer.filters, inputs, width)
        yield f"{index}.bias", (layer.filters,)


def _recurrent_arrays(layer: RecurrentLayer, inputs: int) -> Iterator[tuple[str, Shape]]:
    """Names and shapes as PyTorch uses them for a GRU or an LSTM with one layer."""
    rows = _GATES[layer.cell] * layer.units
    for direction in ("", "_reverse") if layer.both_directions else ("",):
        yield f"weight_ih_l0{direction}", (rows, inputs)
        yield f"weight_hh_l0{direction}", (rows, layer.units)
        yield f"bias_ih_l0{direction}", (rows,)
        yield f"bias_hh_l0{direction}", (rows,)


def _attention_arrays(layer: AttentionLayer, size: int) -> dict[str, Shape]:
    return {
        "before.weight": (size,),
        "before.bias": (size,),
        "after.weight": (size,),
        "after.bias": (size,),
        "mix.weight": (3 * size, size),
        "mix.bias": (3 * size,),
        "join.weight": (size, size),
        "join.bias": (size,),
        "widen.weight": (layer.units, size),
        "widen.bias": (layer.units,),
        "narrow.weight": (size, layer.units),
        "narrow.bias": (size,),
    }
