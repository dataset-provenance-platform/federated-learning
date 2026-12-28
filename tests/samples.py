"""Generated Amharic examples and model designs for tests. No real dataset is used."""

from typing import Any

from scripts.prepare_data import to_csv
from scripts.synthetic import TOPICS, make_rows
from training.design import ModelDesign

__all__ = ["TOPICS", "csv_file", "design", "make_rows"]


def csv_file(count: int = 120, seed: int = 1) -> bytes:
    return to_csv(make_rows(count, seed))


def design(*layers: dict[str, Any], **text: Any) -> ModelDesign:
    settings = {"method": "characters", "entries": 2_000, "length": 200} | text
    return ModelDesign.model_validate({"text": settings, "layers": list(layers)})


EMBEDDING = {"type": "embedding", "size": 24}
POSITION = {"type": "position"}
CONVOLUTION = {"type": "convolution", "filters": 16, "widths": [2, 3, 4]}
GRU = {"type": "recurrent", "cell": "gru", "units": 16, "bothDirections": True}
LSTM = {"type": "recurrent", "cell": "lstm", "units": 16, "bothDirections": False}
ATTENTION = {"type": "attention", "heads": 4, "units": 48}
NORMALIZATION = {"type": "normalization"}
RELU = {"type": "activation", "function": "relu"}
GELU = {"type": "activation", "function": "gelu"}
TANH = {"type": "activation", "function": "tanh"}
DROPOUT = {"type": "dropout", "share": 0.1}
AVERAGE = {"type": "pooling", "method": "average"}
MAXIMUM = {"type": "pooling", "method": "maximum"}
DENSE = {"type": "dense", "units": 32}

# Together they use every layer, every setting that selects something, and every way to read text.
DESIGNS = {
    "average": design(EMBEDDING, AVERAGE, method="letter-groups", length=600),
    "convolution": design(EMBEDDING, CONVOLUTION, RELU, MAXIMUM, DROPOUT, DENSE, TANH),
    "gru": design(EMBEDDING, GRU, NORMALIZATION, MAXIMUM, length=100),
    "lstm": design(EMBEDDING, LSTM, DENSE, GELU, AVERAGE, method="words", length=40),
    "transformer": design(
        EMBEDDING, POSITION, ATTENTION, ATTENTION, NORMALIZATION, AVERAGE, method="words", length=40
    ),
}
