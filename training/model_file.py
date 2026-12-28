"""The model parameters file (FR-091): a NumPy `.npz` archive with a short description.

The same parameters always give the same bytes, so a result hash can be reproduced. The file
holds no Python objects, so opening it cannot run code: `numpy.load(path)` reads it.
"""

import io
import json
import zipfile
from typing import Any

import numpy as np

from training.catalog import TEMPLATES
from training.engine import Trainer
from training.package import DESCRIPTION, archive


def write_model(trainer: Trainer, template_id: str) -> bytes:
    description: dict[str, Any] = {
        "templateId": template_id,
        "templateVersion": TEMPLATES[template_id],
        "labelNames": trainer.label_names,
    }
    if trainer.design:
        # Its researcher can read the file without the platform, and train it further.
        description["design"] = trainer.design.model_dump(by_alias=True)
    names, values = trainer.parameter_names(), trainer.parameters()
    return archive(description, dict(zip(names, values, strict=True)))


def read_model(content: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with zipfile.ZipFile(io.BytesIO(content)) as source:
        description = json.loads(source.read(DESCRIPTION))
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files if name != DESCRIPTION}
    return description, arrays
