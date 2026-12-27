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

DESCRIPTION = "model.json"
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def write_model(trainer: Trainer, template_id: str) -> bytes:
    description = {
        "templateId": template_id,
        "templateVersion": TEMPLATES[template_id],
        "labelNames": trainer.label_names,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        _add(archive, DESCRIPTION, json.dumps(description, ensure_ascii=False, indent=2).encode())
        for name, value in zip(trainer.parameter_names(), trainer.parameters(), strict=True):
            part = io.BytesIO()
            np.lib.format.write_array(part, value, allow_pickle=False)
            _add(archive, f"{name}.npy", part.getvalue())
    return buffer.getvalue()


def _add(archive: zipfile.ZipFile, name: str, content: bytes) -> None:
    archive.writestr(zipfile.ZipInfo(name, _FIXED_TIME), content)


def read_model(content: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        description = json.loads(archive.read(DESCRIPTION))
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files if name != DESCRIPTION}
    return description, arrays
