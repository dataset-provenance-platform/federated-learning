"""The package of a researcher's own model: its design and, optionally, its starting weights.

A package is a NumPy archive (`.npz`) with a description in `model.json`. The same content always
gives the same bytes. The SHA-256 hash of those bytes is the fingerprint that an owner approves
and that the blockchain keeps. A random value inside stops anyone from guessing a design and
comparing hashes.

Reading a package never runs code: the arrays are plain numbers, and Python objects are refused.

This file is the same in both repositories, `api` and `federated-learning`. A test compares the
two copies.
"""

import hashlib
import io
import json
import zipfile
import zlib
from dataclasses import dataclass, field
from math import prod
from typing import Any

import numpy as np
from numpy.lib import format as npy
from pydantic import ValidationError

from .design import MAX_NUMBERS, ModelDesign, Shape, arrays_of, follow, output_arrays

DESCRIPTION = "model.json"
MAX_LABELS = 100
# Enough for the largest model with numbers of eight bytes, its output layer and the names.
MAX_BYTES = 8 * MAX_NUMBERS + 4_000_000
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)
_HEADERS = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}

Weights = dict[str, np.ndarray]


class BadPackage(Exception):
    """The content cannot be used. The message says why, in words for its researcher."""


@dataclass(frozen=True)
class Package:
    design: ModelDesign
    salt: str
    # Empty when the model starts from random values.
    weights: Weights = field(default_factory=dict)
    # The labels that the output layer was trained for, when the weights include one.
    label_names: list[str] | None = None


def fingerprint(package: bytes) -> str:
    return hashlib.sha256(package).hexdigest()


def archive(description: dict[str, Any], arrays: Weights) -> bytes:
    """An `.npz` file that has the same bytes whenever the content is the same."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as target:
        text = json.dumps(description, ensure_ascii=False, indent=2)
        target.writestr(zipfile.ZipInfo(DESCRIPTION, _FIXED_TIME), text.encode())
        for name, value in arrays.items():
            part = io.BytesIO()
            npy.write_array(part, value, allow_pickle=False)
            target.writestr(zipfile.ZipInfo(f"{name}.npy", _FIXED_TIME), part.getvalue())
    return buffer.getvalue()


def write(package: Package) -> bytes:
    description = {
        "format": 1,
        "salt": package.salt,
        "design": package.design.model_dump(by_alias=True),
        "labelNames": package.label_names,
    }
    return archive(description, package.weights)


def read(content: bytes) -> Package:
    """Check everything again: whoever reads a package does not rely on who wrote it."""
    with _opened(content) as source:
        description = _description(source)
        design = _design(description)
        weights, labels = _weights(source, description, design)
        return Package(design, str(description.get("salt", "")), weights, labels)


def read_weights(content: bytes, design: ModelDesign) -> tuple[Weights, list[str] | None]:
    """The starting weights in a file that a researcher uploads, and the labels they belong to.

    The output layer is used only when the file names its labels, as every result file does.
    """
    with _opened(content) as source:
        description = _description(source) if DESCRIPTION in source.namelist() else {}
        weights, labels = _weights(source, description, design)
    if not weights:
        raise BadPackage("The file holds no arrays.")
    return weights, labels


def read_result(content: bytes) -> tuple[ModelDesign, Weights, list[str] | None]:
    """The design and the trained weights in a result file of an own model."""
    package = read(content)
    return package.design, package.weights, package.label_names


def _opened(content: bytes) -> zipfile.ZipFile:
    if len(content) > MAX_BYTES:
        raise BadPackage(f"The file is larger than {MAX_BYTES // 1_000_000} MB.")
    try:
        source = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, ValueError, OSError):
        raise BadPackage("This is not a NumPy .npz file.") from None
    if sum(item.file_size for item in source.infolist()) > MAX_BYTES:
        raise BadPackage(f"The unpacked file is larger than {MAX_BYTES // 1_000_000} MB.")
    return source


def _content(source: zipfile.ZipFile, name: str) -> bytes:
    try:
        return source.read(name)
    except (zipfile.BadZipFile, zlib.error, RuntimeError, OSError, EOFError, ValueError):
        raise BadPackage(f"“{_short(name)}” in the file cannot be read.") from None


def _description(source: zipfile.ZipFile) -> dict[str, Any]:
    if DESCRIPTION not in source.namelist():
        raise BadPackage(f"The file has no description ({DESCRIPTION}).")
    try:
        description = json.loads(_content(source, DESCRIPTION))
    except (ValueError, RecursionError):
        description = None
    if not isinstance(description, dict):
        raise BadPackage(f"The description in the file ({DESCRIPTION}) cannot be read.")
    return description


def _design(description: dict[str, Any]) -> ModelDesign:
    try:
        design = ModelDesign.model_validate(description.get("design"))
    except ValidationError as error:
        place = ".".join(str(part) for part in error.errors()[0]["loc"]) or "design"
        raise BadPackage(f"The design in the file is not valid ({_short(place)}).") from None
    _, problems = follow(design)
    if problems:
        raise BadPackage(problems[0].message)
    return design


def _labels(description: dict[str, Any]) -> list[str] | None:
    labels = description.get("labelNames")
    if labels is None:
        return None
    is_list = isinstance(labels, list) and 2 <= len(labels) <= MAX_LABELS
    if not is_list or not all(isinstance(item, str) and len(item) <= 200 for item in labels):
        raise BadPackage("The label names in the file cannot be read.")
    return labels


def _weights(
    source: zipfile.ZipFile, description: dict[str, Any], design: ModelDesign
) -> tuple[Weights, list[str] | None]:
    stages, problems = follow(design)
    if problems:
        raise BadPackage(problems[0].message)
    needed = arrays_of(stages)
    names = [name.removesuffix(".npy") for name in source.namelist() if name != DESCRIPTION]
    if not names:
        return {}, None
    labels = _labels(description)
    final = output_arrays(stages, len(labels or ()))
    # Without label names, nobody can say which answer each output stands for.
    keep_output = labels is not None and final.keys() <= set(names)
    if keep_output:
        needed |= final
    extra = [name for name in names if name not in needed and name not in final]
    if extra:
        raise BadPackage(f"The file holds “{_short(extra[0])}”, which the design does not have.")
    missing = [name for name in needed if name not in names]
    if missing:
        raise BadPackage(f"The file has no array with the name “{missing[0]}”.")
    weights = {name: _array(source, name, shape) for name, shape in needed.items()}
    return weights, labels if keep_output else None


def _array(source: zipfile.ZipFile, name: str, expected: Shape) -> np.ndarray:
    """Read one array. Its description is checked before any memory is reserved for it."""
    stream = io.BytesIO(_content(source, f"{name}.npy"))
    try:
        shape, by_columns, kind = _HEADERS[npy.read_magic(stream)](stream)
    except (ValueError, KeyError, TypeError, SyntaxError, RecursionError):
        raise BadPackage(f"“{name}” is not a plain NumPy array.") from None
    if kind.kind != "f" or kind.itemsize not in (2, 4, 8):
        raise BadPackage(f"“{name}” does not hold decimal numbers of 16, 32 or 64 bits.")
    if shape != expected:
        text = f"“{name}” has the shape {_size(shape)}, but the design needs {_size(expected)}."
        raise BadPackage(text)
    data = stream.read()
    if len(data) != prod(shape) * kind.itemsize:
        raise BadPackage(f"“{name}” is not complete.")
    value = np.frombuffer(data, kind).reshape(shape, order="F" if by_columns else "C")
    with np.errstate(over="ignore"):
        value = np.ascontiguousarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise BadPackage(f"“{name}” holds a value that is not a finite number.")
    return value


def _size(shape: Shape) -> str:
    return " × ".join(f"{part:,}" for part in shape) or "of a single number"


def _short(text: str) -> str:
    return text if len(text) <= 80 else f"{text[:80]}…"
