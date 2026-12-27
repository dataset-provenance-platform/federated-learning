"""Datasets on the owner's node, encrypted with AES-256-GCM.

Each dataset is a pair of files: `<handle>.enc` holds the encrypted data, `<handle>.json` the
facts that the platform may know. The facts are authenticated together with the data, so
neither can be exchanged without being noticed.
"""

import hashlib
import json
import re
import secrets
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from training.data import FORMATS, Examples, UnreadableDataset, read_examples

NONCE_BYTES = 12
HANDLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


class DatasetUnavailable(Exception):
    pass


class Vault:
    def __init__(self, folder: Path, key: bytes) -> None:
        self._folder = folder
        self._cipher = AESGCM(key)

    def add(self, handle: str, content: bytes) -> dict[str, Any]:
        """Check a plain dataset file, then store it encrypted."""
        file_format = FORMATS.get(Path(handle).suffix.lower())
        if not HANDLE.fullmatch(handle) or file_format is None:
            raise UnreadableDataset("Use a simple file name that ends in .csv or .jsonl")
        examples = read_examples(content, file_format)
        facts = {
            "handle": handle,
            "format": file_format,
            "fileSizeBytes": len(content),
            "exampleCount": len(examples),
            "labelNames": examples.label_names(),
            "fileHash": hashlib.sha256(content).hexdigest(),
        }
        nonce = secrets.token_bytes(NONCE_BYTES)
        sealed = nonce + self._cipher.encrypt(nonce, content, _canonical(facts))
        self._folder.mkdir(parents=True, exist_ok=True)
        (self._folder / f"{handle}.enc").write_bytes(sealed)
        (self._folder / f"{handle}.json").write_text(json.dumps(facts, ensure_ascii=False))
        return facts

    def list(self) -> list[dict[str, Any]]:
        """The facts of every dataset. Nothing is decrypted."""
        found = []
        for path in sorted(self._folder.glob("*.json")):
            if (self._folder / f"{path.stem}.enc").exists():
                found.append(json.loads(path.read_text(encoding="utf-8")))
        return found

    def facts(self, handle: str) -> dict[str, Any] | None:
        return next((item for item in self.list() if item["handle"] == handle), None)

    def open(self, handle: str) -> bytes:
        facts = self.facts(handle)
        if facts is None:
            raise DatasetUnavailable("The dataset is not on this node")
        try:
            sealed = (self._folder / f"{handle}.enc").read_bytes()
            nonce, content = sealed[:NONCE_BYTES], sealed[NONCE_BYTES:]
            return self._cipher.decrypt(nonce, content, _canonical(facts))
        except (OSError, InvalidTag, ValueError) as error:
            raise DatasetUnavailable("The dataset could not be opened on the node") from error


def load_working_copy(order: dict[str, Any]) -> Examples:
    """Read the decrypted copy that the agent made for the current job."""
    return read_examples(Path(order["workingCopy"]).read_bytes(), order["format"])


def _canonical(facts: dict[str, Any]) -> bytes:
    return json.dumps(facts, sort_keys=True, ensure_ascii=False).encode()
