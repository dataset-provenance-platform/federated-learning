"""Turns text into numbers without a word list.

Character sequences are hashed into a fixed number of buckets. Nodes therefore agree on the
input of the model without telling each other which words their datasets contain.
"""

import unicodedata
import zlib
from collections.abc import Iterable

MAX_CHARACTERS = 1_500


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())[:MAX_CHARACTERS]


def bucket(piece: str, buckets: int) -> int:
    return zlib.crc32(piece.encode()) % buckets


def character_groups(text: str, buckets: int, sizes: tuple[int, ...] = (2, 3, 4)) -> list[int]:
    """Buckets of all groups of 2 to 4 characters inside words, with word borders marked."""
    found = []
    for word in normalize(text).split(" "):
        marked = f"<{word}>"
        for size in sizes:
            found += [
                bucket(marked[start : start + size], buckets)
                for start in range(max(1, len(marked) - size + 1))
            ]
    return found


def numbered(pieces: Iterable[str], buckets: int) -> list[int]:
    """The bucket of each piece in order. Bucket 0 is kept for places without a piece."""
    return [1 + bucket(piece, buckets - 1) for piece in pieces]


def characters(text: str, buckets: int, length: int) -> list[int]:
    """The first characters in order. Bucket 0 fills up short texts."""
    found = numbered(normalize(text)[:length], buckets)
    return found + [0] * (length - len(found))
