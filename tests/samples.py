"""Generated Amharic examples for tests. No real dataset is used."""

from scripts.prepare_data import to_csv
from scripts.synthetic import TOPICS, make_rows

__all__ = ["TOPICS", "csv_file", "make_rows"]


def csv_file(count: int = 120, seed: int = 1) -> bytes:
    return to_csv(make_rows(count, seed))
