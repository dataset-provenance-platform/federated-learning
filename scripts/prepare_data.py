"""Creates the experiment's data: one part per node and a held-out test set.

    python -m scripts.prepare_data --folder data --source masakhanews

The Amharic part of MasakhaNEWS is downloaded once and is never committed. Without a network,
`--source auto` falls back to generated data. The parts are plain files: encrypt each one on
its node with `scripts.add_dataset` and delete the plain copy.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import httpx

from scripts.synthetic import make_rows

Rows = list[tuple[str, str]]
SOURCE = "https://raw.githubusercontent.com/masakhane-io/masakhane-news/main/data/amh"
# The files that this project was evaluated with. Other content is refused.
CHECKSUMS = {
    "train.tsv": "1c3fa347db2bc828b4d6a11ae2c796c792b3e006ed427ae6500b3d16f1d25a68",
    "test.tsv": "1a951bf2f0361b5293740109e45edf63ce11bcd9d350af5aed8dde3c8a3a6240",
}
SYNTHETIC_PER_NODE = 240
SEED = 42


def to_csv(rows: Rows) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("text", "label"))
    writer.writerows(rows)
    return buffer.getvalue().encode()


def download(name: str) -> Rows:
    response = httpx.get(f"{SOURCE}/{name}", timeout=60, follow_redirects=True)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != CHECKSUMS[name]:
        raise SystemExit(f"{name} is not the expected file. Nothing was written.")
    return parse(response.text)


def parse(text: str) -> Rows:
    """Headline and article text together form the input. The address is left out."""
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows = []
    for row in reader:
        article = " ".join(f"{row['headline']} {row['text']}".split())
        rows.append((article, row["category"].strip()))
    return rows


def divide(rows: Rows, parts: int) -> list[Rows]:
    """Equal parts with the same share of every label, and no example in two parts."""
    shuffled = list(dict.fromkeys(rows))
    random.Random(SEED).shuffle(shuffled)
    shuffled.sort(key=lambda row: row[1])
    return [shuffled[start::parts] for start in range(parts)]


def load(source: str) -> tuple[str, Rows, Rows]:
    if source != "synthetic":
        try:
            return "MasakhaNEWS, Amharic", download("train.tsv"), download("test.tsv")
        except httpx.HTTPError as error:
            if source == "masakhanews":
                raise SystemExit(f"The download failed: {type(error).__name__}") from error
            print("The download failed. Generated data is used instead.")
    return "Generated Amharic sentences", make_rows(1_300, seed=1), make_rows(360, seed=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=Path("data"))
    parser.add_argument("--parts", type=int, default=5, choices=range(3, 6))
    parser.add_argument("--source", default="auto", choices=("auto", "masakhanews", "synthetic"))
    options = parser.parse_args()

    name, training, test = load(options.source)
    # An example of the test set must not be in the training data.
    held_out = {text for text, _ in test}
    training = [row for row in training if row[0] not in held_out]
    parts = divide(training, options.parts)

    evaluation, nodes = options.folder / "evaluation", options.folder / "parts"
    evaluation.mkdir(parents=True, exist_ok=True)
    nodes.mkdir(parents=True, exist_ok=True)
    (evaluation / "train.csv").write_bytes(to_csv([row for part in parts for row in part]))
    (evaluation / "test.csv").write_bytes(to_csv(test))
    for number, part in enumerate(parts, 1):
        (nodes / f"amharic-news-{number}.csv").write_bytes(to_csv(part))
        sentences = make_rows(SYNTHETIC_PER_NODE, seed=100 + number)
        (nodes / f"generated-topics-{number}.csv").write_bytes(to_csv(sentences))
        print(f"Part {number}: {len(part)} examples")
    # Written last: this file shows that the preparation is complete.
    (evaluation / "dataset.json").write_text(json.dumps({"name": name}))
    print(f"{name}: {sum(map(len, parts))} training and {len(test)} test examples")


if __name__ == "__main__":
    main()
