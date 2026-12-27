"""Encrypts a dataset file into this node's store. Run it on the node.

    python -m scripts.add_dataset news.csv

It reads DATASET_DIR and DATASET_KEY from the node's settings. The plain file is not changed;
delete it when the dataset is listed.
"""

import argparse
from pathlib import Path

from node_agent.config import NodeSettings
from node_agent.vault import Vault
from training.data import UnreadableDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", type=Path, nargs="+")
    options = parser.parse_args()
    settings = NodeSettings()  # type: ignore[call-arg]
    vault = Vault(settings.dataset_dir, settings.dataset_key_bytes())
    for file in options.files:
        try:
            facts = vault.add(file.name, file.read_bytes())
        except UnreadableDataset as error:
            raise SystemExit(f"{file.name}: {error}") from None
        print(f"{facts['handle']}: {facts['exampleCount']} examples, labels {facts['labelNames']}")


if __name__ == "__main__":
    main()
