# federated-learning

Compute-to-Data and Federated Learning workflow for the **Dataset Provenance & Licensing Platform**.

This is how models are trained **without moving the data**.

- **Compute-to-Data** — after an access request is approved, training runs in the environment that holds the dataset.
- **Federated Learning** — one aggregation server coordinates three to five simulated data-owner clients. Each client trains locally and sends only model updates, which are combined with Federated Averaging.
- The researcher receives the **global model and permitted results**, never the raw training examples.

Keeping raw data local reduces exposure but does not by itself guarantee privacy; the evaluation reports which safeguards are actually in place.

## Tech stack

- Python, PyTorch on the CPU (models and centralized baseline)
- Flower (federated coordination)
- FastAPI (HTTP services)

## Scope

- One small Amharic text-classification experiment, subject to dataset availability and permission (a permitted or synthetic fallback is used otherwise).
- A centralized baseline for comparison.
- Metrics: accuracy, macro F1-score, training time, and communication volume.

## Getting started

The Docker setup in the [api](https://github.com/dataset-provenance-platform/api) repository starts
three nodes, the aggregation server and the evaluation environment. To work on this repository alone:

```bash
uv sync
uv run pytest                                    # includes real training, about a minute
uv run ruff check . && uv run ruff format --check .
uv run python -m scripts.prepare_data            # writes data/parts and data/evaluation
uv run python -m scripts.add_dataset data/parts/amharic-news-1.csv
uv run uvicorn node_agent.app:create_app --factory --port 7001
```

`.env.example` lists the settings of each service.

## How a node protects its data

- Datasets are stored encrypted with a key that only this node has.
- A job starts only with the node's API key, a job token signed by the backend, an installed
  template or an approved own model, and an approval that the node reads from the blockchain itself.
- The dataset is decrypted into a memory folder for the time of the job. It is deleted afterwards,
  and again when the agent starts.
- Each job runs in its own process, so cancelling it really stops it.
- Only model parameters and aggregate metrics leave the node.

## Researchers' own models

A researcher can train an installed template or a model of their own. An own model is a **design**: a
list of known layers with limited settings, and optionally starting weights. It is data, never code.

- `training/design.py` holds the rules. The node checks them again before every job.
- `training/designed.py` builds the network from a design. `training/pytorch_code.py` writes the same
  network as plain PyTorch code, so that a researcher can use a result without the platform.
- `training/package.py` puts a design and its starting weights into one file. The SHA-256 hash of the
  file is the fingerprint that the owner approves and the blockchain keeps.
- `common/sealing.py` encrypts the package for one service and one job. A service decrypts it in
  memory and passes it to the training process through a pipe, so it is never written to a disk. The
  trained model is encrypted for the backend before it is stored.
- The node asks the blockchain whether the owner approved exactly this model for this request.

Someone who controls the node's computer completely could still read the memory of a running job. The
rules are written down in the `docs` repository, in `own-models.md`.

`design.py`, `package.py` and `pytorch_code.py` exist in the `api` repository as well. Change both
copies together: a test in `api` compares them.

Federated Learning alone is not complete privacy: model updates can still reveal something about the
data. No extra safeguard, such as secure aggregation or differential privacy, is active, and the
results page says so.

## Structure

| Folder | Content |
|---|---|
| `node_agent` | HTTP service on each data-owner node, encrypted store, C2D and FL workers |
| `aggregation` | Flower server with weighted Federated Averaging |
| `evaluator` | Centralized baseline and scoring on the held-out test set |
| `training` | Templates, own designs, features, models and metrics that all three share |
| `common` | Job tokens, encryption between services, clock, HTTP errors, child processes |
| `scripts` | Prepares the data and adds a dataset to a node |

## Nodes on other computers

Set `FLOWER_CERTIFICATE_FILE`, `FLOWER_KEY_FILE` and `FLOWER_CA_FILE` on the aggregation server and
`FLOWER_CA_FILE` on each node, and put each node agent behind HTTPS.

## Data

The Amharic part of [MasakhaNEWS](https://github.com/masakhane-io/masakhane-news) is downloaded at
setup and never committed. Without a network, generated Amharic sentences are used. Check the license
of a dataset before you use it.

---

Part of the [Dataset Provenance & Licensing Platform](https://github.com/dataset-provenance-platform).
Team: Abel Guta, Derartu Nigatu, Eden Zewdu, Henok Asaye, Hermela Andargie, Lensa Yadesa · Advisor: Dr. Elfelious Getachew · School of Information and Technology Engineering, Addis Ababa University.
