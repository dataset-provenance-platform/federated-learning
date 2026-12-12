# federated-learning

Compute-to-Data and Federated Learning workflow for the **Dataset Provenance & Licensing Platform**.

This is how models are trained **without moving the data**.

- **Compute-to-Data** — after an access request is approved, training runs in the environment that holds the dataset.
- **Federated Learning** — one aggregation server coordinates three to five simulated data-owner clients. Each client trains locally and sends only model updates, which are combined with Federated Averaging.
- The researcher receives the **global model and permitted results**, never the raw training examples.

Keeping raw data local reduces exposure but does not by itself guarantee privacy; the evaluation reports which safeguards are actually in place.

## Tech stack

- Python, PyTorch (model and centralized baseline)
- Flower (federated coordination)

## Scope

- One small Amharic text-classification experiment, subject to dataset availability and permission (a permitted or synthetic fallback is used otherwise).
- A centralized baseline for comparison.
- Metrics: accuracy, macro F1-score, training time, and communication volume.

## Getting started (planned)

Implementation is in progress. Intended steps:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# start the server, then the simulated clients
```

---

Part of the [Dataset Provenance & Licensing Platform](https://github.com/dataset-provenance-platform).
Team: Abel Guta, Derartu Nigatu, Eden Zewdu, Henok Asaye, Hermela Andargie, Lensa Yadesa · Advisor: Dr. Elfelious Getachew · School of Information and Technology Engineering, Addis Ababa University.
