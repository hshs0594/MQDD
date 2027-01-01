# MQDD

**Query-Guided Multi-View Learning with Invariant–Perturbation Disentanglement for Multivariate Time Series Anomaly Detection**

MQDD predicts each observation from the preceding 99 time steps. Sensor queries summarize relationships between channels. Temporal queries then combine the summaries across time. A gated reconstruction head helps train the encoder. The anomaly score is the mean squared forecast error across channels.

## Install

Use Python 3.12. The tested environment used PyTorch 2.4.0, NumPy 1.26.4 and scikit-learn 1.5.1. For GPU training, install a CUDA-compatible PyTorch build first.

```bash
python -m pip install -r requirements.txt
```

## Data

Use the processed entity format from [MSHTrans](https://github.com/chenzl23/MSHTrans). Obtain the datasets from their providers. Each trusted `.pkl` file maps entity IDs to dictionaries with `train` and `test` arrays of shape (time, channels) and a `test_label` vector with one label per test point. A single entity can also be supplied as a numeric `.npz` with these three keys. Preserve the temporal order and original splits. Scaling uses training data only.

## Train and evaluate

Run from the repository root. This command trains all SMAP entities with the configuration in [settings.json](mqdd/settings.json).

```bash
python -m mqdd --dataset SMAP --data data/SMAP.pkl --device cuda --save-model
```

Use the matching dataset name and file for each run. Pass `--device cpu` for CPU training or `--count 1` to run only the first entity. Choose a fresh `--output` directory to repeat a run.

| Dataset | Channels | Epochs | Batch size | Training stride |
| --- | ---: | ---: | ---: | ---: |
| SWaT | 51 | 20 | 256 | 10 |
| MSL | 55 | 30 | 64 | 1 |
| SMAP | 25 | 30 | 256 | 10 |
| SMD | 38 | 20 | 64 | 10 |
| WADI | 123 | 30 | 64 | 10 |

Each entity directory contains `run.json`, `scores.npz` and, when requested, `weights.pt`. The dataset-level `summary.json` averages entity metrics with equal weights. To evaluate the first saved model on the same entity, run

```bash
python -m mqdd --dataset SMAP --data data/SMAP.pkl --device cuda --count 1 --weights outputs/SMAP/000/weights.pt --output evaluation
```

## Evaluation

Pointwise F1 and point-adjusted F1 each use the best threshold on a grid of 100 test score quantiles. Test labels are used for offline evaluation only. Average precision uses unadjusted scores. The WADI target in the reference files duplicates a sensor field, so WADI is reported separately from the four-dataset mean.

The main table uses archived scores. This release computes scores from model weights. Re-evaluation of the first SMAP checkpoint matched the earlier checkpoint replay but differed from the archived scores used for that entity.

