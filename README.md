# Emotion-Based Music Player

Recognises the emotion on a face and uses it to choose music. Coursework for the
*Artificial Intelligence* module (MSc Artificial Intelligence), Part 1.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

## Model selection benchmark

Compares three pre-trained emotion classifiers on the 3,589 FER2013 *PrivateTest* faces.

```bash
uv run emotion-bench run                      # download (about 408 MB), measure, draw charts
uv run emotion-bench plot                     # redraw the charts from the saved results
uv run emotion-bench clean --keep "ViT-Base"  # delete the test set and the rejected models
```

| Model | Accuracy | Macro-F1 | Time per face | Memory | File |
|---|---|---|---|---|---|
| FER+ VGG13 | 57.0% | 0.479 | 5.1 ms | 101 MB | 35 MB |
| EmotiEffNet-B0 | 54.7% | 0.511 | 7.4 ms | 52 MB | 16 MB |
| **ViT-Base** (selected) | **71.9%** | **0.712** | 91.5 ms | 385 MB | 343 MB |

Measured on an Apple M3 Pro CPU with 4 threads. Full results and charts are in
[`reports/model_selection`](reports/model_selection). ViT-Base was trained on FER2013, so part of
its lead may come from familiarity with the data.

## Layout

```
src/emotion_music_player/
  emotions.py        the seven emotions used everywhere
  preprocessing.py   face crop -> network input
  classifier.py      ONNX emotion classifier
  downloads.py       pinned, checksum-verified downloads
  benchmark/         model selection: candidates, metrics, runner, charts, CLI
tests/               unit tests (no downloads needed)
reports/             results and charts used in the report
```

Downloaded models and datasets go to `models/` and `data/`, which are not committed.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```
