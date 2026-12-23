# UniMixer-V2 · PyTorch

[English](README.md) · [简体中文](README.zh-CN.md) · [arXiv:2612.34300](https://arxiv.org/abs/2612.34300)

Rank several videos in one request and predict click and like probabilities for each candidate. This PyTorch project implements [UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders](https://arxiv.org/abs/2612.34300) by Mingming Ha et al. The default model computes user features once per request. Each candidate can retrieve both the user's recent videos and the video's recent viewers.

## What's included

| CLI variant | Backbone | Which information flows between tokens? |
| --- | --- | --- |
| `base` | nUniMixer | Mix five feature tokens, including two compressed histories. |
| `seq` | nUniMixer-Seq | Also query the original events in every block. All five tokens interact per candidate. |
| `ui` | UI-nUniMixer-Seq | User tokens only read the user side. Item tokens can read both sides. |

All variants use basis-composed local and global mixing, learned residual steps and token-specific normalized SwiGLU. Use `--experts 2` for a dense routed mixture. The package includes a request generator, a [KuaiRand](https://kuairand.com/) converter, separate task towers, checkpoint selection and an offline attention report.

## Score a request

Use Python 3.11+ in the repository root. The example runs on CPU. It creates 2,048 artificial requests with chronological train, validation and test splits.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
unimixer generate --out runs/demo --count 2048
unimixer train --epochs 8 --config configs/tiny.json --data runs/demo --checkpoint runs/ui.pt
unimixer evaluate --checkpoint runs/ui.pt --input runs/demo/test.jsonl
unimixer predict --checkpoint runs/ui.pt --input examples/request.jsonl
unimixer inspect --checkpoint runs/ui.pt --input examples/request.jsonl --out runs/request.html
```

Open `runs/request.html` locally and expand any candidate. The two columns in each layer show how the video and audience queries distribute attention over the available events. Attention shows retrieval weights and does not establish causal attribution.

For the bundled [three-video request](examples/request.jsonl), the example run produced the following probabilities, rounded to four decimals.

| Video | P(click) | P(like) |
| --- | ---: | ---: |
| v7 | 0.7332 | 0.3690 |
| v24 | 0.2610 | 0.1321 |
| v1 | 0.6871 | 0.3054 |

The CLI emits one JSON object per request with `request` and `candidates`. Each entry retains its `video` ID and a `probabilities` map. Output preserves input order. To rank by click probability, sort explicitly.

```python
from pathlib import Path
from unimixer.data import read
from unimixer.engine import load_checkpoint, predict

model, vocab = load_checkpoint(Path("runs/ui.pt"))
request = read(Path("examples/request.jsonl"))
result = predict(model, vocab, request)[0]
ranked = sorted(result["candidates"], key=lambda item: -item["probabilities"]["click"])
print(ranked[0])
```

## Change the data

Each JSONL line has string IDs `request`, `user` and `tab`, an integer `time`, a `history` of earlier videos and one or more distinct `candidates`. Every candidate has a `video` ID and an `audience` of earlier viewers. Each history lists `[time, id]` pairs from oldest to newest. Empty lists are valid. Training and evaluation require a `labels` object per candidate with a binary integer for every configured task. Prediction accepts unlabeled rows.

See [data and split rules](docs/data.md) for a full labeled record, unknown IDs and time constraints. The six-task configuration accepts a local KuaiRand interaction log. Follow the [dataset terms and download instructions](https://kuairand.com/) before running the next commands.

```bash
unimixer kuairand --csv KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv \
  --limit 10000 --history 100 --out runs/kuai
unimixer train --config configs/kuairand.json --data runs/kuai --checkpoint runs/kuai.pt
unimixer evaluate --checkpoint runs/kuai.pt --input runs/kuai/test.jsonl
```

## Compare the backbones

```bash
for variant in base seq ui; do
  unimixer train --epochs 8 --config configs/tiny.json --variant "$variant" \
    --data runs/demo --checkpoint "runs/$variant.pt"
  unimixer evaluate --checkpoint "runs/$variant.pt" --input runs/demo/test.jsonl
done
```

On the generated data, the best validation checkpoints gave these test results across 1,058 candidates. The tiny configuration uses seed 17, Adam at 0.003, 32 requests per batch, two blocks and width 16. The run used Python 3.12 and PyTorch 2.15 on CPU. The epoch column identifies the checkpoint with lowest validation log loss. Parameter counts include embeddings and task towers.

| Model | Epoch | Parameters | Click AUC | Like AUC | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| nUniMixer | 8 | 26,390 | 0.8596 | 0.7876 | 0.4052 |
| nUniMixer-Seq | 7 | 45,846 | 0.7784 | 0.6989 | 0.4732 |
| UI-nUniMixer-Seq | 7 | 45,846 | 0.8053 | 0.7156 | 0.4629 |

The generator rewards matching user and video ID groups and a fixed subset of popular IDs. It creates histories from prior clicks. The target probability does not depend directly on event order, so this run cannot establish whether layer-wise sequence retrieval helps on real traffic. The converter was exercised with an artificial CSV. Full public benchmarks, scaling laws and online experiments remain outside these measurements.

## Read the implementation

1. [Pack the requests](src/unimixer/data.py) into B histories and N real candidates with an owner index.
2. [Follow the equations](docs/method.md) from [tokenization and branch sharing](src/unimixer/model.py) to [BallNorm, attention and npSwiGLU](src/unimixer/layers.py).
3. [Trace optimization and prediction](src/unimixer/engine.py) or run `python examples/score.py runs/ui.pt`.
4. [Check the math](tests/test_math.py) against a direct joint matrix product and a dense reference with triangular visibility.

```bash
python -m pip install -e '.[dev]'
ruff check src tests examples
python -m pytest -q
python -m build
```

The [MIT license](LICENSE) covers the project code. For citations see [CITATION.cff](CITATION.cff) and the [KuaiRand paper](https://doi.org/10.1145/3511808.3557624).
