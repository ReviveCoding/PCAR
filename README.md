# PCAR

Path-Conditioned Attention Reconciliation (PCAR) is a set of PyTorch experiments on a question about causal attention. When a model reads two earlier tokens, does their interaction improve the next prediction beyond what it can learn from each token separately?

The three studies below vary how a model constructs and uses that interaction. You can switch off a correction while holding the weights fixed, compare separately trained controls, and check what changes when the training budget is measured in seconds.

[Release v0.1.0](https://github.com/ReviveCoding/PCAR/releases/tag/v0.1.0) · [한국어 연구 및 실행 안내](README_KO.md) · [Measurement records](evidence/measurements.json)

## Choose an experiment

| Study | What changes | Start here |
| --- | --- | --- |
| v0.1a | A fixed product of two previous value vectors augments the local value. The middle layer can read two slots from each completed block. | [Decoder](PCAR_v0.1a/pcar.py) · [Study notes](PCAR_v0.1a/Research_KO.md) |
| v0.1b | A four-position mixer adds a key–value interaction. Paired differences, sums of squares, and a disabled correction provide controls. | [Byte model and Qwen readouts](PCAR_v0.1b/pcar.py) · [Experiments](PCAR_v0.1b/README_KO.md) |
| v0.1c | A query gates a centered interaction. Separate experiments test order-sensitive retrieval and final-query corrections on a frozen language model. | [Residual modules](PCAR_v0.1c/pcar.py) · [Experiments](PCAR_v0.1c/README_KO.md) |

The letters identify research variants. The GitHub tag covers all three. The shared [backbone](pcar_common/backbone.py) preserves the layer definitions and initialization used in the studies.

## Run a CPU check

From the repository root, use a Python 3.12 environment. The CPU checks were tested with PyTorch 2.8.0, NumPy 2.3.5 and SciPy 1.17.0.

```bash
python -m pip install torch==2.8.0 numpy==2.3.5 scipy==1.17.0
python -B check_release.py
```

The check verifies the release manifest, exercises the model APIs and gradients, and recomputes tables from the archived runs. It runs offline once the dependencies are installed. A successful run ends with `Verification complete. No GPU training performed.`

## Isolate one interaction

This example runs both paths on the same randomly initialized model and the same bytes. It measures a change in logits. To measure prediction quality, use held-out examples and the controls in the study reports.

```python
import torch
from pcar_common import load_version

torch.manual_seed(7)
b = load_version("b")
model = b.ByteLM(width=128, depth=4, mode="c4/pair").eval()
ids = torch.tensor([list(b"relations between tokens")])

with torch.inference_mode():
    full = model(ids)
    off = model(ids, intervention="none")

print(full.shape)  # torch.Size([1, 24, 256])
print((full - off).abs().mean().item())
```

## Why the budget matters

In the [25-layer byte model experiment](PCAR_v0.1c/gpu/lm16_scores.csv), the ranking changed with the budget. Each entry is mean negative log-likelihood across four seeds. Lower is better.

| Training budget | Centered correction | No correction |
| --- | ---: | ---: |
| 160 optimizer updates | 2.18635 | 2.18801 |
| 4.8 seconds | 2.33936 | 2.31388 |

The small advantage at 160 updates reversed under the time limit. In a separate [frozen-backbone comparison](PCAR_v0.1c/gpu/freeze16_scores.csv), the sum-of-squares control also outperformed the centered correction. The [Qwen evaluations](PCAR_v0.1c/Research_KO.md) use a frozen Qwen2.5-7B-Instruct model and binary readouts. These experiments do not establish a general improvement in semantic reasoning.

## Reproduce and benchmark

| Command | Scope |
| --- | --- |
| `python -B check_release.py --recency` | Repeat the 60 CPU training runs for the recency experiments and compare the output tables. |
| `python -B benchmark.py --paths --device cpu --samples 6` | Compare CPU inference options on identical inputs. |
| `python -B benchmark.py --paths --device cuda --samples 10` | Compare CUDA execution paths, including fused kernels and BF16 inference copies. Requires a compatible GPU, CUDA 12 and NVRTC. |

Use the default numerical paths for historical comparisons. Some optional paths change rounding or trade latency for memory. The [measurement notes](README_KO.md) distinguish model storage, peak temporary allocation, process memory and timing. Timings depend on the device and competing workloads.

The [release archive](https://github.com/ReviveCoding/PCAR/releases/download/v0.1.0/PCAR_v0.1abc.zip) contains the 148 verified study files under `PCAR/`. The repository adds this English guide and Git configuration. Raw corpora, local input caches and third-party model weights are external. For runs that require them, follow the study-specific instructions for [a](PCAR_v0.1a/README.md), [b](PCAR_v0.1b/README_KO.md) or [c](PCAR_v0.1c/README_KO.md). Keep the three study directories and `pcar_common` together.
