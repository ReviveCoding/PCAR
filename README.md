# PCAR

Path-Conditioned Attention Reconciliation (PCAR) studies whether interactions between tokens improve a language model’s predictions. The PyTorch implementations let you switch off an interaction in a trained model, train a control without it, and compare the two under a fixed number of updates or a fixed time limit.

[Quick start](#quick-start) · [Experiments](#three-experiments) · [Results](#what-changes-when-training-time-is-fixed) · [Release v0.1.0](https://github.com/ReviveCoding/PCAR/releases/tag/v0.1.0) · [한국어 가이드](README_KO.md)

## What changes when training time is fixed?

In the 25-layer byte model, the centered correction lowered mean test loss slightly after 160 updates. With 4.8 seconds to train, the model without the correction had lower mean loss.

| Training budget | Centered | No correction | Seeds favoring centered |
| --- | ---: | ---: | ---: |
| 160 updates | 2.18635 | 2.18801 | 3 of 4 |
| 4.8 seconds | 2.33936 | 2.31388 | 2 of 4 |

The scores are mean negative log-likelihood (NLL) across six held-out books and four seeds. Lower is better. Within each seed, both models drew from the same ordered list of training windows.

![Change in NLL by seed. The mean difference was −0.00166 at 160 updates and +0.02548 at 4.8 seconds.](docs/budget-comparison.svg)

One run had an outsized effect on the timed mean. For seed `16319`, the centered model completed 64 updates versus 88 for the control and finished with 0.11216 higher NLL. With only four seeds, the timed results give limited evidence about which model will win on another device.

A second comparison asks whether the trained model actually used the correction. At 160 updates, disabling it in the same checkpoint increased loss in all four seeds, by 0.00563 on average. That effect was larger than the 0.00166 advantage over a separately trained control.

[Per-seed logs](PCAR_v0.1c/gpu/lm16.jsonl) · [Aggregate scores](PCAR_v0.1c/gpu/lm16_scores.csv) · [Analysis code](PCAR_v0.1c/gpu/analyze.py)

## Quick start

Use Python 3.12 in a fresh environment. From the repository root, install the versions used for the CPU checks.

```bash
python -m pip install torch==2.8.0 numpy==2.3.5 scipy==1.17.0
python -B check_release.py
```

The check runs offline after installation. It verifies the file hashes, exercises the model APIs and gradients, and recomputes tables from archived runs. A successful run ends with `Verification complete. No GPU training performed.`

### Try a controlled comparison

In v0.1b, the interaction at position $t$ multiplies a change in keys by a change in values. For each channel, the learned gain $\gamma$ scales the result.

```math
r_t = \frac{\gamma}{4} \odot (k_t-k_{t-2}) \odot (v_{t-1}-v_{t-3}), \qquad t \geq 3
```

The [implementation](PCAR_v0.1b/gpu/select15.py) computes this product as a difference of squares. The first three positions receive zero correction. Pass `intervention="none"` to disable the term while keeping the model weights and input fixed.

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

The example uses random weights. A nonzero difference shows that the term changes the logits. Measuring prediction quality requires held-out targets.

## Three experiments

| Study | Research question | Code and evidence |
| --- | --- | --- |
| [v0.1a](PCAR_v0.1a/README.md) | What can a fixed product of the previous two values add to a decoder with block memory? | [Decoder](PCAR_v0.1a/pcar.py) · [Results](PCAR_v0.1a/Research_KO.md) |
| [v0.1b](PCAR_v0.1b/README_KO.md) | Does a key–value interaction beat a sum-of-squares control or a model trained without correction? | [Byte model and Qwen readouts](PCAR_v0.1b/pcar.py) · [Results](PCAR_v0.1b/results.csv) |
| [v0.1c](PCAR_v0.1c/README_KO.md) | Does a query-gated, centered interaction help under different training budgets? How well does a learned decay retain the latest value? | [Residual modules](PCAR_v0.1c/pcar.py) · [Retrieval scores](PCAR_v0.1c/recency/confirm_summary.csv) |

The three studies share a [PyTorch backbone](pcar_common/backbone.py). The letters identify model variants bundled in a single release.

The [frozen byte model](PCAR_v0.1c/gpu/freeze16_scores.csv) gave lower loss with the sum-of-squares control than with the centered interaction. The [Qwen2.5-7B-Instruct experiments](PCAR_v0.1c/Research_KO.md) evaluated binary readouts with frozen model weights. They do not establish a general improvement in semantic reasoning.

## Reproduce and benchmark

| Command | What it checks |
| --- | --- |
| `python -B check_release.py --recency` | Repeat 60 CPU training runs and compare five retrieval tables with the archived results. |
| `python -B benchmark.py --paths --device cpu --samples 6` | Compare CPU inference paths on identical inputs. |
| `python -B benchmark.py --paths --device cuda --samples 10` | Measure GPU latency, peak temporary allocations and numerical differences. Fused paths require a compatible GPU, CUDA 12 and NVRTC. |

Use the default execution paths to reproduce the original studies. Some optional kernels change rounding or trade speed for memory. The [benchmark records](evidence/measurements.json) and [measurement guide](README_KO.md) distinguish weight storage, temporary CUDA allocations and process memory.

The [verified ZIP](https://github.com/ReviveCoding/PCAR/releases/download/v0.1.0/PCAR_v0.1abc.zip) contains 148 study files under `PCAR/`. Keep the three study directories beside `pcar_common`. The repository also includes this guide, its figure and Git configuration. Raw corpora, local caches and third-party model weights are external. The study links above describe the inputs for each replay.
