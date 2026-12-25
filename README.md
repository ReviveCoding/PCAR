# PCAR

Path-Conditioned Attention Reconciliation (PCAR) models interactions between token positions in a causal language model. The three PyTorch studies compare two ways to measure its effect. One disables the interaction after training. The other trains a separate model without it, using the same input sequences and training budget.

[Quick start](#quick-start) · [Experiments](#three-experiments) · [Results](#training-budget-and-test-loss) · [Release v0.1.1](https://github.com/ReviveCoding/PCAR/releases/tag/v0.1.1) · [Study guide](GUIDE.md)

## Training budget and test loss

For the 25-layer byte model in [v0.1c](PCAR_v0.1c/Research.md), the ranking depended on the training budget. The centered interaction reduced mean test loss by 0.00166 nats per byte at 160 updates. With 4.8 seconds of training, it increased mean loss by 0.02548.

| Training budget | Centered | No correction | Seeds favoring centered |
| --- | ---: | ---: | ---: |
| 160 updates | 2.18635 | 2.18801 | 3 of 4 |
| 4.8 seconds | 2.33936 | 2.31388 | 2 of 4 |

The scores are mean negative log-likelihood (NLL) across six held-out books and four seeds. Lower is better. Within each seed, both models drew from the same ordered list of training windows.

![Change in NLL by seed. The mean difference was −0.00166 at 160 updates and +0.02548 at 4.8 seconds.](docs/budget-comparison.svg)

Seed `16319` accounts for most of the timed difference. In 4.8 seconds the centered model completed 64 updates and the control completed 88. The NLL gap for that seed was +0.11216. GPU load varied across runs, which limits comparisons of training speed.

Disabling the correction in the trained model at 160 updates increased NLL for all four seeds, by 0.00563 on average. Training the control from scratch reduced that gap to 0.00166. The [paired 95% interval](PCAR_v0.1c/Research.md#31-rankings-change-with-scale) for centered minus control was [−0.006355, +0.002892].

[Per-seed logs](PCAR_v0.1c/gpu/lm16.jsonl) · [Aggregate scores](PCAR_v0.1c/gpu/lm16_scores.csv) · [Analysis code](PCAR_v0.1c/gpu/analyze.py)

## Quick start

Use Python 3.12 in a fresh environment. From the repository root, install the versions used for the CPU checks.

```bash
python -m pip install torch==2.8.0 numpy==2.3.5 scipy==1.17.0
python -B check_release.py
```

The check runs offline after installation. It verifies the file hashes, exercises the model APIs and gradients, and recomputes tables from archived runs. A successful run ends with `Verification complete. No GPU training performed.`

### Disable the interaction at inference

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

This example measures the change in logits at random initialization. The experiments below measure loss on held-out targets.

## Three experiments

| Study | Comparison | Code and results |
| --- | --- | --- |
| [v0.1a](PCAR_v0.1a/README.md) | A product of the two previous values, a square and a mean in a decoder with two memory slots per block. | [Decoder](PCAR_v0.1a/pcar.py) · [Results](PCAR_v0.1a/Research.md) |
| [v0.1b](PCAR_v0.1b/README.md) | A key–value product, a sum of squares and a control trained without the interaction. | [Byte model and Qwen readouts](PCAR_v0.1b/pcar.py) · [Results](PCAR_v0.1b/results.csv) |
| [v0.1c](PCAR_v0.1c/README.md) | A query-gated interaction under two training budgets. A separate memory experiment measures retrieval of the latest value with and without decay. | [Residual modules](PCAR_v0.1c/pcar.py) · [Retrieval scores](PCAR_v0.1c/recency/confirm_summary.csv) |

All three byte models use the same [backbone implementation](pcar_common/backbone.py).

With the [byte model frozen](PCAR_v0.1c/gpu/freeze16_scores.csv), the sum-of-squares control had lower NLL than the centered interaction. On four new binary tasks with [frozen Qwen2.5-7B-Instruct](PCAR_v0.1c/Research.md#primary-results), the directional interaction reached 80.005% accuracy after 96 updates, compared with 80.322% for LoRA and 80.713% for temperature scaling.

## Reproduce and benchmark

| Command | What it checks |
| --- | --- |
| `python -B check_release.py --recency` | Repeat 60 CPU training runs and compare five retrieval tables with the archived results. |
| `python -B benchmark.py --paths --device cpu --samples 6` | Compare CPU inference paths on identical inputs. |
| `python -B benchmark.py --paths --device cuda --samples 10` | Measure GPU latency, peak temporary allocations and numerical differences. Fused paths require a compatible GPU, CUDA 12 and NVRTC. |

Use the default execution paths to reproduce the original studies. Some optional kernels change rounding or trade speed for memory. The [benchmark records](evidence/measurements.json) and [measurement guide](GUIDE.md) distinguish weight storage, temporary CUDA allocations and process memory.

The [research archive](https://github.com/ReviveCoding/PCAR/releases/download/v0.1.1/PCAR_v0.1abc.zip) contains 148 study files under `PCAR/`. Keep the three study directories beside `pcar_common`. The repository also includes this README, the figure and two Git configuration files. Each study README lists the external datasets and model weights needed for training.
