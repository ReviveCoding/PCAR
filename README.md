# PCAR

Path-Conditioned Attention Reconciliation (PCAR) tests whether multiplying features from different token positions improves next-byte prediction. These PyTorch and CUDA experiments vary the operation, the training budget and the tokens available to each model.

In a five-layer decoder, the product reduced test negative log-likelihood (NLL) by 1.69% relative to a quadratic control given the same inputs and 4.4 seconds of training. A post hoc comparison at 160 updates found 0.51% lower byte perplexity with a product in a 123M-parameter model. The longer runs left the size of the benefit uncertain.

[Quick start](#quick-start) · [Results](#training-budget-and-test-loss) · [Mathematics](#how-the-interactions-work) · [Code and data](#three-experiments) · [Release v0.1.1](https://github.com/ReviveCoding/PCAR/releases/tag/v0.1.1)

## Research brief

[PCAR Research Brief (PDF, one page)](docs/PCAR_Research_Brief.pdf) compares test loss at three training budgets and reports batch-one GPU latency and model storage. With the same inputs, active parameter count and 4.4-second training limit, PCAR reduced byte perplexity by 3.19% relative to the square control.

## Technical report

[When Do Cross-Token Products Improve Next-Byte Prediction? (PDF)](docs/PCAR_Technical_Report.pdf) · [LaTeX source](docs/PCAR_Technical_Report.tex)

The report compares two ways of measuring the contribution of a product. Switching it off in a trained six-layer model raised loss on all 14 seeds. When both models trained from scratch, only seven seeds favored the model with the product. Appendix D lists which comparisons can be recomputed from the release.

## Training budget and test loss

### Two preceding values

Let $u=v_{t-1}$ and $w=v_{t-2}$ denote the two preceding values in one channel. The [v0.1a decoder](PCAR_v0.1a/Research.md) passes $u+uw$ to local attention. The control passes $u+w^2$. Both read the same positions and have the same number of active parameters. Only the product lets the older value change the slope with respect to the newer one.

| v0.1a training budget | Product | Square | NLL reduction | Seeds favoring the product |
| --- | ---: | ---: | ---: | ---: |
| 1,536 updates | 1.88685 | 1.92023 | 1.74% | 6/6 |
| 4.4 seconds | 1.88368 | 1.91609 | 1.69% | 6/6 |

NLL is in nats per byte, averaged over six seeds and 16 windows in each of three held-out Project Gutenberg books. Lower is better. At 4.4 seconds, the product won on 43 of 48 windows after averaging over seeds. The interval for product minus square was [−0.05578, −0.01088] after adjustment for 15 comparisons.

The [alternating variant](PCAR_v0.1a/Research.md#matched-inputs-and-training-through-1536-updates) reached 1.87583 at 4.4 seconds. Its adjusted interval relative to the product included zero. The six seeds formed three pairs with reversed execution order, limiting the precision of seed-level tests.

On three other books, the reduction relative to the original HA2 was 11.15% at 768 updates and 10.40% at 2.8 seconds. Access to tokens across block boundaries also changed, so those larger gains cannot be attributed to multiplication alone.

### Early training in a 123M-parameter model

[Study v0.1b](PCAR_v0.1b/Research.md#first-160-updates-shared-by-both-gpu-experiments) adds 640 channel gains in each of six layers, or 3,840 parameters across the 25-layer C4 model. At 160 updates, the model with the product reached 2.20397 nats per byte on eight held-out books.

| Separately trained control | Control NLL | Reduction in byte perplexity | Seeds favoring PCAR |
| --- | ---: | ---: | ---: |
| C4 without the product | 2.20908 | 0.51% | 10/10 |
| C4 with a sum of squares | 2.20760 | 0.36% | 8/10 |
| Short convolution with global attention | 2.20894 | 0.50% | 9/10 |

Byte perplexity is the exponential of mean NLL. We chose the common 160-update checkpoint after both experiments and pooled [six original runs and four CUDA follow-ups](PCAR_v0.1b/results.csv). All ten seeds used the same books. The [archive](PCAR_v0.1b/README.md#retraining-the-25-layer-model) contains group means and a six-seed replay of the model with the product. The original per-seed control logs are unavailable.

At 384 updates, C4 with the product reduced NLL by 6.63% relative to the [earlier v14 model](PCAR_v0.1b/Research.md#retrained-controls). C4 without the product already achieved 97.5% of that reduction. The remaining difference was −0.00349 nats per byte (95% interval [−0.01243, +0.00366]). Under a 6.4-second limit, the fused square control beat the product on three of four seeds.

### Removing the interaction and retraining

In a [six-layer model](PCAR_v0.1c/gpu/late_cpu.csv), switching off the centered product after training raised loss on all 14 seeds. Allowing the rest of the model to adapt changed the result. Against a control trained from scratch without the product, the centered model won on 7 of 14 seeds.

The [25-layer v0.1c experiment](PCAR_v0.1c/Research.md#31-rankings-change-with-scale) used six held-out books. Both models drew from the same ordered list of training windows within each seed.

| Training budget | Centered NLL | Control NLL | Seeds favoring centered |
| --- | ---: | ---: | ---: |
| 160 updates | 2.18635 | 2.18801 | 3 of 4 |
| 4.8 seconds | 2.33936 | 2.31388 | 2 of 4 |

![Change in NLL by seed. The mean difference was −0.00166 at 160 updates and +0.02548 at 4.8 seconds.](docs/budget-comparison.svg)

GPU load varied. On seed `16319`, the centered model completed 64 updates in 4.8 seconds and the control completed 88. That seed accounts for most of the timed gap.

At 160 updates, disabling the product raised NLL by 0.00563 on average. Retraining the control reduced the gap to 0.00166. The [paired 95% interval](PCAR_v0.1c/gpu/lm16_diff.csv) for centered minus control was [−0.006355, +0.002892].

[Per-seed logs](PCAR_v0.1c/gpu/lm16.jsonl) · [Aggregate scores](PCAR_v0.1c/gpu/lm16_scores.csv) · [Analysis code](PCAR_v0.1c/gpu/analyze.py)

## How the interactions work

### What a product adds

On a rectangle of side lengths $h$ and $k$, the smallest possible worst-case error in approximating $u+uw$ by any sum $a(u)+b(w)$ is $hk/4$. The alternating sum at the four corners is zero for every additive function and $hk$ for the product model. At least one corner must therefore have error of magnitude $hk/4$ or more. Subtracting the tangent plane at the center attains the bound.

This result concerns one channel before further mixing. Two squares of mixed inputs can recover the product exactly, since $4uw=(u+w)^2-(u-w)^2$.

### Four positions per token

In [v0.1b](PCAR_v0.1b/gpu/select15.py), the correction at position $t$ multiplies a key difference by a value difference. Each channel has its own learned gain $\gamma$.

```math
r_t = \frac{\gamma}{4} \odot (k_t-k_{t-2}) \odot (v_{t-1}-v_{t-3}), \qquad t \geq 3
```

The first three positions receive zero correction. Each difference cancels a common shift in its inputs. The [centered variant](PCAR_v0.1c/Research.md#23-centering-in-linear-time) subtracts the mean of the other three positions from each selected feature and gates the product with the query. Both corrections take $O(nd)$ work for $n$ tokens of width $d$.

### Directional interactions at the final query

The [frozen Qwen experiment](PCAR_v0.1c/Research.md#24-directional-basis-and-removal-of-self-interactions-at-7b) uses a separate operator. Let $\phi$ and $\psi$ be two zero-sum vectors of weights over the prefix. For two value channels $x$ and $y$, the interaction can be evaluated directly from these weights.

```math
A=\phi\psi^\top-\psi\phi^\top, \qquad
x^\top A y=(x^\top\phi)(\psi^\top y)-(x^\top\psi)(\phi^\top y).
```

The matrix is skew-symmetric, so reversing a pair reverses the sign of its weight. The diagonal is zero, excluding self-pairs. Each row and column sums to zero, and the rank is at most two.

The [implementation](pcar_common/qwen.py) computes two weighted sums of the value vectors. It never builds the $n \times n$ matrix. At fixed width and head count, this takes linear time in prefix length for one query. Qwen still runs full attention during prefill.

## Quick start

Use Python 3.12 in a fresh environment. From the repository root, install the versions used for the CPU checks.

```bash
python -m pip install torch==2.8.0 numpy==2.3.5 scipy==1.17.0
python -B check_release.py
```

The check runs offline after installation. It verifies the file hashes, exercises the model APIs and gradients, and recomputes tables from archived runs. The final line reads `CPU checks passed.`

### Disable the interaction at inference

Pass `intervention="none"` to disable the term while keeping the model weights and input fixed.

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

The example uses random weights to show how to disable the term. The reported losses use trained models.

## Three experiments

| Study | Comparison | Code and results |
| --- | --- | --- |
| [v0.1a](PCAR_v0.1a/README.md) | A product of the two previous values, a square and a mean in a decoder with two memory slots per block. | [Decoder](PCAR_v0.1a/pcar.py) · [Results](PCAR_v0.1a/Research.md) |
| [v0.1b](PCAR_v0.1b/README.md) | A key–value product, a sum of squares and a control trained without the interaction. | [Byte model and Qwen readouts](PCAR_v0.1b/pcar.py) · [Results](PCAR_v0.1b/results.csv) |
| [v0.1c](PCAR_v0.1c/README.md) | A query-gated interaction under two training budgets. A separate memory experiment measures retrieval of the latest value with and without decay. | [Residual modules](PCAR_v0.1c/pcar.py) · [Retrieval scores](PCAR_v0.1c/recency/confirm_summary.csv) |

All three byte models use the same [backbone implementation](pcar_common/backbone.py).

## Transfer and inference cost

### Frozen models and retrieval

With the [byte model frozen](PCAR_v0.1c/gpu/freeze16_scores.csv), the sum-of-squares control had lower NLL than the centered product (2.18228 vs. 2.19101). On [512 binary questions across four tasks](PCAR_v0.1c/Research.md#primary-results) with frozen Qwen2.5-7B-Instruct, the directional readout reached 80.005% accuracy after 96 updates. Rank-one LoRA reached 80.322% and the temperature-scaled original reached 80.713%.

In a separate [synthetic memory test](PCAR_v0.1c/recency/confirm_summary.csv) at length 4,096, row-wise decay raised latest-value accuracy from 49.12% with [decay disabled](PCAR_v0.1c/recency/confirm_cut.csv) to 99.41%. A frequency baseline with decay reached 100%. This test used a standalone memory module.

### GPU inference

[Preconverting linear weights to BF16 and fusing the correction](GUIDE.md#gpu-execution-paths) reduced median forward latency from 5.035 to 3.484 ms (30.8%) for the 25-layer v0.1c byte model. The comparison used 12 paired measurements on an RTX 4090 Laptop GPU, batch size one, sequence length 512 and BF16 mixed precision on both paths.

Storage for one copy of the weights and buffers fell from 469.84 to 235.47 MiB (49.9%). The forward timings exclude setup and weight conversion. Both paths use the same model. Training time, cached decoding latency and total GPU memory use require separate measurements.

## Reproduce and benchmark

| Command | What it checks |
| --- | --- |
| `python -B check_release.py --recency` | Repeat 60 CPU training runs and compare five retrieval tables with the archived results. |
| `python -B benchmark.py --paths --device cpu --samples 6` | Compare CPU inference paths on identical inputs. |
| `python -B benchmark.py --paths --device cuda --samples 12` | Measure GPU latency, peak temporary allocations and numerical differences. Fused paths require a compatible GPU, CUDA 12 and NVRTC. |

Use the default execution paths to reproduce the original studies. Some optional kernels change rounding or trade speed for memory. The [benchmark records](evidence/measurements.json) and [measurement guide](GUIDE.md) distinguish weight storage, temporary CUDA allocations and process memory.

Extract the [research archive](https://github.com/ReviveCoding/PCAR/releases/download/v0.1.1/PCAR_v0.1abc.zip) and run the commands from `PCAR/`. The study READMEs list the datasets and model weights needed for training.
