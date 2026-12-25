# PCAR v0.1a

[Research report](Research.md) · [Study guide](../GUIDE.md)

The decoder combines the two preceding value vectors before local attention. The archived runs call this variant `p112b_skey` (PCAR v10 V). The [decoder](pcar.py) calls `fixed_values` directly.

```math
w_t = v_{t-1} + v_{t-1} \odot v_{t-2}.
```

Values before the start of a document are zero. History carries across block boundaries. Only causal attention within a 32-token block uses $w_t$. The remote path reads the last two unmodified key and value pairs from the preceding block. The middle layer reads those pairs from all earlier blocks. At zero-based position j within a block, the remote weight is 1/(2+j). The first block uses only the local path. The middle layer makes the full model superlinear in context length.

## Setup and training

Run the offline tests in this directory with Python 3.10 or later. The shared `pcar_common` package must be one directory above it.

```sh
python -m pip install -r requirements.txt
```

Training requires the [source texts](#verify-source-texts) listed below. Each command writes a checkpoint for one seed.

```sh
python -B test.py
python -B train.py --suite short --seed 10529 --steps 768 --out short.pt
python -B train.py --suite long --seed 10601 --steps 1536 --out long.pt
```

The default input directory is `../inputs`. Override it with `PCAR_INPUTS` or `--books`. Save the original Project Gutenberg texts as `book1661.bin` and so on. The URL pattern is `https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt`. The original SHA-256 digests are in `evidence.json`. The loader reconstructs the original edition of book 1342 in memory and leaves the shared file unchanged.

## Verify source texts

A reissue of Project Gutenberg book 1342 added an HTML ISBN line to the header and changed three parts of the standard footer. The shared edition has 772,479 bytes and the experimental edition has 772,386. After verifying the shared file's SHA-256, the loader removes only the ISBN line and restores the common footer from a verified contemporary copy of book 1661. It keeps the boundary lines containing the title from book 1342. The resulting file matches the original full-file SHA-256 exactly. Providing the original edition skips restoration. The loader rejects unknown editions.

| Verified input | SHA-256 |
| --- | --- |
| Book 1342, shared copy | db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883 |
| Book 1342, original experiment | 3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75 |
| Training body shared by both copies, 752,487 bytes | 43d21a8bff4828ff7bf966f928187b6885a0ed50abd16433bc41d7d73740021c |

Training uses the bytes from the line after the start marker to just before the end marker. The first command verifies all nine inputs and the sampled training windows for each seed. The next two commands retrain with CUDA Graphs to the original fixed update counts and to the counts reached under the historical time limits. They compare each evaluation window. They do not measure timed throughput. The test environment was Windows, RTX 4090 Laptop and PyTorch 2.7.1+cu126. The absolute NLL tolerance per window is 0.000001 because the original logs used six decimal places.

```sh
python -B inputs.py
python -B replay.py ../replay_a.jsonl
python -B score.py ../replay_a.jsonl
```

| Purpose | Book IDs |
| --- | --- |
| Shared training | 1661, 2701, 1342 |
| Short evaluation | 76, 120, 174 |
| Long evaluation | 46, 514, 1184 |

Use `--skip-eval` for training without the evaluation books. The default model has width 192, five layers and three heads. Each batch contains two sequences of 256 bytes. AdamW uses a peak learning rate of 0.0014, a 64-step warmup and a gradient norm limit of 2.

```python
import torch
from pcar import LM, Decoder

model = LM().eval()
model.load_state_dict(torch.load("short.pt", map_location="cpu", weights_only=True))
decoder = Decoder(model, torch.tensor([list(b"Hello")]))
next_byte = decoder.logits.argmax(-1)
following_logits = decoder.step(next_byte)
```

Supply one unpadded document per row and start a fresh `Decoder` for each document. When importing old checkpoints, omit only the unused g and mix parameters in each layer. The parameter count fell from 2,265,306 to 2,265,216.

## Archived measurements

`evidence.json` records hashes of the inputs, code, logs and sampled windows, the random seeds and the negative log-likelihood for each evaluation window. Each result averages six seeds, three books and 16 windows per book. Lower values in nats per byte are better.

| Study | 768 steps | 1,536 steps | Original time limit | Last measurement within limit |
| --- | ---: | ---: | ---: | ---: |
| short | 1.880220 | N/A | 2.8 s | 1.803799 |
| long | 2.011921 | 1.886849 | 4.4 s | 1.883684 |

The timed measurements came from earlier CUDA Graph runs on an RTX 4090 Laptop GPU with PyTorch 2.7.1+cu126. This release provides fixed-step training only. CPU runs use FP32 and CUDA runs use BF16 mixed precision. The two rows report next-byte prediction on different sets of books.

We compared the shared implementation with the original decoder on CPU at lengths 1, 31, 32, 33, 64, 65, 101 and 256 with seed 10529. We also compared gradients of shared parameters at length 101. Both maximum absolute errors were zero. The bundled tests cover value transformations, history, causality, incremental inference, two training steps on synthetic inputs and aggregation of the archived results.

## Reproduction results

On December 24, 2026, we verified the nine source texts and checked all 86,400 sampled positions against the original seed-specific hashes. The loader rejected four changes to the header, body, footer and reference file. We then retrained each study from scratch with six seeds on an RTX 4090 Laptop, PyTorch 2.7.1+cu126 and NumPy 2.2.6. The maximum absolute error across 1,440 window NLLs was below 4.999 × 10⁻⁷, within the rounding precision of the original six-decimal records.

| Stage | Original mean NLL | Replay mean NLL | Evaluations |
|---|---:|---:|---:|
| Short, 768 updates | 1.880220358 | 1.880220348 | 288 |
| Short, historical stopping counts | 1.803799035 | 1.803799054 | 288 |
| Long, 768 updates | 2.011920566 | 2.011920581 | 288 |
| Long, 1,536 updates | 1.886848545 | 1.886848538 | 288 |
| Long, historical stopping counts | 1.883683580 | 1.883683565 | 288 |

Historical stopping counts ranged from 1,024 to 1,080 updates for short runs and from 1,596 to 1,752 for long runs, depending on the seed. The replay does not establish that a new run will reach those counts in the same time.
