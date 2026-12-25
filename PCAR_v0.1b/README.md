# PCAR v0.1b

[Research report](Research.md) · [Study guide](../GUIDE.md)

This release preserves the v15 operators, controls and training settings. Experiment IDs and model arguments use their original names. Numbered files implement shared operations, controls or evaluation deduplication. Keep `pcar_common` in the parent directory. Cross-version checks also require the corresponding sibling model.

## Local checks

Run from this directory with Python 3.11 or later, NumPy and PyTorch.

```bash
python -B test_api.py
```

The tests cover causality, value and gradient agreement between history reads and direct computation, joint distribution marginals, padding invariance, stored readout gradients and correction bounds.

```python
from pcar import ByteLM, QwenMargin, BoundedQwenMargin
model = ByteLM(width=640, depth=25, mode="c4/pair")
reader = QwenMargin()
```

`ByteLM` starts with random weights. `QwenMargin` reads A/B scores from the final layer of frozen Qwen2.5-7B-Instruct. Supply the last query and keys after rotary encoding, values before replication, the last token index and right-padded token IDs. Pass the output vector through the original output projection and remaining block operations. Apply `score` once to the final B minus A logit difference.

## Preflight checks

```bash
python -B verify.py
python -B verify.py --inputs ../inputs --model /path/to/Qwen2.5-7B-Instruct
python -B verify.py --sibling ../PCAR_v0.1c
```

The first command checks SHA-256 digests for seven files, 160 result rows and the structure and finite values of six readouts. The second checks 11 raw books, 2,596,726 training bytes, token rows, splits and training frequencies for 152,064 tokens. With a model path, it verifies hashes for the configuration, tokenizer and index, then checks the tensor names and byte counts of the weight shards. It does not verify every weight byte.

The optional third command compares frozen Qwen predictions for 1,152 pairs across two logs covering the four tasks shared with v0.1c. It compares NLL, accuracy and accuracy in both orders with the v0.1b tables. This operation aggregates saved logits. Fresh inference and six-seed correction training require separate runs.

## Replay

Use a new output directory per command. All runs require CUDA and `nvidia-smi`. Fused runs require NVRTC 12. Qwen runs need `safetensors` and a local model. Install `tokenizers` to rebuild token inputs. The original experiments used an RTX 4090 Laptop GPU and PyTorch 2.7.1+cu126.

```bash
python -B replay.py lm run_lm
python -B replay.py fused run_fused
python -B replay.py extract run_features --model /path/to/Qwen2.5-7B-Instruct
python -B replay.py qwen run_qwen --model /path/to/Qwen2.5-7B-Instruct
```

Shared inputs default to `../inputs`. Override with `PCAR_INPUTS` or `--inputs`. Name books `book<ID>.bin` and use `tokens12.tmp` and `pairs15.tmp` for tokens. Missing inputs are rebuilt from public sources, subject to access and edition changes. Under the output directory, `extract` places the original training inputs in `inputs` and the new evaluation file `features12.safetensors` in `PCAR_v0.1b`. The `qwen` command includes extraction and the main 7B experiment.

## Compare a new run with archived scores

```bash
python -B score.py run_lm/PCAR_v0.1b/main15.jsonl
python -B score.py run_fused/PCAR_v0.1b/fuse15.jsonl
python -B score.py run_qwen/PCAR_v0.1b/clock15.jsonl
```

After each run the scorer checks seeds, arms and budgets. It verifies sample starts and training volume for the language model, and task pair composition and development-selected learning rates for Qwen. It compares 22 standard, 21 fused and 100 Qwen rows. Maximum absolute differences use the original units. Zero means the column matches. Time is in seconds and accuracy differences are in percentage points. `exact_readouts` counts how many of five stored readouts match every learned coefficient at seed 15173. Successful execution alone does not imply numerical agreement. Device load can change update counts under time limits.

The release retains tables and selected trained readouts in place of individual historical run logs. The original aggregation procedures for the four `raw_adjusted` rows and 13 `old_tasks` rows are unavailable. These values are historical records. Full verification of the six-seed statistics after correction requires retraining when the raw outputs are unavailable.

## Evidence coverage

`results.csv` extracts standard and fused GPU training (main15, fuse15), new A/B evaluation (new), context pairs (context_pairs) and auxiliary reevaluation (old_tasks) from the original `Comparisons.csv`. Compare v15 with cut under the same conditions to isolate the correction. On the new evaluation after 78 updates, accuracy was 90.11% with correction and 90.18% with it disabled. This does not establish better general reasoning.

`large/trained.jsonl` and `large/bound.jsonl` preserve parameters after 78 updates for seeds 15173 and 15413, respectively. Only results and readouts remain for auxiliary reevaluation. See `provenance.json` for SHA-256 values of the source material and experiment inputs and for the model revision. Timings depend on hardware and runtime conditions.

## Retrain the C4 model

The next command selects only c4/pair from the fixed plan, retaining all six original seeds and evaluation windows. Omit `--primary-only` to include the controls. Compare fixed-step and time-limited results separately. Other GPU work can affect the number of updates within the time limit.

~~~sh
python -B replay.py lm ../run_b_primary --primary-only
python -B score.py ../run_b_primary/PCAR_v0.1b/main15.jsonl
~~~

## Reproduction results

SHA-256 values for 11 shared books, 2,596,726 training bytes, token rows, splits and 152,064 training frequencies matched the original. We checked the four Qwen shard headers against the index for tensor names and a total of 15,231,233,024 bytes. We did not compare historical hashes of all weights.

The fused CUDA checks passed all 36 combinations of six lengths and six operations. Across five models, both the output error relative to the reference and the maximum change in earlier outputs after altering future tokens were zero.

Reaggregating the original frozen 7B logits for 1,152 questions in both orders gave NLL 0.719335408, single-order accuracy 90.842014% and both-orders accuracy 86.631944%, matching the table. Separately, `check_qwen.py` in v0.1c reran all 28 Qwen layers. The B minus A logit difference matched exactly on each of 128 inputs from the original tasks. All six stored readouts produced finite outputs. Retraining the 7B correction across every seed remains a separate check.

### Retraining the 25-layer model

We trained c4/pair from scratch with six seeds on an RTX 4090 Laptop using PyTorch 2.7.1+cu126. Each seed covered six windows from each of eight books. Each comparison averages 288 windows.

| Condition | Original mean NLL | Retrained mean NLL | Absolute difference |
|---|---:|---:|---:|
| 160 updates | 2.199975743750 | 2.199975743750 | 0.000000000000 |
| 384 updates | 1.947934830903 | 1.947892435764 | 0.000042395139 |
| 11.2 s | 2.076056461806 | 2.112608335069 | 0.036551873264 |

The 160-update mean matched exactly. Rounding in the original table cannot explain the discrepancy at 384 updates. The missing per-seed logs prevent identifying the seed or cause. These replay measurements provide a per-seed reference for future checks.

| Seed | NLL at 160 | NLL at 384 | Updates in 11.2 s | Timed NLL |
|---|---:|---:|---:|---:|
| 15121 | 2.2518105250 | 1.9515633729 | 228 | 2.0978617104 |
| 15131 | 2.1955616333 | 1.9324960250 | 224 | 2.0765714042 |
| 15137 | 2.1529565792 | 1.9392429042 | 224 | 2.0609579938 |
| 15139 | 2.1835814229 | 1.9275918875 | 228 | 2.0763545479 |
| 15149 | 2.2408118563 | 1.9443787250 | 176 | 2.1243062563 |
| 15161 | 2.1751324458 | 1.9920817000 | 152 | 2.2395980979 |

The mean count within 11.2 seconds changed from 223.33 to 205.33 updates. Concurrent GPU work makes these measurements unsuitable for claims about throughput or equal-time performance. This replay did not repeat full training of the remaining controls or the fused implementation.
