# PCAR v0.1c

[Research report](Research.md) · [Study guide](../GUIDE.md)

Keep `pcar_common` in the parent directory. Run these commands from this study directory.

This release preserves reusable v16 modules and evidence. It lets researchers isolate the contribution of a learned correction. The gains were inconsistent under equal time budgets or against stronger controls.

## Components and scope

| Component in pcar.py | Operation | Use |
|---|---|---|
| C4Residual | Center keys and values over the latest four positions, then multiply the two contrasts channel by channel. The query and a learned coefficient set the scale. | Inputs follow batch, head, time, channel order. Skip the first three positions. Carry the last three positions as state for blockwise processing. |
| LastQueryResidual | Normalize each role's weights to sum to zero. Cross value summaries from adjacent heads and take the difference between the two orders. | Add to the binary score difference at the final Qwen query. Exclude the last token from candidate positions. |
| paired_objective | Penalize answer-order bias and group excess loss alongside the supervised loss. | Train both orderings of each example together. |

The final-query correction avoids storing the full token-pair matrix. At fixed head count and channel width, a single correction costs linear time in context length. Full Qwen prefill and separate queries at every position have additional costs.

## Archived results

| Setting | Observation | Evidence |
|---|---|---|
| 25-layer byte model, about 123 million parameters, four seeds | NLL after 160 updates was 2.18635 for center and 2.18801 without correction. At 4.8 seconds the corresponding values were 2.33936 and 2.31388. | gpu/lm16_scores.csv |
| Frozen backbone, eight separate evaluation books | NLL was 2.19609 without correction, 2.19101 with center and 2.18228 with the energy square control. Disabling center recovered the uncorrected result. | gpu/freeze16_scores.csv |
| Frozen Qwen2.5-7B-Instruct, 512 new questions, four seeds | After 96 updates, single-order accuracy was 80.005% for skew, 80.054% each for V and HA2, 80.322% for LoRA and 80.713% for temperature scaling. Rechecking 9.375% of examples with skew gave 81.445% at extra inference cost. | gpu/head16_scores.csv |
| Synthetic latest-value retrieval at length 4096, eight seeds | Center achieved 99.41%, disabling decay gave 49.12%, and modal achieved 100%. On the 64-event chain, center scored 93.98% and modal 95.84%. | recency/confirm_summary.csv, confirm_cut.csv |
| FLAN-T5-base readout, 128 separate WinoGrande pairs | Accuracy was 72.27% for the baseline and 67.97% for dyn. Both members were correct on 48.44% and 40.69% of pairs, respectively. | semantic/winogrande_fresh.csv |

Lower NLL is better. Byte prediction and binary classification use different units. The 7B results concern final-block correction. They do not establish long-term stability of full 7B training, better general semantic reasoning or end-to-end speedups. guard16 is exploratory and uses additional supervision. The square and difference-of-squares controls for binary FLAN have theoretically zero correction, so exclude their minimal-pair entries from interpretation. Use `ood_revised.csv` for distribution shift and `clean.csv` for the deduplicated follow-up.

## Verification and replay

Run the first three checks with Python 3.12, PyTorch and NumPy. Recomputing scores also requires SciPy. Keep Python assertions enabled. Give each replay a new output directory. The `scores` command copies and aggregates original logs without model weights.

~~~bash
python -B test_module.py
python -B gpu/checks.py
python -B gpu/audit16.py
python -B replay.py scores ../run_scores
python -B replay.py recency ../run_recency
~~~

`scores` recomputes 13 tables with 1,602 rows from six logs and compares them with the archived values. It also checks 526 means from subgroup rows for multiple-choice, out-of-distribution and NQ results. It performs no new FLAN or Qwen inference. `recency` trains a 4,560-parameter memory model 60 times on CPU and checks five tables. Both commands distinguish numerical agreement from byte-identical files. Absolute and relative tolerances are each 1e-10. Numerical variation depends on the environment.

With shared inputs in place, check them before training. NumPy alone suffices to verify hashes of 17 books, 40 training-window records, three token files and 3,328 ordered rows and labels from two Qwen studies. We resolved a name collision between a path and a function in the Qwen readout. Loading v0.1b evaluation pairs also verifies the original token hash.

~~~bash
python -B check_inputs.py --inputs ../inputs
~~~

The GPU runs used Windows and an RTX 4090 Laptop. The byte model used CUDA builds of PyTorch 2.9.1. Qwen used PyTorch 2.7.1+cu126, tokenizers and safetensors. Timed update counts vary with hardware and load.

~~~bash
python -B replay.py lm ../run_lm
python -B replay.py freeze ../run_freeze
python -B ../PCAR_v0.1b/replay.py extract ../run_b --model "$QWEN"
python -B replay.py qwen ../run_c --model "$QWEN" --b-run ../run_b
~~~

Replace `"$QWEN"` above with the local Qwen2.5-7B-Instruct snapshot path. For a PowerShell environment variable, use `"$env:QWEN"`. Override the default `../inputs` directory with `PCAR_INPUTS` or `--inputs`. Save books as `book<ID>.bin`. Token files are `tokens12.tmp`, `pairs15.tmp` and `tasks16.tmp`. Rebuilding missing files from public sources depends on access and edition changes. If v0.1b `extract` or `qwen` has finished, pass its output directory directly to `--b-run`. Use `pairs15.tmp` and `features12.safetensors` under its `PCAR_v0.1b` subdirectory. The identically named feature file in the shared inputs covers only one order.

Copy `semantic` to a separate working directory for the FLAN multiple-choice and generation experiments on Linux CPU. The original environment used PyTorch 2.8.0, transformers 4.51.3, NumPy, SciPy, pandas, pyarrow, tokenizers, sentencepiece and safetensors. Download the model and evaluation data before running.

~~~bash
bash prep.sh
bash download.sh
sha256sum -c resources.sha256
python -B extract.py 112 32
python -B mc.py
python -B gen.py
python -B transfer.py
python -B analyze.py mc gen
python -B sqstats.py
~~~

## Provenance and coverage

Six GPU logs are unchanged from `PCAR_v16_Code_Evidence.zip`. File names retain 16 and the original comparator IDs v15 and V for traceability. They refer to the v0.1b and v0.1a families, respectively. `gpu/lineage.json` maps original and packaged source hashes. `gpu/analysis_plan.json` holds the original analysis criteria. Only tables remain for the two CPU byte studies, separate copy task, NLI, minimal pairs and additional distribution-shift tests. The supplied files cannot regenerate raw predictions for those studies. The package excludes large model weights, intermediate tensors and temporary run records.

## How to check a replay

Use the first command below to compare new GPU training with the historical logs. The second checks a 7B sample with v0.1b and v0.1c installed together. It reruns all 28 layers in the same length-sorted batches and checks the frozen B minus A margins. It checks finite outputs for six saved v0.1b readouts and compares six v0.1c correction features with their training implementations, without retraining the 7B correction. After the separate FLAN run, execute the third command from this release directory to compare its tables with the originals.

~~~sh
python -B score_lm.py ../run_lm/lm16.jsonl
python -B check_qwen.py --model "$QWEN" --inputs ../inputs --sibling ../PCAR_v0.1b
python -B semantic/compare.py ../flan_run
~~~

## Reproduction results

We checked 17 books, sampled positions for 40 byte-model runs, three token files and 3,328 ordered 7B inputs. The 13 tables and 1,602 rows recomputed from six GPU logs matched byte for byte.

The long-context memory replay comprised 24 exploratory, 32 confirmatory and four transfer runs, for 60 CPU training runs. The five tables and 192 rows matched byte for byte.

We downloaded 15 FLAN-T5-base model and evaluation resources again, checked SHA-256 and repeated the CPU experiments. All 80 multiple-choice rows at 96 updates matched except elapsed time. Two tables for 160 NQ-Open questions and 64 SQuAD transfer questions were byte-identical. At 0.195 seconds, 72 of 80 rows differed in mean update count. Maximum differences were 1.1161 percentage points in single-order accuracy and 0.065253 in NLL. We kept the original tables.

These checks compare recorded metrics. Retraining from source inputs and recomputing aggregates from historical logs provide different evidence.

### Preserve Qwen batching

Sort by length and group the original tasks in batches of 32 and new tasks in batches of 20. Round each batch maximum up to a multiple of eight in the first 27 layers. Keep 128 positions in the last layer. Using 32 for both tasks initially changed 43 of 64 new margins by up to 1.25 in absolute value. Choices stayed unchanged.

We reconstructed the complete original batches covering the prior sample and ran all 28 layers on 312 inputs. All 232 archived evaluation margins matched exactly, including 128 original and 104 new examples. The remaining 80 inputs were training and development examples. All six correction features matched the original implementation with maximum absolute error zero. This check excludes full retraining of the 7B correction.

### Retraining the 25-layer byte model

We trained each model from scratch on four seeds with an RTX 4090 Laptop and PyTorch 2.9.1+cu128. All training-window hashes and parameter counts matched. At 160 updates, we evaluated six books under five conditions covering standard inference, correction disabled, short length, long length and shifted start. The 120 values per model include conditions with identical outputs. Each NLL averages 24 standard-condition values.

| Model | Original NLL | Retrained NLL | Exact matches | Maximum absolute difference |
|---|---:|---:|---:|---:|
| 0/center | 2.186348955 | 2.186348955 | 120/120 | 0 |
| 0/none | 2.188012968 | 2.188012968 | 120/120 | 0 |
| 0/energy | 2.194101746 | 2.194101746 | 120/120 | 0 |
| 0/v15 | 2.188915014 | 2.188915014 | 120/120 | 0 |
| .01/v15 | 2.199985226 | 2.199985226 | 120/120 | 0 |
| .04/v15 | 2.271805381 | 2.271805381 | 120/120 | 0 |
| 0/short | 2.192088907 | 2.192323849 | 0/120 | 0.00242328644 |
| 0/sum | 2.195126384 | 2.195126384 | 120/120 | 0 |
| 0/diff | 2.194440643 | 2.194440643 | 120/120 | 0 |
| 0/free | 2.186390544 | 2.186390544 | 120/120 | 0 |

Of 1,200 values, 1,080 matched exactly. All discrepancies came from 0/short, which uses standard attention over all 512 positions. `score_lm.py` prints the results and exits with code 1 if the maximum absolute difference exceeds 1e-6. We retained the logs and tolerance unchanged.

Under the 4.8-second limit, six of 40 runs matched their original update counts. The mean changed from 115.40 to 107.20. Different concurrent GPU loads prevent conclusions about reproducibility of speed or equal-time performance. For frozen-backbone training and full training of the 7B correction, we verified the aggregates from retained logs.

### Repeatability of 0/short

We ran attention 12 times with identical BF16 inputs and backward signals. At length 512, the query gradient in standard mode differed once from the first observation, by at most 7.6294 × 10⁻⁶. Outputs and key and value gradients matched. Neither 128-position blocks nor deterministic mode showed this difference. The evidence supports nondeterministic backward computation as a possible cause. The full historical gradients are unavailable, so other causes remain possible.

With deterministic mode, two 160-update runs at seed 16301 agreed exactly on all 30 values. Standard NLL was 2.230909. The maximum absolute difference from the historical standard mode was 0.00165176392. Use the third command below for higher repeatability in a fixed environment. The default retains the original execution mode.

~~~sh
python -B gpu/check_repeat.py
python -B check_short.py --inputs ../inputs
python -B replay.py lm ../run_lm_det --deterministic
~~~
