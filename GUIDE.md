# PCAR v0.1abc

[v0.1a](PCAR_v0.1a/README.md) · [v0.1b](PCAR_v0.1b/README.md) · [v0.1c](PCAR_v0.1c/README.md)

All three studies share one implementation. The release preserves model and parameter names, training seeds, evaluation criteria and historical records. Keep `pcar_common` and all three study directories under the same parent. Local texts and tokens share the `inputs` directory. The archive excludes large model weights and local input copies.

## Nine execution options and their verification

Comparisons used the previous release's weights, inputs and evaluation order. The architectures and training defaults are unchanged. Faster execution can increase the update count in a timed experiment. Use fixed update counts and the original execution options to reproduce historical measurements. Earlier results appear in separate sections below.

| Option | How to use it | When to use it |
|---|---|---|
| 1. Reduce padding in b | configure_inference(net, compact_tail=True) | Pad C4 to a multiple of 8 and mem to a multiple of 32. Process complete 128-token blocks and the tail separately. Training and tracing retain the original padding. |
| 2. Prefetch Qwen layers | `check_qwen.py --prefetch` or `PCAR_PREFETCH=1` during extraction | Load at most one layer ahead on a separate stream. Check available memory and synchronize with events. |
| 3. Group Qwen attention | `check_qwen.py --gqa` or `PCAR_GQA=1` during extraction | Use native GQA where supported by CUDA. In the tested Windows environment, seven query heads in each of four groups share views of K and V. |
| 4. Fuse the interaction in b and c | enable_c4_inference(net, relations=True) | Combine C4 with pair, square or center in a single kernel just before output projection during BF16 CUDA evaluation. Tracing and correction removal follow separate paths. |
| 5. Reuse decoder buffers in a | Decoder(net, ids, buffered=True) | Each decoder owns its buffers. Keep the dtype fixed. State views are valid until the next call. Copy them for longer storage. |
| 6. FFN and matrix multiplication | `configure_inference(net, pointwise=True)` or `bf16_inference_copy(net)` | The first option tests CPU oneDNN or GPU GELU fusion. The second creates a separate inference model with precomputed BF16 linear weights. |
| 7. Reduce backward memory in b | Set `compact_backward=True` on `Fused` in `gpu/fused15.py` | Compute filter gradients one plane at a time during optional fused training. This trades time for memory. The original autograd and fused training defaults remain available. |
| 8. Tile the history read in a | configure_inference(net, history_tile=512) | Each query tile runs SDPA only over eligible earlier blocks. The explicit mask takes O(tile × T/B) space. Total computation retains a quadratic term. |
| 9. Reuse workers in c | One worker for `scores` and `recency` in `replay.py` | Reset local modules, arguments and paths between stages. Use `--isolated` to restore separate processes. GPU training follows the original procedure. |

Import `configure_inference` and `enable_c4_inference` from `pcar_common`. Specify all desired options together on each call to `configure_inference`. The default preserves the original numerical path. FP32 and BF16 rounding can vary across paths, so compare results first on any new device or checkpoint. Distinguish GPU weight storage from activation memory. Keeping both copies on the GPU requires space for both models.

The example starts with an FP32 model on the CPU and leaves it unchanged. Call the interaction fusion function only for the 25-layer byte models in b and c.

```python
import torch
from pcar_common import bf16_inference_copy, enable_c4_inference

net = bf16_inference_copy(cpu_model.eval())
enable_c4_inference(net, relations=True)
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
    logits = net(ids.cuda())
```

```text
python -B check_release.py --recency
python -B benchmark.py --paths --device cpu --samples 6
python -B benchmark.py --paths --device cuda --samples 10
python -B PCAR_v0.1c/check_qwen.py --model MODEL --inputs inputs --sibling PCAR_v0.1b --prefetch --gqa
```

`--paths` compares execution paths on the same model and reports absolute error and changes in argmax. We measured CPU memory separately on Linux by launching three sequential child processes per condition after model loading. Four paired eager GPU runs measured extra allocations above the resident model and inputs, excluding the CUDA context and allocator reserves. Weight storage includes parameters and buffers. Times are medians of six CPU pairs and 6–12 GPU pairs with alternating order. The batch size was one. Model a has five layers of width 192, and b and c have 25 layers of width 640. Small differences on shared hardware may not recur.

### CPU and score aggregation

CPU measurements use single-threaded FP32. Memory is peak process RSS including weights. Each change goes from the reference path to the optional path. The 256-token control needs no padding removal because 256 is divisible by 128. Timing variation was visible even in this control.

| Condition | Latency (ms) | Memory (MiB) | Max absolute difference |
|---|---|---|---|
| a, 129-token prompt and 64 new tokens | 128.02 → 131.34 (+2.6%) | 174.93 → 174.93 (+0.0%) | 0 |
| a, full model with tiled history, 4096 | 424.52 → 387.34 (-8.8%) | 230.88 → 230.88 (+0.0%) | 9.54e-07 |
| a, full model with tiled history, 8192 | 1,030.45 → 932.23 (-9.5%) | 299.76 → 299.76 (+0.0%) | 9.54e-07 |
| a, FFN fusion, 512 | 46.81 → 41.29 (-11.8%) | 272.61 → 284.73 (+4.4%) | 7.15e-07 |
| b, reduced padding, 32 | 559.18 → 162.34 (-71.0%) | 686.13 → 679.57 (-1.0%) | 0 |
| b, reduced padding, 129 | 897.46 → 474.86 (-47.1%) | 694.01 → 686.52 (-1.1%) | 0 |
| b, reduced padding, 256 | 986.97 → 860.26 (-12.8%) | 694.63 → 694.63 (+0.0%) | 0 |
| b, reduced padding, 257 | 1,590.72 → 1,045.35 (-34.3%) | 703.56 → 696.94 (-0.9%) | 0 |
| b, reduced padding, 513 | 2,569.04 → 1,954.53 (-23.9%) | 722.81 → 710.64 (-1.7%) | 0 |
| c, FFN fusion, 128 | 519.51 → 452.77 (-12.8%) | 686.36 → 699.80 (+2.0%) | 2.86e-06 |
| c, FFN fusion, 512 | 1,908.77 → 1,721.32 (-9.8%) | 709.88 → 716.63 (+1.0%) | 2.86e-06 |
| a, history read only, 16384 | 221.81 → 103.28 (-53.4%) | 253.45 → 177.50 (-30.0%) | 3.28e-07 |
| a, history read only, 32768 | 952.09 → 409.55 (-57.0%) | 518.16 → 204.29 (-60.6%) | 2.98e-07 |

For c, aggregation wall time fell from 9,006.83 to 7,775.25 ms (−13.7%). The largest individual process peak RSS rose from 109.25 to 115.85 MiB (+6.0%). This metric excludes the concurrent sum over the process tree. All six pairs reproduced 1,602 rows across 13 tables byte for byte. Retraining the CPU memory model 60 times also reproduced 192 rows in five tables exactly.

### GPU execution paths

Tests used an RTX 4090 Laptop, PyTorch 2.9.1+cu128 and BF16 mixed precision. The b and c baselines already fused the four-tap mixer. Most timings used CUDA Graphs. Decoding and backward runs used eager execution. Memory is extra allocation beyond model and input storage. Backward checks compare gradients for the input, filter and gain. See `execution_options` in `evidence/measurements.json` for raw measurements.

| Condition | Latency (ms) | Memory (MiB) | Max absolute difference |
|---|---|---|---|
| backward | 0.993 → 1.968 (+98.2%) | 129.01 → 51.01 (-60.5%) | 3.81e-05 |
| a buffer 32 | 470.02 → 451.65 (-3.9%) | 1.186 → 1.186 (+0.0%) | 0 |
| a tile 8192 | 3.000 → 3.566 (+18.9%) | 48.02 → 48.02 (+0.0%) | 0 |
| b tail 32 | 6.144 → 4.051 (-34.1%) | 5.938 → 3.828 (-35.5%) | 0.00781 |
| b tail 129 | 3.867 → 3.257 (-15.8%) | 8.752 → 6.115 (-30.1%) | 0.0312 |
| b tail 257 | 5.358 → 4.185 (-21.9%) | 12.97 → 8.928 (-31.2%) | 0.0312 |
| b tail 513 | 5.522 → 5.066 (-8.2%) | 19.22 → 16.13 (-16.1%) | 0.0625 |
| b fusion 128 | 6.033 → 5.954 (-1.3%) | 5.938 → 5.625 (-5.3%) | 0 |
| b fusion 512 | 6.342 → 6.106 (-3.7%) | 14.53 → 13.28 (-8.6%) | 0 |
| b fusion 2048 | 12.34 → 11.78 (-4.6%) | 49.07 → 44.06 (-10.2%) | 0 |
| b ff 512 | 6.424 → 6.824 (+6.2%) | 14.53 → 13.91 (-4.3%) | 0.0312 |
| c fusion 128 | 3.188 → 2.903 (-8.9%) | 5.625 → 5.469 (-2.8%) | 0 |
| c fusion 512 | 4.917 → 4.604 (-6.4%) | 13.28 → 12.66 (-4.7%) | 0 |
| c fusion 2048 | 12.69 → 11.96 (-5.8%) | 48.43 → 41.56 (-14.2%) | 0 |
| c ff 512 | 6.186 → 6.345 (+2.6%) | 13.28 → 12.66 (-4.7%) | 0.0625 |
| gqa | 0.265 → 0.268 (+1.0%) | 54.00 → 35.50 (-34.3%) | 0 |
| a attn 32768 | 2.340 → 7.156 (+205.9%) | 203.99 → 16.69 (-91.8%) | 0 |
| c frozen 128 | 4.147 → 2.542 (-38.7%) | 5.625 → 2.500 (-55.6%) | 0 |
| c frozen 512 | 5.035 → 3.484 (-30.8%) | 13.28 → 10.16 (-23.5%) | 0 |
| c frozen 2048 | 13.02 → 10.50 (-19.3%) | 47.48 → 40.00 (-15.8%) | 0 |
| c fusion 2048 repeat | 12.76 → 12.36 (-3.2%) | 47.50 → 41.25 (-13.2%) | 0 |
| c fusion 512 repeat | 6.189 → 5.938 (-4.1%) | 13.28 → 12.66 (-4.7%) | 0 |
| c fusion 128 repeat | 4.367 → 3.952 (-9.5%) | 5.625 → 5.469 (-2.8%) | 0 |
| b frozen 128 | 3.805 → 2.326 (-38.9%) | 5.938 → 2.656 (-55.3%) | 0 |
| b frozen 512 | 4.554 → 3.388 (-25.6%) | 14.53 → 10.78 (-25.8%) | 0 |
| b frozen 2048 | 12.65 → 10.80 (-14.6%) | 48.14 → 42.50 (-11.7%) | 0 |
| b fusion 2048 repeat | 12.52 → 12.14 (-3.0%) | 48.76 → 43.75 (-10.3%) | 0 |
| b fusion 512 repeat | 6.012 → 5.745 (-4.4%) | 14.53 → 13.28 (-8.6%) | 0 |
| b fusion 128 repeat | 6.293 → 5.041 (-19.9%) | 5.938 → 5.625 (-5.3%) | 0 |
| a frozen 128 | 0.431 → 0.401 (-6.8%) | 0.985 → 0.750 (-23.8%) | 0 |
| a frozen 512 | 1.016 → 0.947 (-6.7%) | 3.095 → 3.001 (-3.0%) | 0 |
| a frozen 2048 | 1.649 → 1.585 (-3.9%) | 12.00 → 12.00 (+0.0%) | 0 |
| a attention 8192 tile 2048 | 0.188 → 0.253 (+35.0%) | 14.94 → 7.919 (-47.0%) | 0 |
| a attention 8192 tile 4096 | 0.190 → 0.198 (+3.7%) | 14.94 → 12.92 (-13.5%) | 0 |
| a attention 32768 tile 2048 | 1.931 → 1.942 (+0.6%) | 204.00 → 31.71 (-84.5%) | 0 |
| a attention 32768 tile 4096 | 2.105 → 1.223 (-41.9%) | 204.00 → 51.71 (-74.7%) | 0 |
| a attention 32768 tile 8192 | 2.586 → 1.722 (-33.4%) | 204.00 → 91.72 (-55.0%) | 0 |
| a lm 8192 tile 2048 | 3.715 → 3.760 (+1.2%) | 48.99 → 48.05 (-1.9%) | 0 |
| a lm 8192 tile 4096 | 2.919 → 2.820 (-3.4%) | 48.99 → 48.05 (-1.9%) | 0 |
| a lm 32768 tile 4096 | 9.542 → 9.002 (-5.7%) | 301.56 → 192.07 (-36.3%) | 0 |
| a lm 32768 tile 8192 | 9.915 → 9.449 (-4.7%) | 301.56 → 192.07 (-36.3%) | 0 |

`fusion` enables only the fused correction. `frozen` uses preconverted linear weights and, for b and c, the fused correction. `tail` reduces padding, `ff` fuses GELU, `tile` measures the whole model and `attn` measures the history read alone. `backward` covers one operation at B=4, T=1,024 and width 640. GQA uses B=20, T=128, 28 query heads and four KV heads.

- c weights and buffers fell from 469.84 to 235.47 MiB (−49.9%).
- b weights and buffers fell from 469.84 to 235.47 MiB (−49.9%).
- a weights and buffers fell from 8.641 to 4.423 MiB (−48.8%).

### Reproducibility and limitations

- We trained the previous and updated releases side by side on GPU using bytes from `book1661.bin`. Each study used seeds 71, 97 and 133, width 128, five layers, batch size two, length 128 and four AdamW updates. The default paths produced identical logits, gradients and updated weights at all 36 update points in nine paired experiments. These checks do not repeat long training at full scale across all seeds or the original time limits.
- Reducing padding in b preserved CPU logits in these measurements. GPU mixed precision produced differences up to 0.0625. FFN GELU fusion also changed rounding. Historical replays leave these options off even when predicted tokens agree.
- Backward comparisons with the original optional CUDA operator matched across 42 small cases spanning seven lengths and six corrections. In a larger operation the input gradients matched. Relative L2 differences for filter and gain were at most 1.41 × 10⁻⁷ and 1.47 × 10⁻⁷. Memory fell about 60% while runtime nearly doubled. The original CUDA operator itself approximates PyTorch autograd. Keep the original settings for reproduction.
- Worker reuse is the default for scoring and CPU memory experiments in c. For b and c, consider fused interactions and separate frozen copies on hardware where you have verified agreement. Choose other options according to memory, input length and numerical tolerance. A frozen copy does not automatically reflect subsequent training.
- Using the CPU tile size of 512 on GPU for a incurs many small kernel launches. At 32,768 tokens we also tested tiles of 2,048, 4,096 and 8,192. With 4,096, median GPU latency for the full model fell from 9.54 to 9.00 ms and peak extra allocation from 301.56 to 192.07 MiB. Start with `history_tile=4096` at this length. The comparison used the same data to select candidates, so check other devices and lengths separately.
- In the table, `a lm` denotes the full model and `a attention` only the middle layer's history read. The final number gives tile size. GQA uses repeated K,V expansion as its reference. The frozen model uses FP32 weights under BF16 mixed precision as its reference. Their memory reductions are not additive.

### Qwen2.5-7B-Instruct

We ran all 28 layers in PyTorch 2.7.1+cu126 on 312 inputs in the original batches. Timing starts immediately after embedding and ends at the frozen logits. It includes layer loading and GPU status waits. Memory in this table is peak CUDA allocation for the process.

| Run | Layers prefetched | Grouped K,V | Seconds | MiB | Frozen scores matched |
|---|---|---|---|---|---|
| 1 | Enabled | Repeated | 66.01 | 1739.42 | 232/232 |
| 2 | 0 | Repeated | 67.73 | 1348.42 | 232/232 |
| 4 | 27 | Views | 63.08 | 1767.42 | 232/232 |
| 5 | 0 | Repeated | 74.49 | 1348.42 | 232/232 |
| 6 | 27 | Views | 68.98 | 1767.42 | 232/232 |

Run 1 used repeated K,V expansion because Flash was unavailable on Windows. Attempt 3 stopped before completion when the staging directory mixed source versions. We excluded both from the performance comparison. The median of runs 2 and 5 was 71.11 seconds versus 66.03 for runs 4 and 6 (−7.1%). Two runs per condition cannot separate file caching, shared-device load and temperature effects. All five completed runs reproduced every score and choice for 232 archived evaluation inputs. All six feature errors were zero. The other 80 inputs were for training and development. This check provides no new estimate of reasoning accuracy.

## Previous efficiency update

The reference was the integrated package verified on December 24, 2026. All three studies kept their weight names, initialization order, correction formulas, source selection and evaluation criteria. The goal was to reduce time and temporary storage for the same answer. The update makes no claim of a new accuracy record or superiority to other models.

### Execution paths

- Model a reuses the V interaction and positional weights from prefill. At block boundaries, empty views release the prior storage and the last two remote V rows double as local history. The asymptotic cost of full history reads is unchanged.
- Models b and c keep heads on a separate axis during local attention to reduce token reordering after QKV projection. Internal checks prevent a block from spanning two documents when a length is not a block multiple. Model b still right-pads the public input.
- CPU and standard PyTorch inference start with the current token and add the previous three terms in order. This avoids a large left-padded temporary tensor. Training retains the autograd path.
- Training windows use start positions and views of the source text. The timed regions in b and c still include gathering the batch. Fixed-step and time-limited checkpoints are independent. Only the timed buffer is reused.
- Qwen selects the required embedding rows on CPU before transferring them. The last layer keeps only queries needed for verification. Extraction writes directly in question order, avoiding CPU reordering of all K and V. With 2,304 inputs, this removes a 288 MiB temporary copy for a full K or V tensor.
- Multiple-choice evaluation reuses features across six seeds and two budgets for each input and method. Full feature builds fell from 108 to nine. Bootstrap resampling counts are shared only for matching sample counts, seeds and group structures. In memory experiments, the decay-off control skips unused cumulative sums and exponentials.

### GPU acceleration

The default path needs no CUDA compiler. The earlier update reused the existing CUDA kernel's four-tap filter only in the b and c C4 byte models and kept the correction in PyTorch. Move the model to the GPU and set evaluation mode in an environment with NVRTC before the first run. The option leaves training and gradients unchanged.

~~~python
import torch
from pcar_common import load_version, enable_c4_inference

model = load_version('b').ByteLM().cuda().eval()
enable_c4_inference(model)
ids = torch.randint(256, (1, 512), device='cuda')
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
    logits = model(ids)
~~~

In the following commands, PREVIOUS names the directory containing `manifest.json` in the previous integrated package. The benchmark isolates the two common module paths and times only finite, exactly matching outputs. Concurrent GPU use can affect each measurement.

~~~sh
python -B benchmark.py --device cuda --reference PREVIOUS --samples 16 --fused
python -B benchmark.py --device cuda --reference PREVIOUS --samples 16 --fused --studies c b a --lengths 2048 512
python -B benchmark.py --device cuda --reference PREVIOUS --samples 12 --studies b c
~~~

### GPU measurements

We used an RTX 4090 Laptop, PyTorch 2.9.1+cu128, batch size one, BF16 mixed precision and CUDA Graphs. Both releases received the same initial weights and inputs. Model a measures prompt processing in a five-layer decoder of width 192. Models b and c produce all byte logits from 25 layers of width 640. The table excludes subsequent generation for a, training, compilation and 7B inference.

Each round alternated execution order over 16 measured pairs after two warmup pairs. Each measurement averaged four calls. We report the median of the three round medians, reversing model and length order in round two. Negative latency changes indicate faster execution. Models b and c used the optional CUDA filter. The final column reports a separate round of 12 pairs with the filter disabled.

| Study | Tokens | Previous ms | Updated ms | Change | Range across three rounds | Filter disabled |
|---|---:|---:|---:|---:|---:|---:|
| a | 512 | 0.6988 | 0.5773 | -17.38% | -18.81% ~ -15.55% | N/A |
| a | 2,048 | 1.0316 | 0.9423 | -8.65% | -14.13% ~ -8.65% | N/A |
| b | 512 | 7.7970 | 7.1913 | -7.77% | -7.77% ~ -5.94% | -3.37% |
| b | 2,048 | 24.1581 | 22.4964 | -6.88% | -6.88% ~ -4.71% | -2.16% |
| c | 512 | 7.8481 | 7.3846 | -5.91% | -9.02% ~ -4.32% | -3.60% |
| c | 2,048 | 24.0348 | 22.8228 | -5.04% | -9.67% ~ -5.04% | -1.75% |

Small differences on a shared GPU may not generalize. These measurements compare each native or accelerated path with the previous package. They do not isolate a single kernel change. All outputs matched the relevant reference exactly. Weights and activations also occupy GPU memory, so the cache reductions below do not apply to total memory.

### Memory and CPU bottlenecks

| Path | Previous | Updated | Quantity |
|---|---:|---:|---|
| a decoder, 480 + 32 tokens | 314,880 B | 61,440 B | Cache storage just after a block completes |
| a decoder, 2,016 + 32 tokens | 462,336 B | 208,896 B | Same conditions |
| b training indices | 10,670,400 B | 20,800 B | 2,600 updates, storing starts instead of 513 positions |
| c training indices | 7,387,200 B | 14,400 B | 1,800 updates, same calculation |
| Qwen interaction features | 14,419,968 B | 9,809,920 B | Temporary skew tensors on CPU, batch 16, length 128 |
| CPU four-tap filter | 18.28 ms | 6.22 ms | Length 2,048, width 640, batch 1 |
| CPU local attention | 19.67 ms | 16.30 ms | Same input, block length 128 |

FP32 decoder cache measurements count each storage allocation once. Median wall time over 11 pairs changed from 2.663 to 2.669 ms/token at 480 + 32 and from 2.183 to 2.369 at 2,016 + 32. In a separate 20-pair experiment, median thread CPU time changed from 1.971 to 1.787 and from 2.051 to 1.679 ms/token, respectively. Different clocks and loads prevent a conclusion about user-visible latency. Training-index memory counts only int64 indices. Qwen temporary memory is peak live storage after individual operations with BF16 inputs and an FP32 readout, excluding inputs and allocator reserves. CPU operator timings are median single-thread times in PyTorch 2.8.0 over 16 alternating pairs of five calls after four warmup pairs.

Including padding, the three shared Qwen input sets contained 8,739, 5,841 and 7,409 unique tokens. Transferring BF16 embeddings fell from 1,089,994,752 B for 152,064 rows to 62,641,152 B, 41,868,288 B and 53,107,712 B. These calculations multiply unique tokens by row size and exclude reconstruction indices, CPU reads, other layer weights and runtime. The full 7B model still incurs attention and per-layer transfers.

### Verification coverage

- On each of CPU and GPU, we compared 1,631 state tensors, 84 training outputs, 138 inference outputs and 4,936 gradients across 84 conditions in the three studies with the previous package. All matched exactly. On GPU, 66 conditions enabled the optional filter. Gradients used the original autograd path.
- GPU retraining from source texts matched the previous package at recorded precision. Study a matched 96 values for seed 10529 at 768 and 1,024 updates. Study b matched 96 for seed 15121 at 160 and 384 updates. Study c matched 30 for seed 16301 at 160 updates across standard, short, long, offset and correction-off conditions. The 1,024 count in a came from an earlier timed run. Its maximum absolute difference from the first historical record was below 5 × 10⁻⁷. These results establish neither all-seed timed reproduction nor faster training. In this timed run, b completed 240 updates and c completed 96.
- Qwen2.5-7B-Instruct ran 28 layers for 312 inputs with PyTorch 2.7.1+cu126. All 232 archived frozen margins matched. The other 80 inputs served training and development. Six feature types matched across implementations with zero error. All six b readouts returned finite values. Separate CPU checks matched 1,172 outputs and 1,978 gradients across 920 cases.
- Sixty CPU memory training runs reproduced 192 rows in five tables byte for byte. The maximum absolute difference between the online calculation and an independent expression across 231 positions was below 1.12 × 10⁻¹⁵. For multiple choice, 108 configurations using 624 synthetic examples in two orders at width 768 matched on corrections and validation metrics. This check did not repeat full inference with FLAN weights.
- We retained the original study logs and tables. The `efficiency` section of `evidence/measurements.json` contains the new measurements and raw timings for this update. Earlier integration results retain their original entries. `gpu/lineage.json` distinguishes code hashes for the first experiment, previous integration and updated implementation.

## Package contents

| Study | Historical name | Retained functionality | Cost to monitor |
|---|---|---|---|
| PCAR_v0.1a | v10 V | Fixed interaction between two prior values and cross-block retrieval | Full history read and mask in the middle layer |
| PCAR_v0.1b | v15 | C4 difference product, separate long-context memory and Qwen readout | Padding, last-layer projections and attention scope of each control |
| PCAR_v0.1c | v16 | Centered correction, ablation, semantic and memory experiments | Interaction intermediates and frozen-model input processing |

## Use and verification

Run from the package root. The CPU checks used Python 3.12, PyTorch 2.8.0, NumPy and SciPy. The GPU studies used two PyTorch versions. Each study README documents its training environment, GPU commands and interpretation limits.

~~~sh
python -B check_release.py
python -B check_release.py --inputs inputs
python -B check_release.py --recency
python -B benchmark.py --device cuda
~~~

The first command checks file integrity, the integrated API, original unit tests and recomputed aggregates. The second also checks source texts, tokens and sampled positions. Add `--model` followed by a local Qwen directory to check its assets. The third command repeats 60 CPU memory training runs. Outputs go to temporary directories. The final command measures default GPU inference. Supply a trusted earlier package root or parent of the three original study directories after `--reference` to alternate both implementations. The benchmark executes Python code from that path.

All three implementations can share a Python process.

~~~python
from pcar_common import load_version

a, b, c = [load_version(letter) for letter in 'abc']
fixed = a.LM()
pair = b.ByteLM(width=640, depth=25, mode='c4/pair')
residual = c.C4Residual(heads=10, channels=64, mode='center')
~~~

Models a and b operate on bytes. In c, `C4Residual` accepts Q, K and V. Use `replay.py lm` from the c directory for full 25-layer training.

## Shared modules

| Module in pcar_common | Shared behavior | Study-specific behavior |
|---|---|---|
| backbone.py | Embeddings, output weights, normalization, QKV, residual blocks, local attention and C4 | History in a, corrections and position signals in b and c |
| qwen.py | Final-query attention, V and HA features, standardization, role separation and interaction features | Trained readouts, correction objectives and BF16 backward passes |
| stream.py | Qwen weight streaming, rotary embeddings, 28-layer processing and logits | Batch size 32 for b and 20 for c, memory limits and file names |
| books.py, integrity.py | Text boundaries, byte tensors, token and sample verification | Restoring book 1342 in a and using the shared edition in b and c |
| corpus.py | Question construction, option swaps, deduplication and source hashing | Dataset sample counts and random call order |
| runtime.py, experiment.py | CUDA Graph creation, synchronization, resource checks, isolated working paths and source hashes | Temperature and memory conditions and training budgets |

Standard and fused CUDA training in v0.1b share the loop in `gpu/trial15.py`. The fused version additionally checks the matrix operation budget. Original entry-point names remain unchanged. The v0.1c memory and FLAN experiments remain separate because they use different inputs, objectives and evaluation criteria.

## Computational cost

Let T denote token count, d hidden width, L layer count and B fixed block length. The shared FFN and projections cost roughly O(LTd²). The table describes additional attention and interaction costs at fixed batch size.

| Path | Extra cost and bottlenecks |
|---|---|
| a local and remote reads | Local cost is O(LTBd). Each middle-layer query reads two slots from every earlier block, leaving O(T²d/B) computation and an O(T²/B) explicit mask by default. B defaults to 32. |
| a incremental decoding | Ordinary layers keep the current block and two previous slots. Middle-layer slots grow with completed blocks. Total retained state is O(LBd + Td/B). |
| b c4/pair and c 0/center | Of 25 layers, 19 use length-four filters and six use causal attention with B=128. Six layers each add O(Td) for correction. Model b pads to a block multiple by default. The original c experiments take multiple-length inputs. |
| b mem path and controls | mem uses a fixed number of cumulative statistics at layer 12. Prefix tensors in parallel training scale with T. The short and 0/short controls in b and c use quadratic full attention. |
| Qwen readout | Final-query interaction features cost O(Td) at a fixed head count. Earlier prefill still requires quadratic causal attention and per-layer weight transfers. |
| Semantic and memory experiments | FLAN incurs frozen inference and feature generation costs. The memory model uses prefix sums for one query and stores intermediate states linear in length during full training. |

v0.1a now copies only the state needed after each layer. Previously every layer's K and V referenced the original QKV storage. The v0.1c interaction readout skips unused attention outputs. Preparing V and HA together requires one attention computation. The last Qwen layer reuses QKV with the original batch sizes and sorting. These changes leave the trainable parameter count intact.

## GPU measurements from the earlier integration

We compared the original and integrated models at identical initialization on an RTX 4090 Laptop GPU with PyTorch 2.9.1+cu128, BF16 mixed precision and batch size one. CUDA Graph runs alternated order. After two warmup pairs we took the median of 12 pairs, averaging four calls per measurement. Model a measures initialization of a five-layer, width-192 decoder. Models b and c return all logits from 25 layers of width 640. The a measurements exclude additional generated tokens. These are within-study comparisons.

| Study | Tokens | Before integration (ms) | After integration (ms) | Latency change |
|---|---:|---:|---:|---:|
| a | 512 | 0.8273 | 0.7933 | −4.10% |
| a | 2,048 | 1.0525 | 1.0217 | −2.92% |
| b | 512 | 5.3072 | 5.4102 | +1.94% |
| b | 2,048 | 13.9163 | 13.9799 | +0.46% |
| c | 512 | 5.3327 | 5.3193 | −0.25% |
| c | 2,048 | 13.6985 | 13.7665 | +0.50% |

All six conditions matched outputs exactly. The small timing differences and large variability do not show a consistent speedup. Training, tokenization and full 7B inference are outside these measurements.

| a prompt length | Peak storage held by previous cache | After integration | Final cache in both |
|---|---:|---:|---:|
| 512 | 2,949,120 B | 34,560 B | 34,560 B |
| 2,048 | 11,796,480 B | 108,288 B | 108,288 B |

After each layer we summed unique tensor storage retained by the cache and recorded the maximum. At 2,048 tokens the peak fell 99.08%. The calculation excludes weights, other activations and allocator reserves. This percentage applies only to transient cache retention.

## Earlier integration checks

- We scanned for functions and methods of at least five lines with the same name and syntax tree across Python files. Of 20 original duplicate groups, 17 spanned studies. None remained after integration under that criterion. The count excludes semantic duplicates with different names or expressions.
- CPU comparisons matched byte-model states, outputs and parameter gradients across 118 conditions, 100 incremental decoding steps and 60 streaming chunks. Qwen operations matched 222 output tensors and 591 gradient tensors exactly in 144 conditions.
- Study a compared 96 windows at 768 updates and the historical stopping count for seed 10529. Maximum absolute NLL difference was below 4.97 × 10⁻⁷. In b, seed 15121 matched the recorded precision of the previous standalone replay at 160 and 384 updates. The fused implementation ran fixed-step, matrix-budget and timed paths at seed 15263. In c, 0/center with seed 16301 matched all 30 archived evaluation values after 160 updates.
- The 7B check ran 28 layers on 312 inputs. All 232 recorded logits matched. The maximum error for six correction features was zero. The remaining 80 inputs were training and development examples. The check excluded all-seed retraining of the full correction.
- We recomputed 1,602 rows across 13 tables from six historical GPU logs. These representative seeds cover less than the all-seed results in the study READMEs. Timed update counts, nondeterministic gradients in 0/short and unavailable raw logs for some auxiliary studies remain limitations.

See `evidence/measurements.json` for measurements. Original study logs and result tables are unchanged. `manifest.json` records the release hashes. You can modify the experiments for further research. The release check reports any changes to tracked files.
