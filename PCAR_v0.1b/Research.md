# PCAR v0.1b results

This study was originally called v15. Model and experiment names in the tables and equations follow the historical records. See [README.md](README.md) for commands and evidence coverage.

December 24, 2026 | Path-Conditioned Attention Reconciliation | Analysis and empirical validation

## Findings

The clearest v15 gain appeared early in training the 25-layer language model. At 7B the correction was strong enough to change predictions but often moved them in the wrong direction on new tasks. The evidence does not justify replacing the existing path by default.

| Question | Observation | Assessment |
|---|---|---|
| Did v15 recover the v14 loss? | After 384 updates, 25-layer NLL fell from 2.086318 to 1.947935. At 11.2 seconds it fell from 2.212176 to 2.076056. | Supported for the tested language model |
| Does the interaction itself help? | Disabling it at fixed weights hurt all six seeds. At 160 updates it beat a retrained uncorrected model on all ten seeds. | Supported for early training and the tested checkpoints |
| Does it beat the square and LFM2-style controls? | The pooled 160-update comparison gave 8/10 and 9/10 wins. Intervals included zero at 384 updates. At 6.4 seconds with fusion it beat the square control once in four seeds. | No consistent advantage established |
| Does it beat squares at 7B? | At 1.35 seconds accuracy was 90.372% versus 89.721% for summed squares and 89.808% for free squares. Removing the correction at fixed weights gave 90.654%. Frozen logits gave 90.842%. | Higher than some comparators, with no isolated causal benefit established |
| Did general semantic reasoning improve? | On four new tasks it fixed 73 decisions and broke 112. It also trailed the square control on a separate NLI test. | Unproven |
| Did linear scaling and throughput hold? | Fixed-width C4 and global memory scale linearly with length. Main operation count increased about 19.5% over the compressed model. | Scaling preserved. Measured efficiency depends on length and implementation. |

### Recommendations

1. Keep C4 as a candidate for short 25-layer training runs and v14 for smaller compute budgets. Pooling ten seeds was post hoc. Test independent books and longer training before generalizing.
2. Leave the final-layer correction off by default at 7B. Preserve the validated path for accuracy. For probability quality, first compare with learning just an intercept and slope on the same inputs. A larger readout signal can point the wrong way outside the development domain.
3. Separate the sign of the interaction, decision-boundary crossings and retraining effects. Individual operators have exact equivalents in prior work. A useful next experiment would withhold entire semantic tasks during training, learn how to transfer correction direction and test whether its sign holds on separate tasks.

The LFM2-style control combines short convolutions and global attention within the same byte model and trainer. It is not a comparison with a public LFM2 checkpoint. We ran public 7B weights with the backbone frozen. The largest model trained end to end had 25 layers and about 123.16 million parameters. The study does not cover new human evaluations, generative long-context reasoning or long full-parameter 7B training.

### Interpretation

The 7B follow-up fixed 19 decisions and broke 13. The entire net gain of six came from inputs whose original score was zero. Among non-ties, two decisions improved and two worsened. A small accuracy gain alone cannot establish new reasoning ability.

At batch size one and length 16,384, median forward time for the fused 25-layer model was 162.7 ms, between the LFM2-style model at 241.5 ms and compressed v14 at 134.8 ms. C4 has limited context reach. This comparison does not hold long-range retrieval performance constant.

## End-to-end training of the 25-layer model

We trained all 25 layers from random initialization with width 640, batch size one and length 512. Targets were UTF-8 bytes. Main experiments matched initialization seeds and starting positions, reversing execution order within each seed pair. Six fixed windows in each of eight test books gave 24,576 next-byte targets. Lower mean natural-log loss is better.

[Project Gutenberg](https://www.gutenberg.org/) training books were 1661, 2701 and 1342. Development used 11 and 84. The held-out books were 125, 1952, 203, 236, 4300, 1268, 36 and 55. See `provenance.json` for hashes. We retrained both v14 models on this protocol rather than reusing earlier scores. All results still reflect short training with length 512.

We explored architecture and runtime in 17 development runs. On the second seed, C3 corrected all 19 eligible layers, reaching development loss 2.20245 in 6.54 seconds. C4 corrected six layers, reaching 2.20661 in 5.80 seconds. We chose C4 before testing based on cost. A single development seed cannot establish optimality. As in v14, we used AdamW at 0.00045 with 64 linear warmup steps and a gradient norm limit of 2.

### Retrained controls

| Six-seed mean | 160 updates | 384 updates | 11.2 s cap | Mean timed updates | Time for 384 updates |
|---|---:|---:|---:|---:|---:|
| v14 interaction | 2.35063 | 2.086318 | 2.212176 | 261.3 | 17.81 s |
| v14 square | 2.35064 | 2.085795 | 2.211420 | 254.0 | 18.39 s |
| LFM2-style short | 2.20532 | 1.949516 | 2.077716 | 236.7 | 19.78 s |
| C4 without correction | 2.20467 | 1.951428 | 2.079588 | 226.7 | 20.86 s |
| C4 square | 2.20274 | 1.951962 | 2.082380 | 232.7 | 20.29 s |
| C4 interaction | 2.19998 | 1.947935 | 2.076056 | 223.3 | 21.22 s |

C4 interaction had the lowest mean loss in all three columns, by small margins over strong controls. Timed updates varied from 204 to 236 for C4 interaction, 196 to 312 for square and 172 to 288 for short. The cap and checkpoint spacing prevented identical stopping times. Timing sums actual training intervals and excludes preprocessing and evaluation.

| NLL, v15 minus comparator | Difference at 384 updates [95% interval] | Seed wins | Difference at 11.2 s [95% interval] | Seed wins |
|---|---|---:|---|---:|
| v14 interaction | −0.13838 [−0.16310, −0.11126] | 6/6 | −0.13612 [−0.17071, −0.11051] | 6/6 |
| C4 square | −0.00403 [−0.01158, +0.00313] | 4/6 | −0.00632 [−0.05009, +0.05237] | 4/6 |
| C4 without correction | −0.00349 [−0.01243, +0.00366] | 4/6 | −0.00353 [−0.04116, +0.03437] | 3/6 |
| LFM2-style short | −0.00158 [−0.00849, +0.00616] | 5/6 | −0.00166 [−0.05435, +0.04943] | 3/6 |

The percentile intervals use 20,000 resamples of seeds and books separately, preserving model pairs. They are individual intervals without simultaneous coverage across metrics. The minimum two-sided sign-flip p-value for six seeds is 2/64. Low power also precludes concluding that the true difference is zero. Fixed-update loss fell about 6.63% relative to v14 interaction. Retraining the same main architecture without correction already reduces loss by 0.13489, about 97.5% of 0.13838. The remaining 2.5% is the incremental gain from retraining with correction. This descriptive decomposition depends on comparison order and control choice.

### Interventions at fixed weights

We changed only the interaction at the 11.2-second C4 checkpoint without retraining. Values are original-path loss minus intervention loss.

| Intervention | NLL | Original minus intervention [95% interval] | Original wins |
|---|---:|---|---:|
| Remove correction | 2.079917 | −0.00386 [−0.00567, −0.00202] | 6/6 |
| Reverse sign | 2.092937 | −0.01688 [−0.02094, −0.01261] | 6/6 |
| Substitute sum of squares | 2.081276 | −0.00522 [−0.00775, −0.00263] | 6/6 |
| Substitute direct product | 2.076051 | +0.000006 [−0.00004, +0.00005] | 2/6 |

The trained network uses the sign of the interaction. An independently trained square path may still substitute for it. Direct multiplication and the scaled difference of two squares agree over the reals and differ slightly at low precision.

### Compute and stability

Active parameter counts were 123,161,600 for C4 interaction and square, 123,157,760 without correction and for short, and 103,448,320 for compressed v14. The four-cell C4 readout adds 3,840 parameters. Active parameters and time for 384 updates both increased about 19% relative to v14. Linear complexity alone does not preserve throughput.

All gradients and training curves stayed finite. The largest recorded pre-clipping norm for C4 interaction was about 14.63. Clipping occurred on 218 of 2,304 updates. Each seed saw 196,608 training bytes with context 512. This does not settle stability over long large-scale training or quality after convergence.

Our approximate matrix budget counts QKV, output, FFN and vocabulary projections plus effective QK and AV dot products in the causal triangle per byte. At width d, C4 uses 300d²+(256+6×129)d MACs, short uses 300d²+(256+6×513)d and v14 uses 252d²+(256+33)d. At d=640 these equal 123,539,200, 125,013,760 and 103,404,160. The cap for 160 C4 updates allows 158 short or 191 v14 updates. We also compared wall time because the expression omits elementwise nonlinearities, filters, normalization, actual kernel masking and recomputation, and memory traffic.

Under 11.2 seconds, differences in completed updates correlated with differences in NLL at −0.929 versus square, −0.862 versus no correction and −0.932 versus short. On the first seed, v15 completed 76 fewer updates than square and had 0.12572 higher NLL. At 384 updates on that seed, its NLL was 0.01326 lower. These are descriptive statistics from six pairs. We separated runtime variation from architecture effects without adjusting reported scores using those correlations.

## First 160 updates shared by both GPU experiments

The six main seeds had an intermediate checkpoint at 160 updates and the four CUDA follow-up seeds had a fixed endpoint there. We pooled ten seeds post hoc only at this point. Comparisons paired runs within each implementation. For 20,000 resamples we retained six and four seeds per implementation and used the same eight-book draws across both. The backward passes round differently. Reusing the same books does not yield 16 independent books.

| Comparator | Mean NLL | v15 difference [95% interval] | v15 wins | Holm p |
|---|---:|---|---:|---:|
| C4 interaction | 2.203967 | Reference |  |  |
| C4 uncorrected | 2.209077 | −0.005110 [−0.007468, −0.002823] | 10/10 | 0.00977 |
| C4 square | 2.207601 | −0.003633 [−0.006007, −0.000987] | 8/10 | 0.01758 |
| LFM2-style | 2.208938 | −0.004971 [−0.007407, −0.002613] | 9/10 | 0.00977 |
| v14 interaction | 2.346405 | −0.142437 [−0.159768, −0.126023] | 10/10 | 0.00977 |
| v14 square | 2.346403 | −0.142436 [−0.159749, −0.126009] | 10/10 | 0.00977 |

We enumerated all 1,024 sign assignments under exchangeability of each seed's difference under the null, holding books fixed. Holm adjustment covers only the five comparisons in this table. It excludes checkpoint selection and earlier architecture searches. The result is exploratory. The 0.003633 NLL reduction versus C4 square corresponds to about 0.36% lower byte perplexity, a small gain.

At 160 updates the gain recurred with the same main architecture. Persistence beyond 384 updates and the lowest loss for a given time remain uncertain. Under the 6.4-second fused follow-up, square averaged 151 updates and v15 averaged 141. The NLL difference versus square was +0.029705. Only one of four seeds favored v15, limiting claims of real-time benefits from early training efficiency.

## CUDA follow-up with new seeds

After the main experiment we changed kernels and repeated training for four new seeds and six methods. The corrected, uncorrected and square variants shared fused code. The LFM2-style control used the same four-tap operation. Earlier v14 retained its implementation. Reusing the books precludes an independent test on new documents.

Initially, the PyTorch backward thread had a CUDA context problem and mixed precision caused model output differences up to 0.0078125. We bound the original context during kernel calls, restored it afterward and separated FP32-promoted square operations from BF16. The historical study recorded initial checks under `gpu/initial`. Only operations that passed verification entered training.

After the fix, maximum forward error was zero across 36 operator sizes and paths. On a 13-layer model of width 128, five modes also showed zero output differences and zero changes after future-token perturbations. Backward uses derivatives of the original polynomial and accumulates taps in FP32, so gradients can differ from the reference. The largest relative norm difference was 0.00694. Both v15 and square used the same procedure.

| Path | NLL at 160 updates | NLL under matrix budget | Updates under cap | NLL at 6.4 s | Mean timed updates |
|---|---:|---:|---:|---:|---:|
| C4 interaction | 2.209955 | 2.209955 | 160 | 2.255603 | 141.0 |
| C4 square | 2.214898 | 2.214898 | 160 | 2.225898 | 151.0 |
| C4 without correction | 2.215686 | 2.215686 | 160 | 2.271464 | 139.0 |
| LFM2-style | 2.214364 | 2.224960 | 158 | 2.258497 | 141.0 |
| v14 interaction | 2.340067 | 2.278436 | 191 | 2.341439 | 159.0 |
| v14 square | 2.340052 | 2.278344 | 191 | 2.345688 | 158.8 |

The following matrix-budget differences have exploratory intervals from four seeds.

- Versus C4 square, −0.004943 [−0.008470, −0.002035], 4/4 seed wins
- Versus C4 without correction, −0.005731 [−0.009380, −0.003077], 4/4 seed wins
- Versus LFM2-style, −0.015005 [−0.033689, +0.001824], 3/4 seed wins
- Versus v14 interaction, −0.068481 [−0.087383, −0.049709], 4/4 seed wins

The following training-time differences also have exploratory intervals from four seeds.

- Versus C4 square, +0.029705 [−0.021539, +0.091354], 1/4 seed wins
- Versus C4 without correction, −0.015861 [−0.068844, +0.031597], 2/4 seed wins
- Versus LFM2-style, −0.002894 [−0.022069, +0.018245], 3/4 seed wins
- Versus v14 interaction, −0.085836 [−0.154004, −0.003414], 3/4 seed wins

### Batch-one forward pass through all 25 layers

On the same GPU with randomly initialized weights, we computed all 25 layers and the 256 byte logits. We prepared a graph per sequence length and replayed it with changed inputs. Two passes reversed execution order. Timings include synchronization and input buffer copies and exclude setup. Medians are in ms. These measurements cover prefill, distinct from cached single-token decoding.

| Length | v14 interaction | Original C4 | Fused C4 | Fused C4 square | Fused without correction | Fused LFM2-style | Original global extension |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4.925 | 6.159 | 6.085 | 5.216 | 3.693 | 4.570 | 7.420 |
| 2048 | 13.257 | 16.685 | 14.775 | 14.712 | 14.525 | 16.795 | 16.611 |
| 8192 | 56.194 | 72.581 | 69.243 | 67.068 | 66.480 | 100.261 | 75.888 |
| 16384 | 134.817 | 177.650 | 162.687 | 159.540 | 157.179 | 241.540 | 184.946 |

Original versus fused C4 compares implementations of the same model. Differences relative to v14 also reflect model size and layer composition. A training advantage for the global extension remains unverified. Do not combine its speed here and synthetic long-distance accuracy as evidence of real-document performance in a single model.

### Final 7B query

We cached final-layer QKV and the input to the last block. Timings use graph replay with synchronization at both endpoints. Similar paths differed substantially in the first sequential run. In the second, we shuffled methods within each batch and immediately reversed the order, measuring each 120 times. All models processed the same inputs on each repetition. Units are ms.

| Path | Initial B1 median | Interleaved B1 median | Interleaved B1 p95 | Interleaved B64 median | Interleaved B64 p95 |
|---|---:|---:|---:|---:|---:|
| v15 | 2.0163 | 1.4765 | 1.6962 | 2.5790 | 2.9522 |
| Sum of squares | 1.2716 | 1.4776 | 1.7138 | 2.5590 | 3.1682 |
| Free squares | 2.6819 | 1.4813 | 1.7619 | 2.5686 | 2.9538 |
| HA2 | 1.2107 | 1.2511 | 1.4389 | 1.8194 | 2.0281 |
| Fixed V | 1.1956 | 1.2878 | 1.4904 | 1.9578 | 2.5453 |
| v14 | 1.3614 | 1.5685 | 1.8010 | 3.0203 | 3.4657 |

The table cannot establish end-to-end 7B latency or training throughput. The shared first 27 layers and final QKV projection had already run. Comparing only time caps misses precomputation, while comparing only update counts misses actual speed differences.


At length 16,384, fused C4 throughput was about 1.09 times the original implementation and 1.48 times short with global attention. It took about 20.7% longer than compressed v14. C4's limited reach gives it different context access from global models. The extension with distant statistics had a median of 184.9 ms.

The first 7B measurement showed a large B1 difference between v15 and square. Interleaved medians were 1.4765 and 1.4776 ms. The 0.0011 ms gap has little practical significance. Interleaved latency fell about 5.9% at B1 and 14.6% at B64 relative to v14. Both batches were slower than HA2 and fixed V. The discrepancy between rounds makes the initial ranking unreliable.

## Qwen2.5-7B-Instruct transfer

We used local weights from revision `a09a35458c702b33eeacc393d103063234e8bc28` of the family described in the [model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Inputs contained 39–128 tokens. All new questions passed through 28 layers. We saved QKV and pre-final-block states. Extraction recorded 147.6 seconds for forward computation and storage. Comparing the first two rows of each layer's first minibatch against direct FP32 attention gave maximum relative norm error 0.001760. This sample does not verify every weight or row.

Training used 832 WinoGrande and COPA-family pairs (1,664 rows). Development used 176 pairs (352 rows). For each comparator and budget, we selected between learning rates 0.006 and 0.024 using the same development seed and retrained on six separate seeds. All 7B parameters remained frozen. Correction gradients passed through the original output projection and nonlinear FFN for the final query. Budgets were 78 updates on shared inputs or 1.35 seconds of training, excluding shared backbone prefill, graph setup and validation.

The main test used 288 questions each from [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag), [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc), [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) and [PIQA](https://huggingface.co/datasets/ybisk/piqa). For multiple-choice items we kept the correct answer and one random distractor. PIQA retained both original choices. We added swapped orders and treated them as paired observations. This can be easier than official multiple choice. We excluded token sequences identical to previous inputs. Exposure of the pretrained model to the source texts remains uncontrolled.

The model received no answer rules, answer position, task ID or question-pair ID as inference features. Humans specified the prompt format, binary choices and order-swapping protocol. We first averaged accuracy and NLL over both orders of each question. Both-orders accuracy requires two correct answers. These metrics provide limited evidence about semantic reasoning.

### Mean across the four primary tasks

| Model | Accuracy at 78 (%) | NLL at 78 | Both orders at 78 (%) | Accuracy at 1.35 s (%) | NLL at 1.35 s | Both orders at 1.35 s (%) | Mean timed updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen backbone logits | 90.842 | 0.71934 | 86.632 | 90.842 | 0.71934 | 86.632 | 0.0 |
| HA2 | 90.336 | 0.27473 | 85.764 | 90.213 | 0.27677 | 85.214 | 319.7 |
| Retrained fixed V | 90.321 | 0.27854 | 85.605 | 89.779 | 0.27379 | 84.158 | 312.7 |
| v13 interaction | 90.220 | 0.27097 | 85.301 | 90.126 | 0.25101 | 84.795 | 269.3 |
| v13 square | 90.357 | 0.27181 | 85.851 | 90.314 | 0.25839 | 85.503 | 257.7 |
| v14 joint | 90.379 | 0.27580 | 85.778 | 89.844 | 0.27185 | 84.361 | 245.0 |
| v14 square | 90.401 | 0.27067 | 85.938 | 89.938 | 0.27145 | 84.491 | 241.0 |
| Fixed V, CE | 90.111 | 0.25189 | 84.954 | 89.894 | 0.24825 | 84.332 | 302.7 |
| v15, CE | 90.480 | 0.24395 | 85.865 | 90.336 | 0.23437 | 85.547 | 271.7 |
| Linear | 90.271 | 0.26930 | 85.489 | 90.169 | 0.24905 | 84.867 | 258.7 |
| Energy | 89.699 | 0.27873 | 83.464 | 89.721 | 0.26419 | 83.869 | 257.7 |
| Shift by 53 channels | 90.140 | 0.26123 | 84.722 | 90.343 | 0.24383 | 85.576 | 265.3 |
| Free squares | 89.735 | 0.27080 | 83.681 | 89.808 | 0.25676 | 83.883 | 262.0 |
| Disabled at fixed weights | 90.184 | 0.25506 | 85.229 | 90.654 | 0.23812 | 86.415 | 255.7 |
| v15 interaction | 90.111 | 0.26082 | 84.534 | 90.372 | 0.24373 | 85.576 | 255.7 |

Fixed V refers to the structure that reads two prior positions. We retrained the readout coefficients and probability calibration. We also refitted v13 and v14 with the same loss and ordering. The calculations exclude previously reported scores. The structure and pretrained backbone remain fixed. The frozen baseline uses no additional training.

### Paired differences between v15 and controls

Accuracy and both-orders accuracy are in percentage points. NLL uses natural logarithms. Positive accuracy differences and negative NLL differences indicate improvement. The 95% intervals resample questions and seeds together.

| Budget | Comparator | Accuracy difference [95%] | NLL difference [95%] | Both-orders difference [95%] |
|---|---|---:|---:|---:|
| 78 updates | HA2 | -0.224 [-0.666, +0.195] | -0.01391 [-0.01834, -0.00890] | -1.230 [-2.112, -0.376] |
| 78 updates | Retrained fixed V | -0.210 [-0.651, +0.217] | -0.01772 [-0.02320, -0.01161] | -1.071 [-1.953, -0.203] |
| 78 updates | v14 joint | -0.268 [-0.702, +0.152] | -0.01498 [-0.01985, -0.00943] | -1.244 [-2.112, -0.391] |
| 78 updates | Energy | +0.412 [-0.051, +0.911] | -0.01791 [-0.02515, -0.00869] | +1.071 [+0.058, +2.156] |
| 78 updates | Linear | -0.159 [-0.550, +0.203] | -0.00848 [-0.01251, -0.00346] | -0.955 [-1.736, -0.260] |
| 78 updates | Shift by 53 channels | -0.029 [-0.398, +0.340] | -0.00042 [-0.00286, +0.00214] | -0.188 [-0.781, +0.448] |
| 78 updates | Free squares | +0.376 [-0.130, +0.977] | -0.00998 [-0.01551, -0.00417] | +0.854 [-0.217, +1.982] |
| 78 updates | Disabled at fixed weights | -0.072 [-0.470, +0.318] | +0.00576 [+0.00425, +0.00734] | -0.694 [-1.403, +0.014] |
| 1.35 s | HA2 | +0.159 [-0.188, +0.550] | -0.03304 [-0.03733, -0.02872] | +0.362 [-0.246, +1.013] |
| 1.35 s | Retrained fixed V | +0.593 [+0.065, +1.165] | -0.03006 [-0.03841, -0.02140] | +1.418 [+0.535, +2.402] |
| 1.35 s | v14 joint | +0.528 [+0.072, +1.013] | -0.02811 [-0.03605, -0.02021] | +1.215 [+0.434, +2.011] |
| 1.35 s | Energy | +0.651 [+0.217, +1.114] | -0.02046 [-0.02741, -0.01456] | +1.707 [+0.940, +2.546] |
| 1.35 s | Linear | +0.203 [-0.224, +0.651] | -0.00531 [-0.00855, -0.00217] | +0.709 [+0.043, +1.476] |
| 1.35 s | Shift by 53 channels | +0.029 [-0.420, +0.499] | -0.00010 [-0.00277, +0.00247] | +0.000 [-0.767, +0.752] |
| 1.35 s | Free squares | +0.564 [+0.101, +1.128] | -0.01303 [-0.01781, -0.00876] | +1.693 [+0.738, +2.821] |
| 1.35 s | Disabled at fixed weights | -0.282 [-0.658, +0.072] | +0.00562 [+0.00341, +0.00788] | -0.839 [-1.476, -0.231] |

We also recorded two-sided seed-level sign-flip tests with Holm adjustment for five primary controls, three metrics and two budgets. With six seeds the smallest possible two-sided p-value is 0.03125, above the first Holm threshold of 0.05/30. This design cannot establish adjusted significance. Report uncertainty and effect size together. Lack of significance does not establish no difference. Table intervals are individual intervals.

### Decisions crossing the correctness boundary

The main evaluation comprises 1,152 questions × two orders × six seeds, or 13,824 decisions. The counterfactual evaluation covers 270 previously used WinoGrande pairs and 500 BCOPA-CE pairs, for 9,240 decisions. Within each counterfactual pair the context changes and the correct answer flips while option order stays fixed. Counts are totals. Percentage-point changes weight both tasks equally. The reference disables correction at fixed weights.

| Evaluation | Budget | Model | Fixed | Broken | Net change (pp) | Mean absolute shift | First-order NLL term | Curvature cost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| New items | 78 updates | v14 | 3 | 4 | -0.007 | 0.008359 | +0.0000799 | +0.0000142 |
| New items | 78 updates | v15 | 125 | 135 | -0.072 | 0.230144 | +0.0009184 | +0.0048387 |
| Counterfactuals | 78 updates | v14 | 3 | 3 | +0.000 | 0.010477 | -0.0003775 | +0.0000244 |
| Counterfactuals | 78 updates | v15 | 156 | 179 | -0.319 | 0.277701 | -0.0037863 | +0.0083469 |
| New items | 1.35 s | v14 | 1 | 3 | -0.014 | 0.002273 | -0.0000077 | +0.0000047 |
| New items | 1.35 s | v15 | 73 | 112 | -0.282 | 0.224005 | +0.0015910 | +0.0040249 |
| Counterfactuals | 1.35 s | v14 | 1 | 3 | -0.031 | 0.002428 | +0.0000225 | +0.0000053 |
| Counterfactuals | 1.35 s | v15 | 136 | 149 | -0.108 | 0.296389 | -0.0107598 | +0.0086119 |

### Accuracy by task

| Budget | Task | Frozen backbone (%) | Fixed V (%) | Sum of squares (%) | Free quadratic (%) | Correction off (%) | v15 % | v15 both inputs correct (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 78 updates | HellaSwag | 86.806 | 85.590 | 84.549 | 84.520 | 85.243 | 84.983 | 77.431 |
| 78 updates | ARC-C | 96.701 | 96.557 | 95.978 | 96.296 | 96.528 | 96.209 | 94.387 |
| 78 updates | OBQA | 93.576 | 92.940 | 93.056 | 93.027 | 93.200 | 93.403 | 89.294 |
| 78 updates | PIQA | 86.285 | 86.198 | 85.214 | 85.098 | 85.764 | 85.851 | 77.025 |
| 78 updates | wino | 66.667 | 67.840 | 67.469 | 67.778 | 68.025 | 67.469 | 40.432 |
| 78 updates | bcopa | 75.800 | 76.050 | 75.850 | 75.900 | 75.933 | 75.850 | 51.767 |
| 1.35 s | HellaSwag | 86.806 | 83.825 | 84.635 | 84.809 | 85.735 | 85.648 | 79.745 |
| 1.35 s | ARC-C | 96.701 | 96.209 | 96.354 | 96.470 | 96.788 | 96.644 | 95.486 |
| 1.35 s | OBQA | 93.576 | 92.911 | 92.969 | 92.911 | 93.461 | 93.345 | 89.352 |
| 1.35 s | PIQA | 86.285 | 86.169 | 84.925 | 85.041 | 86.632 | 85.851 | 77.720 |
| 1.35 s | wino | 66.667 | 67.160 | 67.747 | 67.531 | 67.407 | 67.407 | 39.938 |
| 1.35 s | bcopa | 75.800 | 76.200 | 75.850 | 76.050 | 76.100 | 75.883 | 51.867 |

### Refitting the correction scale on development data

For each path, we fit a logistic regression with three parameters on the same 352 development rows. The terms were the path logit, an intercept and an additional correction. We added 0.5 × [0.01(main coefficient − 1)² + 0.01(intercept)² + 0.001(additional coefficient)²] to binary cross-entropy. We refit the reference path independently. This supplementary diagnostic reuses the development sample without additional validation data. The primary results stand separately.

At 78 updates, the mean additional coefficient was +0.4412. Refitting with the cross term gave 89.959% accuracy and 0.24675 NLL. Refitting without it gave 89.981% and 0.24598.

At 1.35 seconds, the mean additional coefficient was +0.2763. Refitting with the cross term gave 89.967% accuracy and 0.24503 NLL. Refitting without it gave 89.981% and 0.24610.

## What changed at 7B and what remains unresolved

### The correction reached the decision boundary

On the same new items under the time limit, the mean absolute logit shift rose from 0.002273 for v14 to 0.224005 for v15. Across matched seeds and items, the number of flipped decisions, including fixes and regressions, rose from 4 to 185. These counts do not measure a gain in accuracy or throughput. Replaying 3,844 inputs with the first fixed seed gave a mean total variation distance of 0.03038 between the two v15 roles and a maximum of 0.09063. For both centered vectors, the absolute sum stayed below 9.2×10⁻⁸ and the supports had zero overlap. The reconstructed raw scores and direct corrections matched the stored values for all 9 models.

### Separating the sources of the apparent gain

Under the time limit, v15 gained +0.651 pp in accuracy and −0.02046 in NLL against the sum of squares, and +0.564 pp and −0.01303 against the free quadratic. These comparisons use separately trained models. They cannot establish an independent benefit from the cross term. With weights fixed, enabling the sum of squares raised NLL by 0.01728 and enabling the free quadratic raised it by 0.01672. The increase was smaller for v15.

| Time limit, toggling only the named branch in each model | Accuracy off (%) | Accuracy on (%) | NLL off | NLL on |
|---|---:|---:|---:|---:|
| v15 | 90.654 | 90.372 | 0.23812 | 0.24373 |
| Energy | 90.791 | 89.721 | 0.24692 | 0.26419 |
| Free squares | 90.791 | 89.808 | 0.24005 | 0.25676 |
| v15, CE only | 90.611 | 90.336 | 0.22832 | 0.23437 |

The accuracy difference between v15 and a control with channels shifted by 53 positions was +0.029 pp [−0.420, +0.499]. This gives little evidence that the specific channel pairing captured a semantic relation. Raw accuracy was 90.842% for the frozen backbone and 90.871% for v15 before affine calibration. Applying the affine calibration and then the cross term reduced accuracy to 90.654% and 90.372%, respectively. The uncalibrated raw scores had a high NLL of 0.64692. Probability quality and classification accuracy require separate evaluation.

### The correction direction failed to transfer from development data

Let z be the logit with the correction off and d the additional logit. Define L(α) as the mean binary cross-entropy of z+αd. We used each sample's labels retrospectively to find the optimal scales in the table. These values serve only to interpret the results and were never used as test model coefficients.

| Time limit | L′(0) | L(1)−L(0) | Sample-optimal scale, 0 to 10 |
|---|---:|---:|---:|
| Development, 352 rows | −0.009984 | −0.001955 | 0.622 |
| Four new tasks | +0.001591 | +0.005616 | 0.000 |
| WinoGrande | −0.020756 | −0.009020 | 0.879 |
| BCOPA-CE | −0.000764 | +0.004724 | 0.070 |

On the new tasks, both the first-order term (+0.001591) and curvature (+0.004025) increased loss. By convexity, no positive shared scale can improve on a scale of zero in this setting. At 78 fixed updates, the first-order term was also positive (+0.000918). The claim applies only to the fixed correction vector and evaluation sample. Query-specific coefficients or different learned features remain possible.

Under the time limit, enabling the correction changed accuracy by −0.087 pp on HellaSwag, −0.145 pp on ARC-Challenge, −0.116 pp on OpenBookQA and −0.781 pp on PIQA. PIQA accounted for most of the damage, but all four tasks moved in the same direction. On context reversals, WinoGrande NLL improved with unchanged accuracy, while BCOPA-CE accuracy fell by −0.217 pp. Training and development excluded items from the four primary tasks. Transfer beyond English binary choices or to other backbone families remains unproven.

## Separate follow-up experiment at 7B

After seeing the primary results, we added a variant that separates prediction direction from confidence to reduce regressions on new tasks. We did not retune the primary evaluation. We reused 384 WiC items, 208 RTE items and 320 binary versions of CommonsenseQA items from v14. We report 30 CB items separately. Each item appeared in both option orders. The design was new to v15, but these samples had already been used in earlier studies.

We assigned alternating signed relation features to two channel groups. Let d and h be their respective readouts and z the V path score calibrated using only a positive slope. Then

\[
z'=z\exp(0.5\tanh h)+0.2\tanh d.
\]

The first term changes confidence while preserving the sign of the score. The second can change the sign. If \(|z|>0.2\exp(0.5)\approx0.32975\), then \(|z\exp(0.5\tanh h)|>0.2\), so the decision cannot change. This guarantee holds even when the main path is wrong. It limits both the errors that can be fixed and the correct predictions that can be lost. The reference is the score from the same trained weights with the correction disabled. The guarantee does not extend to frozen Qwen's raw scores.

We matched compute across the cross term, sum of squares, linear and free quadratic variants. We trained them with CE alone and no intercept. V without correction and HA2 also used no intercept. The original v15 CE row retains its intercept. For each of 7 methods we compared two learning rates on a development seed, then trained for 78 updates on each of 6 new seeds. This post hoc comparison matched update counts. We did not repeat the time-matched experiment.

| Variant | Accuracy (%) | NLL | Both inputs correct (%) | Training (s) |
|---|---:|---:|---:|---:|
| Frozen raw score | 76.410 | 2.501514 | 73.608 | N/A |
| HA2 | 76.584 | 0.482061 | 73.739 | 0.295 |
| Fixed V | 77.132 | 0.478349 | 74.637 | 0.307 |
| Original v15 CE | 76.809 | 0.480646 | 74.371 | 0.395 |
| Sum of squares | 76.775 | 0.476717 | 74.445 | 0.443 |
| Free squares | 76.817 | 0.478175 | 74.501 | 0.432 |
| Linear | 77.051 | 0.479439 | 74.747 | 0.401 |
| Disabled at fixed weights | 76.927 | 0.476631 | 74.399 | N/A |
| Separate sign and confidence | 76.969 | 0.477673 | 74.503 | 0.450 |

Enabling this term with the model state fixed produced 19 fixes and 13 regressions. Giving equal weight to the three tasks yielded an accuracy difference of +0.0420 pp [-0.1506, +0.2392] and an NLL difference of +0.001042 [-0.000294, +0.002480]. We computed the intervals from 6,000 paired resamples. We report this post hoc variant separately from the primary evaluation.


We split the 19 fixes and 13 regressions by whether the original scores were tied. Of 43 decisions with a zero score before correction, 17 improved and 11 regressed. Among nonzero scores, 2 improved and 2 regressed. All 6 net additional correct decisions came from ties. Task weights differ, so this count cannot be converted directly into the reported accuracy difference. These results do not establish better reasoning when the original scores already favored one choice.

The follow-up cross term reached 76.969% accuracy, above the original v15 CE at 76.809% and below fixed V at 77.132% and the linear variant at 77.051%. A mathematical guarantee of sign preservation does not imply a performance advantage. The public API retains the variant as an option.

## Independent supplementary checks

### Natural language inference with frozen DeBERTa

We used stored features from the [DeBERTa NLI model](https://huggingface.co/cross-encoder/nli-deberta-v3-small). We trained on MultiNLI and ANLI R3 and evaluated on 3,298 rows from SciTail, SICK and ANLI R1 and R2. This separate v15 implementation aligns a covariance matrix for two spans with the residual, then reads it out using singular vectors. It uses different weights and a different experiment from the layer 25 path. We classify this check as exploratory because it reuses items from v14.

| Mean over 10 seeds | Balanced NLL | Balanced accuracy (%) | Overall accuracy (%) |
|---|---:|---:|---:|
| v13 | 0.733152 | 66.720 | 68.048 |
| v14 | 0.731849 | 66.457 | 67.980 |
| v15 | 0.695435 | 66.813 | 68.215 |
| Quadratic | 0.692863 | 67.040 | 68.276 |
| Retrained shared path | 0.694737 | 67.074 | 68.165 |
| Frozen backbone | 1.734220 | 66.137 | 71.294 |

Relative to the quadratic control, v15 changed balanced accuracy by −0.227 pp [−0.735, +0.256] and balanced NLL by +0.002573 [−0.002666, +0.009041]. Enabling the correction recovered 1.023 pp and lost 1.015 pp, nearly canceling out. Distribution shift and probability calibration remain central challenges.

### Independent checks with a small Transformer on CPU

After examining 45 development settings, we trained 10 methods on each of 8 seeds. The small v15 model uses local attention in the middle of 5 layers and short convolutions with correction in the others. At 320 fixed updates, v15 achieved an NLL of 2.297343 against 2.361053 for v14 and scored lower on all 8 seeds. The quadratic variant achieved 2.296490. The difference of +0.000853 relative to the quadratic had an interval of [−0.011565, +0.013359]. On 284 WinoGrande pairs, accuracy was 50.15% and both items were correct in 4.09% of pairs.

The initial 4.5 CPU-second experiment gave 2.310674 for v15 and 2.389307 for the quadratic. Average update counts differed at 305 and 241. We interleaved the run order, used C++ operators for all four groups and retrained on 8 new seeds. NLL was 2.215718 for v15, 2.214742 for the quadratic, 2.218334 without correction and 2.209412 for the LFM variant. The earlier time-budget advantage did not reproduce. The 2.00 to 3.76× speedup measured for isolated CPU convolution and correction operators does not generalize to GPU or full-model performance.

### Conditions for success and counterexamples

For each independent source sample we constructed 8 combinations of within-role permutations and role swaps and trained with 12 seeds. On an antisymmetric rank-2 target, the signed correction achieved 81.185% and the fixed sum of squares achieved 50.000%. A freely weighted combination of two squares achieved 81.185% and a separate rank-2 refit reached 82.894%. The maximum logit difference from a bilinear matrix built with the same coefficients as the signed correction was 7.11×10⁻¹⁵. When the target required only addition, the correction alone scored 50%. When the relation fell outside the support, all methods scored 50%. The synthetic target was designed around the relation operator, so these results provide no evidence of natural language reasoning.

### Long-context retrieval and linear cost

At fixed depth, the default C4 cannot reach distant tokens directly. The global extension reads the full history through four groups of cumulative statistics. On small inputs, differences from a directly computed dense distribution were below 10⁻¹⁰ for outputs and 10⁻⁹ for gradients. The following separate stress test constructs target and distractor keys in the limit where a query strongly selects one channel. At each length we used 6 seeds × 256 inputs and interventions of opposite sign. The scores characterize this construction only.

| History length | Default accuracy (%) | Sharp accuracy (%) | Mean target mass, default | Mean target mass, sharp |
|---:|---:|---:|---:|---:|
| 128 | 100.00 | 100.00 | 0.934 | 0.999 |
| 512 | 100.00 | 100.00 | 0.772 | 0.993 |
| 2,048 | 99.87 | 99.93 | 0.451 | 0.970 |
| 8,192 | 95.51 | 99.87 | 0.167 | 0.884 |
| 32,768 | 74.35 | 97.46 | 0.047 | 0.646 |

The benefit of widening the key score gap applies only to this synthetic distribution. Sharpening can also amplify a strong distractor. The cost of the global path in the full model and this retrieval experiment require separate interpretation.

## Reproduction and scope of citation

See `results.csv` for the primary comparisons, `provenance.json` for input and model versions, and `large` for the trained output heads. Diagnostic values reflect the runs at the time of reporting. The archive omits large backbone weights and intermediate caches.

The mathematical appendix below compares prior work. External references establish the shared design elements and comparison context. All reported numbers come from our experiments or from reanalysis of archived v14 results where indicated. They are independent of official leaderboard scores.

---

# PCAR v0.1b mathematics and implementation

December 24, 2026 | Independent research | Path-Conditioned Attention Reconciliation

## 1. Hypothesis

With the architecture and inputs held fixed, does adding signed dependence between two roles improve prediction beyond the effects of individual importance and the sum of squares? We distinguish three differences. Negative differences indicate lower loss.

\[
\begin{aligned}
\Delta_\mathrm{total}&=L(M_\times)-L(M_{14}),\\
\Delta_\mathrm{relation}&=L(M_\times)-L(M_\mathrm{none}),\\
\Delta_\mathrm{backbone}&=L(M_\mathrm{none})-L(M_{14}).
\end{aligned}
\]

The first difference equals the sum of the second and third. Each compares retrained models. We prioritize experiments that change one identified condition at a time. A separate comparison switches off only the correction at fixed weights to measure the model's reliance on it. Because the main path has adapted to the correction, this comparison cannot estimate the gain from retraining.

## 2. Decomposing the v14 loss

### 2.1 Quadratic control

Let \(u,v\) be the two v14 contrasts. A single sign change between the same squares \(A=(u+v)^2,B=(u-v)^2\) yields the relation term \(C=(A-B)/4=uv\) or the energy \(E=(A+B)/4=(u^2+v^2)/2\). They have different symmetries. Under \(v\mapsto-v\), \(C\) changes sign and \(E\) stays fixed.

Let \(z\) be the main prediction, \(h\) a candidate correction and \(e=y-z\) the error. The optimal real coefficient and the resulting reduction in squared error are
\[
a^\star=\frac{\mathbb E[eh]}{\mathbb E[h^2]},\qquad
G(h)=\frac{(\mathbb E[eh])^2}{\mathbb E[h^2]}
\]
If the denominator vanishes, the reduction is zero. Expand \(\mathbb E[(e-ah)^2]\) and complete the square to obtain the result. When refitting the linear main path, first residualize both \(e,h\) against it. A relation term cannot win if its normalized error alignment falls below that of the energy. When the error is conditionally symmetric in the sign of \(v\), the cross term can cancel in expectation.

Logit loss imposes a stricter condition. For \(\ell(z,y)=\log(1+\exp z)-yz\), we have

\[
\ell(z+d)-\ell(z)=(\sigma(z)-y)d+
d^2\int_0^1 (1-s)\sigma(z+sd)(1-\sigma(z+sd))\,ds.
\]

The second term lies between zero and \(d^2/8\). Thus mean signed alignment \(\mathbb E[(y-\sigma(z))d]>\mathbb E[d^2]/8\) is sufficient. Failure to meet this condition alone is inconclusive. If mean alignment is nonpositive, no positive shared scale can reduce the loss. For multiclass problems, replace \(\sigma-y\) with \(p-e_y\) and use \(\mathrm{diag}(p)-pp^\top\) for the curvature.

On v14 counterfactual pairs under the time limit, the spread correction had a first-order term of −0.00000434 and a curvature cost of +0.00002299. By convexity, all shared scales at or above the original magnitude give higher loss than disabling the correction, provided the observed residual direction stays fixed.

### 2.2 How information is lost

For the two v14 partitions, fix \(p_i,q_j\) and let \(P_A=\sum_{i\in A}p_i\), \(Q_B=\sum_{j\in B}q_j\). Then

\[
u=\tfrac12 P_A\mathrm{Cov}_{p|A}(x,V),\qquad
v=\tfrac12 Q_B\mathrm{Cov}_{q|B}(y,V).
\]

Taking a product multiplies both set masses and both covariances. The signal shrinks if active mass concentrates on one side or if keys or values vary little. Reading the same values on both sides as \(\sum_{ij}\Delta_{ij}V_i\odot V_j\) exactly cancels the antisymmetric part of \(\Delta\). To see this, swap the indices and average the two expressions.

The uniform prefix operator has the form \(16\tanh(Q)U_AU_B/(t(t-1))\) per scalar channel, where \(U_A=\tfrac12\sum_{i\in A}(x_i-\bar x_A)(V_i-\bar V_A)\) and the other side is analogous. Assume \(|x_i|\le1,|V_i|\le M\) and fix all other states and the final query. Changing one token in each partition gives an absolute mixed finite difference at most \(64 M^2/[t(t-1)]\). This follows from the separable product and a bound of \(2M\) on the change at one position in each set. The bound covers the direct effect of a single sparse pair. It does not cover simultaneous changes to multiple pairs or recomputation of earlier layers.

### 2.3 Why score changes failed to improve 7B accuracy

Assign ties to A. A fix requires exactly \(z\le0,z+d>0\) when B is correct or \(z>0,z+d\le0\) when A is correct. The condition \(|d|\ge |z|\) is necessary. Direction and tie handling also matter. We record correction magnitude, direction, boundary crossings and losses of previously correct decisions separately.

Under the time limit on the three primary v14 tasks, scores changed for only 159 of 10,944 decisions. Among 2,810 original errors, 23 moved toward the answer and none crossed the boundary. One previously correct decision regressed. Even with an optimal nonnegative scale per original item and seed, the ceiling was 76.780961%, below the quadratic's 76.792090%. The exact maximum under a single shared scale was 76.57719%. These sample bounds do not extend to the population or to retrained models.

For each input, if \(d=0\), no scale can change its score. If \(d\ne0\), the sole threshold is \(-z/d\). Checking every nonnegative threshold and intervening interval gives the finite-sample optimum for a shared scale. With arbitrary nonnegative scales per item, the ceiling equals the original fraction correct plus the fraction of all decisions that were wrong but could move toward the answer. The resampling interval for the difference between this ceiling and the quadratic was [−0.538, +0.501] pp. The tiny sample difference and the structural limitation are distinct.

The time-matched NLL difference between v14 pair and v13 cross was −0.019920. Swapping the raw scores and affine calibrations between the models and averaging over both orders attributed −0.024881 to calibration and +0.004961 to raw scores. Enabling the relation term at fixed state changed NLL by −0.0000295. The affine calibration has a positive slope and an intercept. Adjusting temperature and intercept can reduce loss without improving the ranking.

### 2.4 Explaining the gap to the LFM2-style hybrid

The outer 24 layers of compact v14 use \(a+a\odot b\) with \(a=V_{t-1},b=V_{t-2}\). The mixer alone has zero direct derivative with respect to \(V_t\). The residual connection retains current information. The LFM2-inspired control uses \(q_t\odot\sum_{j=0}^3 w_j\odot k_{t-j}\odot v_{t-j}\) in 19 layers. It separates \(k_t,v_t\) and can learn the coefficients at each lag. Another 6 layers use global causal attention.

In the 22.4-second v14 experiment, the prefix minus short difference was +0.087710 NLL. With the same prefix weights and correction off, the gap to short was +0.087832. Restoring the correction changed it by −0.000122. The correction alone explains little of the gap. Layer-specific QKV, filters, global communication and parameter counts all changed together, preventing attribution to a single cause.

## 3. v15 architecture

### 3.1 Shared principle

Let \(p,q\) each have unit mass on disjoint supports. For \(x_i,y_j\in[-1,1]\), define
\[
 f_i=p_i(x_i-\mathbb E_p x)/2,\quad
 g_j=q_j(y_j-\mathbb E_q y)/2,\quad
 P_{ij}=p_i q_j+\lambda f_i g_j,\qquad |\lambda|\le1
\]
Since \(\sum_i f_i=\sum_jg_j=0\) and \(|f_i|\le p_i,|g_j|\le q_j\), every probability is nonnegative and both marginals and total mass are preserved. Disjoint supports exclude self-pairs. Only the pairing of values can change at fixed importance. This does not imply statistical independence, invariance to input changes or arbitrary weights for every token pair.

\[
 \sum_{ij}(P_{ij}-p_iq_j)A_i\odot B_j
 =\lambda\left(\sum_i f_i A_i\right)\odot\left(\sum_j g_j B_j\right).
\]
We compute the right-hand side. Different features on the two sides reduce information loss when direction reverses. The outer readout coefficient is separate from the joint probability. Using an unconstrained learned coefficient for \(\lambda\) could produce negative probabilities.

### 3.2 The 25-layer C4 model

Using one-based indexing, layers 4, 8, 12, 16, 20 and 24 use causal block attention of length 128. The other 19 layers use the four-tap filter above. We add the following term at layers 2, 6, 10, 14, 18 and 22.

\[
 u_t=k_t-k_{t-2},\quad v'_t=v_{t-1}-v_{t-3},\qquad
 z_t=q_t\odot\sum_{j=0}^{3}w_j\odot k_{t-j}\odot v_{t-j}
       +\gamma\odot u_t\odot v'_t/4.
\]

With uniform two-point distributions on both sides, the diagonal coupling minus the independent table is \(\frac14\left[\begin{smallmatrix}1&-1\\-1&1\end{smallmatrix}\right]\). The first 3 positions receive zero correction. The input \(k_t\) has already been observed at next-token prediction time. Correction positions and the four candidates are fixed. The model learns key and value projections, filters and channel-specific \(\gamma\). Its choice of token pairs is restricted to the candidates.

To match operations, the main experiment computes \(\gamma[(u+v')^2-(u-v')^2]/16\). The quadratic variant changes only the subtraction to addition and shares the strong hybrid main path. The `none` variant removes the correction and its extra parameters before retraining. The `cut` variant removes the correction after training `pair`. Their effects measure different quantities.

### 3.3 Global history extension

C4 has limited reach. Summing the maximum lag at each layer gives a loose upper bound of \(6(128-1)+19\cdot3=819\) positions. At layer 12, the memory extension partitions the positions of each completed 32-token block into four sets and updates the cumulative quantities below. Every element contributes.

\[
 S_{ar}=\sum_{i\in a}\alpha_{ir}V_i,\quad
 Z_{ar}=\sum_{i\in a}\alpha_{ir},\quad
 m_{at}=\sum_{r=1}^R\beta_{tr}S_{ar}/Z_{ar}.
\]

To compute \(\alpha\), we scale and clip the grouped key sum and exponentiate it. For \(\beta\), we apply softmax to the grouped query sum. We use \(R=8\) and only values from blocks preceding the current block. Parallel training uses cumulative sums. We combine the mean of the four summaries with \(\tanh(q_t)(m_0-m_2)\odot(m_1-m_3)/4\) and add 0.25 times that result to the layer's local path. Each support has a probability distribution, so choosing uniformly between two sets per role gives the same four-cell proof. Channel gates differ, so channels need not share a joint table.

The default temperature coefficient is 2 with clipping at ±12. The sharp path uses 6 and ±24. Retrieval success can vary with length. If a set contains \(n\) elements and the range of log weights is \(D\), any single token has weight at most \(1/[1+(n-1)e^{-D}]\). With a fixed finite range, the maximum weight on a position eventually shrinks. Computational complexity and retrieval quality require separate evaluation.

### 3.4 Final query at 7B

All variants share the existing V path at Qwen's final query. We form role distributions from the original QK scores and token frequencies estimated on training documents. The seven query heads in each GQA group receive complementary supports split by position bits 0, 1, 2, 3, 0, 1 and 2, respectively. Normalizing separately within each set removes v14's product of small partition masses. Standardizing the dot product of the key and a learned projection and applying tanh gives \(x\). The right-hand \(y\) uses the neighboring head's value. Baseline importance for each role stays fixed while \(f,g\) are learned.

\[
 U=\frac{\sum_i f_i\widehat V_i}{\sqrt{\|f\|_2^2+10^{-4}}},\qquad
 W=\frac{\sum_j g_j\operatorname{roll}_1(\widehat V_j)}{\sqrt{\|g\|_2^2+10^{-4}}}.
\]
Here \(\widehat V_i\) is the value divided by its RMS along the feature axis. Separate normalization keeps each role's square independent of the other role's scale. A cyclic shift makes the two value representations asymmetric. Each operation uses only the current input and training frequencies. The standard design outputs

\[
 z=e^c z_V+b+\frac{\langle\tanh r,U\odot W\rangle}{\sqrt{3584}}.
\]

The score \(z_V\) is B minus A after the last attention output, the original `o_proj` and FFN, normalization and projection to the two output tokens. Adding the last term in FP32 avoids losing the residual to early BF16 rounding. The change applies to a two-choice readout. It does not establish a model advantage over the full generation vocabulary.

The energy variant uses \((U^2+W^2)/2\), the linear variant uses \((U+W)/\sqrt2\) and the channel control rotates by 53 positions instead of 1. The free quadratic allows \([a(U+W)^2+b(U-W)^2]/4\). With \(a=-b\) it gives the product, and with \(a=b\) it gives the energy. The hypothesis against the free quadratic concerns optimization and sample efficiency at equal budget. The function class is no broader.

For the two item losses \(\ell_1,\ell_2\), training uses
\[
 J=\tfrac12(\ell_1+\ell_2)/2+
 \tfrac14\{\log(\exp(2\ell_1)+\exp(2\ell_2))-\log 2\}
\]
The derivative weight is \(1/4+\mathrm{softmax}(2\ell)_i/2\), giving higher weight to larger losses. We impose no forced reversal on the 150 training pairs with the same answer. A separate experiment uses CE alone. Pair IDs determine training minibatches and are absent at inference.

## 4. Cost and scope of the research contribution

Let \(T\) denote sequence length, \(d\) width, \(B\) block width, \(R\) rank and \(L\) depth. The four-cell operation costs \(O(Td)\) per selected layer. Including tokenwise matrix products and FFNs gives \(O(LTd^2+LTBd)\) for C4, with an additional \(O(TRd)\) for the global extension. Cost is linear in length for fixed \(B,R,d,L\). The streaming global statistics take \(O(Rd)\) space. Parallel training stores cumulative arrays of size \(O(TRd)\). The implementation processes all positions in parallel and does not ship a constant-memory decoder. Qwen's added work costs \(O(Td)\) for the final query. Full Qwen prefill still uses global attention.

| Related work | Shared mathematics | Question tested here |
|---|---|---|
| [Lin et al., fixed marginals](https://link.springer.com/article/10.1186/2195-5832-1-14) | Centered products and nonnegativity in the Sarmanov family | Distinguishing sign changes and fixed-state interventions in a language model |
| [Kim et al., low-rank bilinear pooling](https://arxiv.org/abs/1610.04325) | Separate projections and elementwise products | Testing the four-cell constraint against a free quadratic |
| [Katharopoulos et al., linear attention](https://arxiv.org/abs/2006.16236) | Cumulative key and value statistics and normalization | Isolating the change in coupling across four role distributions |
| [Linearized 2-Simplicial Attention](https://arxiv.org/abs/2608.09307) | Three-position interactions at linear cost | Explicit intervention preserving both role marginals |
| [LFM2 technical report](https://arxiv.org/abs/2511.23404) | Short gated convolutions mixed with attention | Isolating the incremental gain from correction on a shared learner |
| [Guo et al., neural network calibration](https://arxiv.org/abs/1706.04599) | Distinguishing accuracy from calibration | Upper bound on fixes attainable by scaling alone at fixed logits |

We claim no priority for fixed marginals, products, decompositions into squares, compressed memory or short convolutions individually. The candidate contribution is to implement a change in dependence at fixed importance across several computation paths and test sign, magnitude, calibration and decision flips in a common controlled design. The counterexample showing that a control can express the same function is part of this conclusion.
