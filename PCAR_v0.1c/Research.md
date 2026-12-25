# PCAR v0.1c experiment report

This study was originally called v16. Tables and equations retain the original experiment identifiers. The name v15 refers to v0.1b. See [README.md](README.md) for commands and the scope of the archived evidence.

December 24, 2026  |  Path-Conditioned Attention Reconciliation

## Findings

Three v16 results are worth retaining. They concern positional signal strength in the byte language model, a limited number of additional queries and learned decay that preserves order information. The evidence does not support enabling relation correction by default across models. In language modeling, v16 beat some strong controls at equal training volume, but the ranking changed under a time limit. On four new tasks with the 7B model, v16 failed to beat LoRA on both single-query accuracy and NLL.

| Question | Direct observation | Assessment |
|---|---|---|
| Does the trained model use the relation term? | Disabling it increased loss for all 14 seeds in the 6-layer model | Effect within the trained model confirmed |
| Does it beat a model trained from scratch without the term? | 7 wins on the same 14 seeds, NLL difference +0.000108 | No distinct advantage established |
| Does scaling to 123 million parameters change the result? | At fixed tokens, −0.007753 vs. sum of squares and −0.001664 vs. no correction. At fixed time, +0.025476 vs. no correction | Conditional improvement |
| Does a shared backbone need a learned relation term? | On 8 new books, centering won 32/32 against no correction and 1/32 against the sum of squares | Further training helped. The cross term did not outperform the quadratic control |
| Does frozen 7B need the new relation term? | At 96 updates, v16 scored 80.005%, LoRA 80.322% and the temperature-scaled original 80.713% | Retain the existing default |
| Does it read semantic cues more accurately? | On 128 additional pairs where one word flips the answer, full correction reduced joint accuracy by 7.75 pp. Exact match changed by 0 on two free-generation tasks | General reasoning gains remain unproven |
| Can it identify the most recent value in a long context? | On 8 new seeds in a separate synthetic memory test, accuracy was 49.12% without decay, 99.41% with decay and 100% for the frequency baseline with decay | Better order handling. No unique centering effect established |

An exploratory 7B run split training items between two roles and used a 0.45-second budget. With 80.322% accuracy and 0.435005 NLL, v16 beat both LoRA and the sum of squares on average. It trailed LoRA on the earlier tasks and scored lower in accuracy than the temperature-scaled original. This experiment reused data, so the result remains a hypothesis for follow-up.

Lower NLL is better. Higher accuracy and joint accuracy, the fraction of pairs with both answers correct, are better. All differences are candidate minus control. Equal input counts, equal training update time and equal inference counts are separate budgets. We report results by setting without pooling them into one win rate.

The central finding is that a model can depend on a relation term even if that term fails to move scores toward the correct answer. A loss increase when disabling the branch measures the effect of intervening in that model. We also trained from scratch without the term, trained only the added term on a frozen backbone and tested minimal pairs that flip the answer.

## 1. Design choices and changes

In our review of PCAR v1 through v15, disabling the absolute positional waveform in the width-64, 25-layer model reduced NLL from 2.451551 to 2.384148. At 7B, applying only a positive slope to the original logits restored accuracy from v15's 90.372% to 90.842%. We retained both improvements as controls. Different v16 weights and inputs may yield different results.

We used separate implementations at two scales. The byte model trains at every position and adds a four-position contrast to C4. At 7B we attach an input-specific relation summary only to the original model's final query. Both experiments address the same question. The original 7B layers retain their architecture.

| Open question from the review | Experiment |
|---|---|
| Absolute position attenuation and length | Width 640 and 25 layers, strengths 0, 0.01 and 0.04, three lengths, offsets and actual reach |
| Distinct effect of the relation term | Retraining without correction, fixed-state ablation, centering, sum, sum and difference of squares, free coefficients and a frozen shared path |
| Common prompts and option order | Both orders of training pairs, antisymmetric token basis, even and odd correction components, worst-task loss, positive scaling and limited repeat queries |
| Transfer without answer rules | Four new Qwen tasks, original options, minimal pairs with reversed answers, paragraph and open-ended generation, and entailment transfer |
| Strong controls and cost | Small GDN, KDA, 2-Simplicial and LFM implementations, LoRA on the 7B output projection, update counts, training time, memory and batch-1 latency |
| Order and retrieval | Local reach limits, counterexamples for global cumulative memory and a retest with row-wise decay |

Neither the selector nor the corrector receives answer rules or test-source IDs. Training is supervised with public labels. The design specifies option boundaries, causal masks, time direction and how to combine information. During training we distinguish two sources to compute worst-group loss. Input formatting and answer rules play different roles.

## 2. Why ablation made the relation term look helpful

### 2.1 Intervening at fixed weights and retraining from scratch

Let θ denote shared-path parameters, β the relation coefficients and θ₀ the result of separately training without the branch. The following identity holds exactly on a common evaluation sample.

\[
L(\hat\theta,\hat\beta)-L(\theta_0,0)=
\underbrace{L(\hat\theta,\hat\beta)-L(\hat\theta,0)}_{D}
+\underbrace{L(\hat\theta,0)-L(\theta_0,0)}_{R}.
\]

More negative values are better. D measures reliance on the relation term in the trained model. R combines shared-path adaptation, the optimization trajectory, regularization and initialization effects. We cannot attribute all of R to one learning mechanism. Pretraining and then fully freezing the shared path sets R to zero by design.

| Six-layer C4, length 128, 320 updates | D | R | Total vs. no correction |
|---|---:|---:|---:|
| v15 without positional waveform, first 6 seeds | −0.009340 | +0.024392 | +0.015052 |
| v16 centered, first 6 seeds | −0.013825 | +0.016092 | +0.002267 |
| v16 centered, 8 additional seeds | −0.011206 | +0.009695 | −0.001510 |
| v16 centered, all 14 seeds | −0.012328 | +0.012437 | +0.000108 |

D was negative for all 14 seeds, but total loss decreased in just 7 runs. The paired 95% interval over seeds and books for the total difference was [−0.010297, +0.010300], with a two-sided sign permutation p-value of 0.983. The added seeds used the same 10 books. On the 8 additional seeds, zero initialization and activation after 160 updates yielded mean differences of +0.000471 and +0.000055, respectively. Winning 14 out of 14 branch interventions gives no guarantee of winning against a retrained control.

### 2.2 Why rescaling alone cannot close the gap

For fixed final multiclass logits define \(F(a)=E[\mathrm{CE}(y,z_0+a(z_1-z_0))]\). Its second derivative is the average variance of the logit differences under each item's softmax distribution and is therefore nonnegative. For all real a,

\[
 F(a)\ge\max\{F(0)+aF'(0),\ F(1)+(a-1)F'(1)\}.
\]

For the first 6 seeds, the disabled and enabled logits at fixed state gave values of 2.270298915 and 2.256473966 and slopes of −0.029376415 and +0.001315071, respectively. The opposite slopes place the minimum of the maximum of the two tangents at their intersection, 0.493297. No shared scale can lower NLL below 2.255808, at least 0.001600 above the retrained control's 2.254207. The bound fixes both sets of final logits on this sample. It does not extend to internal gates, retraining or input-specific scales. See `gpu/convex_bounds.csv` for the data.

### 2.3 Exact guarantees for linear-time centering

Stack the four keys and values from position t backward as K,V. Let \(a=(1,-1/3,-1/3,-1/3)\) and \(b=(-1/3,1,-1/3,-1/3)\). The shared C4 output is \(q_t\odot\sum_{j=0}^3 f_j\odot k_{t-j}\odot v_{t-j}\). We add the following term at layers 2, 6, 10, 14, 18 and 22.

\[
u=a^\top K,\quad w=b^\top V,\qquad
R_t=\tfrac38\gamma\odot(1+\tfrac12\tanh q_t)\odot u\odot w .
\]

The term is zero at the first three positions. Every row and column of \(ab^\top\) sums to zero. For a fixed query, adding the same vector to K or V at every position leaves the contrasts unchanged. The trace is −4/9, so same-token terms remain. We cannot attribute gains exclusively to pairs of distinct tokens. The sum and difference of squares are \((u^2+w^2)/2\) and \((u^2-w^2)/2\), respectively. Since \(uw=((u+w)^2-(u-w)^2)/4\), a quadratic control with freely mixed inputs can also express the product. A win over one restricted quadratic cannot establish unique expressive power.

At fixed width the relation term costs O(nd). Including width-128 block attention every fourth layer leaves C4 linear in sequence length at fixed width and depth. Channel projections and FFNs still cost O(nd²). The linearity claim excludes the global SDPA control and the full prefill of the original Qwen model.

### 2.4 Directional basis and removal of self-interactions at 7B

For a fixed final query, we consider only valid preceding tokens. Each head's distribution p combines standardized key similarity with a token document-frequency penalty estimated from training inputs. With frequency ratio r, \(p=\mathrm{softmax}(\mathrm{stdscore}(e)+2\log\max(1-r,10^{-3}))\). For a learned direction s, let \(x=\tanh(\mathrm{stdscore}(\widehat K s))\). We clip standardized scores at ±4. A hat denotes channel RMS normalization.

\[
f=p\odot(x-E_p[x]),\quad \phi=f/\sqrt{\|f\|_2^2+10^{-4}},\quad
U=\phi^\top\widehat V.
\]

Let ψ denote the coefficients from the neighboring query head in the same KV group and W its summary. The index c−1 wraps around the 128 channels.

\[
A=\phi\psi^\top-\psi\phi^\top,\qquad
D_c=(U_c W_{c-1}-W_c U_{c-1})/\sqrt2.
\]

1. Since \(\sum_i\phi_i=\sum_i\psi_i=0\), both marginal sums vanish. A has a zero diagonal and rank at most 2. The signal vanishes when the two independent roles coincide.
2. We have \(\widehat V_{:c}^\top A\widehat V_{:,c-1}/\sqrt2=D_c\). This requires just two summaries and a channelwise product. For fixed head count and width, the added work at the final 7B query is linear in prefix length. Repeating the formula at every query generally incurs quadratic cost because the distributions change.
3. A is signed. To construct a probability coupling, use f and its neighbor g before normalization. Since \(|f_i|\le2p_i, |g_j|\le2q_j\), the matrix \((pq^\top+qp^\top)/2+\lambda(fg^\top-gf^\top)/8\) is nonnegative for \(|\lambda|\le1\) and both marginals equal (p+q)/2. The actual readout uses a normalized signed basis. Normalized coefficients need not satisfy this probability bound.
4. Although the inner product of an additive pair score \(a_i+b_j\) with A is zero, p, x and V themselves depend on token importance. Preserving marginal sums does not imply statistical independence. Antisymmetry under token-axis reversal also gives no guarantee that swapping options A and B throughout a sentence reverses the output.

We checked the implementation against direct computation. The maximum FP32 difference was 0.00000239, the relative gradient error was 0.000000384 and all diagonal entries were zero. In 8 CPU language model configurations, changing future tokens left earlier outputs unchanged. Setting the correction coefficient to zero matched disabling the branch. See `gpu/checks.py`.

## 3. Language models trained across all layers

### 3.1 Rankings change with scale

We predicted the next byte in the texts of Project Gutenberg books 1661, 2701 and 1342. We used an NVIDIA GeForce RTX 4090 Laptop GPU, width 640, 25 layers, 10 heads, batch size 1, length 512, AdamW, CUDA graphs and BF16 mixed precision. Ten configurations and 4 seeds yielded 40 runs. Training start-position hashes matched within seeds. Each seed's 160 updates covered 81,920 target bytes. A separate snapshot accumulated 4.8 seconds of training updates only. We ran seed pairs in forward and reverse order.

The primary panel below uses six books from v15, numbered 125, 1952, 203, 236, 4300 and 1268. We used 4 windows per book at lengths 128 and 512 and only the first window per book at 4,096. Both context and samples vary with length, so differences across columns cannot isolate long-context effects. NLL is in nats per byte.

| 25-layer model | 128 | 512 | 4,096 | 512 with position offset +257 | 4.8 s at 512 | Mean updates |
|---|---:|---:|---:|---:|---:|---:|
| v16 centered | 2.312012 | 2.186349 | 2.284279 | 2.186349 | 2.339358 | 114 |
| No correction | 2.312533 | 2.188013 | 2.285174 | 2.188013 | 2.313882 | 121 |
| Sum of squares | 2.320043 | 2.194102 | 2.292201 | 2.194102 | 2.329286 | 118 |
| v15, position 0 | 2.312497 | 2.188915 | 2.286587 | 2.188915 | 2.352637 | 103 |
| v15, position 0.01 | 2.323906 | 2.199985 | 2.306567 | 2.199790 | 2.370705 | 108 |
| v15, position 0.04 | 2.379176 | 2.271805 | 2.456667 | 2.281508 | 2.381729 | 132 |
| Short convolution + global attention | 2.316285 | 2.192089 | 2.301299 | 2.192089 | 2.384128 | 99 |
| Sum input | 2.320046 | 2.195126 | 2.297361 | 2.195126 | 2.307337 | 126 |
| Difference of squares | 2.321828 | 2.194441 | 2.297613 | 2.194441 | 2.365524 | 107 |
| Free coefficients | 2.312126 | 2.186391 | 2.284159 | 2.186391 | 2.318575 | 126 |

1. Reducing only the absolute waveform strength from 0.04 to 0 in v15 improved NLL at length 512 by 3.65%, from 2.271805 to 2.188915. The mean improved for every seed and every book across four seeds and six books. The difference between 0.01 and 0 was smaller and varied in sign across seeds. At zero, offset invariance follows directly from the design.
2. Centered v16 had the lowest mean NLL at 512 under equal updates, 2.186349. Of the 0.085456 total reduction from v15 at 0.04, changing position strength first accounts for 0.082890 and then changing the relation formula accounts for 0.002566. In this order, approximately 97.0% of the arithmetic difference comes from the position change. The fraction depends on the intervention order and has no causal interpretation.
3. Differences were −0.007753 [−0.015337, −0.000804] against the sum of squares, −0.008092 [−0.016779, −0.001195] against the difference of squares and −0.005740 [−0.011105, −0.000541] against short convolution with global SDPA. All three comparisons favored centering in the means for each of 4 seeds and 6 books. The smallest possible two-sided sign permutation p-value with four seeds is 0.125. Nominal intervals from resampling books and seeds and a seed-level test address different questions.
4. Relative to retraining without correction, the difference was −0.001664 [−0.006355, +0.002892], with wins on 3/4 seeds and 4/6 books. It decomposes into D=−0.005629 and R=+0.003965. The mean difference from free coefficients was negligible at −0.000042. The free variant starts from the same structure and trains 23,040 additional parameters.
5. At 4.8 seconds, centering had higher NLL than no correction by +0.025476 [−0.010019, +0.083834]. Update counts ranged from 64 to 136 with centering and 88 to 140 without correction. Input extraction for 7B overlapped approximately rows 7 to 13 of the main log and follow-up training overlapped rows 13 to 25. Concurrent load and device temperature affect the speed comparison. On the final seed, after both jobs ended, NLL was 2.3528 versus 2.3490 at 128 updates each. This single seed cannot establish a speed or performance disadvantage.

The parameter counts were 123,163,100 for v16 and 123,159,260 without correction, a difference of 3,840. Peak PyTorch memory allocations were 2,556.4 MiB and 2,538.7 MiB, respectively. The maximum pre-clipping gradient norm with centering was 14.693. It exceeded the threshold of 2 on 113 of 640 updates across 4 seeds. All recorded losses and gradients were finite. A run of 160 updates cannot establish long-term training stability.

### 3.2 Additional strong controls in a smaller model

Separately from the GPU model, we compared the same 2 learning rates for 12 methods at 6 layers and width 64, then used 6 separate seeds. We reconstructed fixed-volume and fixed-CPU-time results from the same training trajectories. The GDN, KDA and LFM variants below implement their respective operations in a small shared architecture. The numbers do not represent official large checkpoints or optimized kernels.

| Implementation | NLL at 320 updates | NLL at 2.5 s | Mean updates at 2.5 s |
|---|---:|---:|---:|
| v15 | 2.269259 | 2.517628 | 120.0 |
| center | 2.256474 | 2.555324 | 116.0 |
| none | 2.254207 | 2.531091 | 128.3 |
| square | 2.258817 | 2.559325 | 109.7 |
| diff | 2.253984 | 2.551226 | 112.3 |
| sum | 2.257170 | 2.560989 | 112.3 |
| lfm | 2.259389 | 2.554942 | 114.3 |
| full | 2.555691 | 2.817375 | 104.7 |
| sliding | 2.460865 | 2.848445 | 87.0 |
| gdn | 2.313185 | 2.813838 | 74.0 |
| kda | 2.314807 | 2.868246 | 64.3 |
| kda_lin2 | 2.306923 | 2.948357 | 54.7 |

At 320 updates, centering reduced NLL by 0.012785 relative to v15 but trailed no correction and the difference of squares. At 2.5 seconds the gaps were +0.024233 to no correction and +0.037695 to v15. Uncorrected C4 also ranked ahead of the KDA and GDN variants in this setting. Small data, a single CPU and triangular solves over full chunks limit what this says about PCAR relations in larger models.

### 3.3 Training only the relation term on a frozen model

We added a post hoc experiment to separate backbone learning from branch adaptation. Before execution, we checked the candidate books and replaced those used in earlier evaluations. We used 8 windows per book from eight titles whose IDs did not overlap the archived plans and book lists we checked. Their IDs were 21968, 2801, 2248, 1286, 22381, 2226, 3176 and 26998. Different editions may still share text.

For each seed we trained the shared model for 160 updates with the branch off, froze its weights, then fit only 3,840 zero-initialized coefficients on the same 64 follow-up batches. For every branch we verified that disabling it matched the original NLL before and after training. The uncorrected model received no further training. For batch-1 latency at each length, inputs were already on the GPU. We measured 7 averages of 4 CUDA graph replays covering the full model from embeddings to vocabulary logits. The table reports the pooled median across seeds. This excludes cached single-token generation and host I/O.

| Further training on the same backbone | NLL | Further training (s) | B1 128 ms | B1 512 ms | B1 4,096 ms |
|---|---:|---:|---:|---:|---:|
| none | 2.196093 | 0.000 | 4.872 | 6.769 | 25.823 |
| center | 2.191006 | 1.044 | 4.765 | 6.641 | 28.240 |
| energy | 2.182280 | 1.122 | 4.857 | 6.605 | 29.901 |
| v15 | 2.193323 | 1.061 | 4.173 | 6.185 | 29.264 |
| diff | 2.190368 | 1.139 | 4.463 | 5.304 | 28.342 |

Centering changed NLL by −0.005088 [−0.005579, −0.004532] against the same backbone and −0.002317 [−0.002829, −0.001709] against v15. It beat both in all 32 combinations of 4 seeds and 8 books. The difference against the sum of squares was +0.008726 [+0.006210, +0.011162], with losses in 31 of 32 cells. It also lost to the difference of squares in 28 cells. Shared seeds and books make these 32 cells dependent. The sum of squares and centering use different final signs but the same parameter count, two squaring operations and training data.

This is the most direct counterexample to a unique performance advantage for the relation formula. Optimizing additional parameters helped. Under these conditions, \((u^2+w^2)/2\) provided a better signal than \(uw\). The sum of squares also reads multiple tokens to construct u and w. The control tests whether a product between roles is necessary. It leaves open the need for information across tokens.

Magnitude alone cannot explain the gap. Write \(P=(u+w)^2/4, M=(u-w)^2/4\). The branches are \(P-M, P+M\) in the same coordinates. If useful gradients point in the same direction, the difference can cancel information. If they point in opposite directions, the sum can cancel it. A single channel gain on a frozen backbone cannot choose the two coefficients independently. This representational restriction is exact. The logs cannot identify which coordinates experienced cancellation during training. Evaluation books and training protocols also differed between joint and frozen training, so the ranking reversal cannot be attributed to freezing alone.

Shared backbone training averaged 5.978 seconds. At 4,096 the median latency for centering was 9.36% higher than without correction, with p95 values of 35.54 versus 29.18 ms. At 512 the medians were too close to establish a speedup. The 1,945.6 MiB peak reflects multiple branches observed cumulatively within each seed. Use the main joint training experiment to compare independent memory allocations by branch.

## 4. Forward passes at 7B and training the added relation term

### Data, budgets and advance selection

We loaded all 28 layers of Qwen2.5-7B-Instruct revision `a09a35458c702b33eeacc393d103063234e8bc28` sequentially in BF16. Training used 256 WinoGrande and 256 COPA items. Development used 64 items from each. For the new evaluation we took the first 128 eligible items per source from the public validation splits of PAWS-Wiki, QNLI, MRPC and BoolQ after duplicate and length filtering. Both option orders gave 2,304 newly processed inputs in total. We separately evaluated both orders of 1,152 earlier test items using archived Qwen states. These tasks were unseen during corrector training. We cannot verify their absence from backbone pretraining.

The token limit was 128. The counts of semantically positive labels were 58 for PAWS, 57 for QNLI, 90 for MRPC and 81 for BoolQ. We randomized the first presentation order for each item and reversed it on the second. Scoring uses only the logit difference between the single-letter choices. For single-query accuracy we score each order independently and average within each item. Ties receive 0.5 points. The two orders count as one independent item.

Controls included the original model, positive temperature T, slope and intercept, two-path HA2 and the fixed v10 V feature design with 168 learned coefficients plus slope and intercept. We trained V for 96 updates before freezing it. We restored the architecture and refit it on these data. V itself includes a fixed local product, so changes relative to V measure the incremental effect of the new directional relation correction.

Each subsequent branch has 7,168 trainable variables. The relation branch has 3,584 key direction parameters and 3,584 output weights. LoRA applies a rank-1 update to the final layer output projection on the same V output, then recomputes the remaining FFN, normalization and answer projection. The new relation branch changes the scalar answer logit directly. Parameter counts match, while function classes and compute differ. The v15 row ports its original split-role cross term to this shared procedure.

We compared learning rates of 0.004 and 0.018 on one development seed. We selected 0.018 for the linear model and 0.004 for the others. The main experiment trained 9 branches in identical minibatch order on four separate seeds. Each batch contains 16 items per source in both orders. The 96-update snapshot and the last two-update checkpoint within 0.45 seconds come from the same trajectory. Timing excludes CUDA graph preparation, shared V training, feature extraction, evaluation and snapshot copies. The cost table also reports time including V. T, HA2 and V are low-cost controls without extra training.

### Primary results

| Four new tasks, 512 items | Accuracy at 96 updates (%) | NLL at 96 updates | Accuracy at 0.45 s (%) | NLL at 0.45 s |
|---|---:|---:|---:|---:|
| Original | 80.713 | 1.781972 | 80.713 | 1.781972 |
| Original + T | 80.713 | 0.432689 | 80.713 | 0.432689 |
| HA2 | 80.054 | 0.435653 | 80.054 | 0.435653 |
| Shared V | 80.054 | 0.432560 | 80.054 | 0.432560 |
| v15 role split | 80.176 | 0.433371 | 80.151 | 0.43464 |
| v16 directional cross term, CE only | 80.200 | 0.432755 | 80.078 | 0.43338 |
| v16 directional cross term | 80.005 | 0.432596 | 80.200 | 0.43361 |
| v16 directional cross term at 1/8 | 80.078 | 0.43251 | 80.078 | 0.43257 |
| Sum-of-squares control | 80.078 | 0.433206 | 80.029 | 0.43522 |
| Linear control | 80.127 | 0.44011 | 80.444 | 0.44299 |
| Output projection LoRA | 80.322 | 0.429398 | 80.127 | 0.43155 |

At 96 updates, v16 differed from V by −0.049 pp [−0.439, +0.342] in accuracy and +0.000036 [−0.001139, +0.001362] in NLL. It trailed LoRA on both metrics for all four seeds. Differences were −0.317 pp [−0.757, +0.098] in accuracy and +0.003197 [−0.000955, +0.007795] in NLL. At 0.45 seconds the differences from LoRA were +0.073 pp [−0.366, +0.488] in accuracy and +0.002063 [+0.000493, +0.003765] in NLL. Mean update counts were 122.5 for v16 and 55 for LoRA. Continuing training until the budget expires need not improve generalization.

At 96 updates, accuracy changes from V on PAWS, QNLI, MRPC and BoolQ were −0.195, +0.195, −0.098 and −0.098 pp, respectively. All 4 had negative NLL slopes at zero, but only QNLI achieved lower NLL at full correction. On the separate historical sample, V scored 90.278% and v16 scored 90.256%. Changes were +0.260 pp on HellaSwag, +0.043 pp on ARC-C, 0 on OBQA and −0.391 pp on PIQA. A direct ranking against the earlier v15 report would confound changes in training samples and calibration procedures.

### Why a correction in the right direction can lower accuracy

For fixed shared margin z and correction d, let \(L(a)=E[\log(1+e^{z+ad})-y(z+ad)]\). Differentiation and a Taylor expansion with integral remainder give

\[
 m=L'(0)=E[(\sigma(z)-y)d],\quad 0\le L''(a)\le E[d^2]/4,
\qquad L(a)-L(0)\le am+a^2 E[d^2]/8 .
\]

If m is negative, mean NLL decreases for \(0<a<-8m/E[d^2]\). This is a sufficient condition on the observed distribution. An upper bound derived from test labels cannot be applied to new inputs. For v16 at 96 updates, m=−0.000493 and the measured curvature cost was +0.000529. The upper endpoint of the sufficient range was 0.5007. We selected 1/8 in a separate entailment experiment and fixed it for all tasks before this 7B evaluation. A retrospective search for the shared scale minimizing test NLL gave 0.432445 at approximately 0.467. Even that optimistic estimate trails LoRA's 0.429398 in the same experiment.

A decision can change only if \(|d|\ge|z|\). This held for 1.147% of decisions. With half credit for ties, the correction recovered 0.220 pp and lost 0.269 pp. NLL can decrease without crossing a decision boundary. Accuracy rises only when fixes outweigh regressions.

For each item, decompose the two corrections into \(e=(d_{AB}+d_{BA})/2\) and \(o=(d_{AB}-d_{BA})/2\). Their mean square is \(E[e^2]+E[o^2]\). The sign-preserving component e accounted for 90.40% with CE alone, 89.57% with auxiliary loss and 16.01% with LoRA. It can counteract order bias. Here adding only e to V changed NLL by +0.000276 and adding only o changed it by −0.000243. Averaging marginal effects over the two insertion orders gives +0.000277 and −0.000242, summing to the total difference before rounding. This diagnostic uses two queries. Distribution shift and incomplete role separation are possible explanations. The results cannot isolate a single cause.

### Separating auxiliary loss and extra queries

We added the following two terms to mean cross-entropy while holding the reference branch fixed.

\[
0.3 E[e^2]+0.6\max(0,\max_{g\in\{W,C\}}(L_g(z+d)-L_g(z))).
\]

The primary comparison measured harm on the two sources within each training minibatch. In the separate retest below, we used different samples for the harm estimate and base cross-entropy. Neither loss uses test items.

For offline repeat queries, we select the 12 smallest initial absolute margins among 128 items per task, evaluate the reverse order and use \((z_{AB}-z_{BA})/2\). This averages 1.09375 queries per item. Each presentation order has its own independently ranked batch. The policy gives no latency guarantee for an individual live request.

| Training for 96 updates | Single query (%) | Extra query on 9.375% (%) | Extra query on all (%) |
|---|---:|---:|---:|
| Original + T | 80.713 | 80.762 | 81.445 |
| Shared V | 80.054 | 81.299 | 81.445 |
| v16 | 80.005 | 81.445 | 81.592 |
| Linear | 80.127 | 81.226 | 81.934 |
| LoRA | 80.322 | 81.177 | 81.396 |

With repeat queries, v16 itself gained +1.440 pp [+0.464, +2.466]. Under the same policy, its differences were +0.146 pp [−0.244, +0.562] against V and +0.269 pp [−0.146, +0.781] against LoRA. When all items received a second query, the linear model was more accurate than v16. We separate the benefit of a second input from the effect of single-query relation correction.

### Post hoc retest with separate data for the auxiliary loss

In a separate experiment we moved the first 32 items of each WinoGrande and COPA development split into a supervision set used only for the harm constraint. For every main-loss batch, we also processed 16 items per source from this set in both orders. Reference V stayed fixed. We logged the remaining development items only. This analysis followed inspection of the main results and reused the same evaluation items. The additional supervision samples contributed gradients and cannot count toward independent validation. We used a learning rate of 0.004 for all additional branches and repeated the 96-update and 0.45-second measurements on four seeds. The main linear branch used 0.018, so comparisons across experiments also reflect learning rate changes.

We ran two single-query variants. First, the relation readout h gives \(z'=z\exp(0.5\tanh h)\), preserving the sign. This variant cannot fix a wrong answer. Next, we split 3,584 channels by even and odd index and computed \(d=(a+\tanh(z)b)/\sqrt{3584}\) with the same variable count. Here a and b are weighted sums over the two parts. If z reverses with option order, even a relatively stable b can produce a sign-changing contribution. Exact reversal under an order swap is not guaranteed. We applied the same variant to quadratic and linear controls.

| Separate supervision, four new tasks | Accuracy at 96 updates (%) | NLL | Accuracy at 0.45 s (%) | NLL | Batch-1 final layer (ms) |
|---|---:|---:|---:|---:|---:|
| Shared V | 80.054 | 0.432560 | 80.054 | 0.432560 | 0.9902 |
| Directional cross term | 80.200 | 0.432676 | 80.322 | 0.435005 | 2.0209 |
| Sum of squares | 80.127 | 0.434676 | 80.005 | 0.445776 | 2.1435 |
| v15 role split | 80.298 | 0.433246 | 80.176 | 0.435053 | 2.2998 |
| LoRA | 80.176 | 0.430641 | 80.176 | 0.448056 | 0.9957 |
| Linear | 80.103 | 0.432091 | 80.103 | 0.441419 | 2.2109 |
| Cross term, positive scaling | 80.054 | 0.434030 | 80.054 | 0.437759 | 2.0982 |
| Sum of squares, positive scaling | 80.054 | 0.435001 | 80.054 | 0.440288 | 2.2102 |
| Cross term with margin | 80.225 | 0.433071 | 80.249 | 0.435161 | 2.1764 |
| Sum of squares with margin | 79.980 | 0.436345 | 80.200 | 0.453461 | 2.2562 |
| Linear with margin | 80.103 | 0.437452 | 80.005 | 0.459681 | 2.2485 |

The most promising setting paired separate supervision with the directional cross term at 0.45 seconds. On the four new tasks it reached 80.322% accuracy and 0.435005 NLL. Against LoRA, the differences were +0.146 pp [−0.513, +0.781] and −0.013051 NLL [−0.030191, +0.002510]. Against the sum of squares, they were +0.317 pp [−0.586, +1.196] and −0.010772 NLL [−0.017691, −0.003846]. Update time including V training was 0.684 seconds for the directional cross term, 0.683 seconds for LoRA and 0.685 seconds for the sum of squares. Mean follow-up update counts were 216, 171 and 251, respectively.

This setting beat the means of both LoRA and the sum of squares on both metrics across the four new tasks. Four limitations prevent a general conclusion. First, accuracy increased by +0.269 pp relative to shared V while NLL increased by +0.002445. Second, the NLL gap to LoRA reversed to +0.014851 [+0.007448, +0.021926] on the four earlier tasks. Third, at 96 updates LoRA achieved a lower NLL of 0.43064. Fourth, the post hoc comparison reused data and had too few seeds for confirmation by a two-sided permutation test. The reversed mean ranking is consistent with overfitting as training time increases, but its cause remains unresolved.

Refitting the same V reproduced the original logits exactly. At 96 updates, incorporating the margin reduced the even share of the correction from 89.61% to 45.15%. The accuracy change from V was +0.171 pp [−0.122, +0.488] and NLL changed by +0.000511. Positive scaling preserved V's decisions in every evaluation as expected. A residual that aligns more closely with the answer reversal can still select the wrong answer.

Batch-1 timing starts with the final query, K and V, residual inputs and frequency features already on the GPU. It covers V reconstruction through the final layer answer margin. We report the median of 7 means of 20 runs each. We did not measure online response latency through all 28 layers. With sequential layer loading, processing the original 2,304 inputs required about 97.7 seconds of model computation and 272.1 seconds elapsed including loading and waiting. Peak PyTorch allocation was 3,058.3 MiB for the 7B forward pass and about 2,378 MiB for primary readout training. Only a subset of layers resided on the GPU at once. For the first two samples, the maximum relative norm error between direct FP32 layer attention and BF16 SDPA was 0.00177. We did not verify exact agreement against another full-model implementation.

## 5. Transfer without answer rules

### 5.1 Matched 7B controls and true minimal pairs

We paired positive and negative items within each task among the 512 items in the 7B evaluation. We maximized the number of pairs and minimized total distance subject to maximum differences of 8 tokens overall, 12 tokens per segment and 0.08 in Jaccard overlap between case-normalized word sets. On 181 disjoint pairs, joint accuracy was 59.67% for T, 59.12% for V, 59.39% for v16 and 59.60% for LoRA. This post hoc check reduces length and label effects. The questions can still differ in meaning.

Separately, for FLAN-T5-base we identified 181 pairs in WinoGrande dev differing by one word, with identical choices in the same order and opposite answers. These are distinct from the 181 matched 7B pairs above. An earlier separate 7B evaluation had used 169 pairs, so we excluded those from counts of previously unused samples.

Let \(m_1,m_2\) denote the two margins for the second option minus the first and let y be the first answer, either 0 or 1. Define \(c=(m_1+m_2)/2\) and \(p=(2y-1)(m_1-m_2)/2\). The correct-answer margins are \(p\pm(2y-1)c\). Without ties, correct ranking is equivalent to p>0 and two correct answers to \(p>|c|\). A common shift can leave the ranking correct while preventing joint success.

For FLAN's dynamic relation term, the RMS change was 0.9374 in the shared component and 0.2084 in the answer-reversing component. Item accuracy rose slightly from 48.07% to 48.14%, while joint accuracy fell from 15.75% to 11.19%, a difference of −4.56 pp [−8.56, −0.78]. At 1/8 strength joint accuracy was 16.25% and NLL exceeded the temperature-scaled original by 0.00513.

We also selected 128 one-word answer-reversal pairs from `train_xl`, excluding overlap with dev and 608 earlier WinoGrande groups used for corrector training or development. We used the provider's `train_xl` split only for evaluation here. The temperature-scaled original achieved 72.27% item accuracy, 48.44% joint accuracy and 78.91% ranking accuracy. The full cross term achieved 67.97%, 40.69% and 79.62%. The joint accuracy difference was −7.75 pp [−12.83, −2.93]. At 1/8 strength the scores were 70.93%, 46.81% and 79.62%. Item and joint accuracy remained below the original. After the standard loader ran out of memory, we switched to a NumPy implementation that loads FP32 weights layer by layer. We checked the two letter logits on 24 existing inputs and found a maximum absolute error of 0.0000172 before computing 512 new inputs. This was a sample check against the original.

### 5.2 Transfer with the original number of choices and free generation

Separately from Qwen, we froze all 247,577,856 weights of FLAN-T5-base and ran forward passes. We fit on 112 items each from ARC-Easy and OpenBookQA and used 32 items each for development. We subtracted uniform and original-probability centers from encoder summaries of the question and each option. We compared cross, sum-of-squares, linear, channel-shift and combined readouts. This module differs from the directional basis at 7B. Across 6 initializations we compared separate readout budgets of 96 updates and 195 ms.

| Unique evaluation items | Temperature-scaled original, accuracy / NLL | Dynamic cross term, full strength | Dynamic cross term, 1/8 | Sum-of-squares control |
|---|---:|---:|---:|---:|
| ARC-C, CSQA and QASC, 336 items with 4, 5 and 8 choices | 52.232 / 1.260121 | 50.397 / 1.335043 | Follow-up hypothesis | 48.041 / 1.383795, full strength |
| 96 more items from the same sources | 48.562 / 1.264858 | 42.769 / 1.417928 | 48.153 / 1.270446 | 49.346 / 1.270574, 1/8 |
| SocialIQA, PIQA and SciQ, 288 items with 3, 2 and 4 choices | 63.889 / 0.820797 | 61.256 / 0.883516 | 63.831 / 0.818658 | 63.079 / 0.819512, 1/8 |

On the 96 additional items, 1/8 strength changed accuracy by +5.384 pp [+0.427, +10.990] and NLL by −0.147481 [−0.226055, −0.070484] relative to full strength. On 288 items from three other tasks, differences from the temperature-scaled original were −0.058 pp [−1.534, +1.447] and −0.002139 NLL [−0.007512, +0.003459]. Reducing overcorrection worked again. A reliable gain over the original remains unproven.

Verification revealed two errors, both corrected below.

1. A mistaken comparison between normalized strings and hashes allowed 24 previously used items into the initial 120 additional items. Initial accuracies were 44.444% at full strength and 50.139% at 1/8. The final comparison uses the 96 items remaining after exclusion.
2. In FLAN binary choice, the two centered, normalized choice vectors differ only in sign under ideal nondegenerate conditions. Their elementwise squares are identical and subtracting the choice mean gives exactly zero. Renormalizing residual rounding error created an artificial signal. We replaced the binary quadratic control with the mathematically consistent reference value. On the 288 OOD items, the original sum of squares at 1/8 gave 62.500% and 0.820829. After correction the comparison with the dynamic cross term yielded a difference of +0.752 pp [−0.839, +2.402]. See `semantic/ood_revised.csv` for the final comparison. This identity does not apply to Qwen's quadratic control, which uses different heads and channels.

| Greedy generation without choices | Original exact match (%) | Cross term exact match (%) | Original F1 (%) | Cross term F1 (%) |
|---|---:|---:|---:|---:|
| NQ-Open, 160 items | 5.625 | 5.625 | 11.073 | 11.241 |
| SQuAD with passage, 64 items | 84.375 | 84.375 | 91.751 | 92.064 |

We transferred the NQ coefficients unchanged to SQuAD. The SQuAD sample covers just 7 article titles. The interval for the +0.313 pp F1 difference was [0.000, +1.233]. Generated strings changed, but exact match did not improve. This small study covers short answers and cannot establish long-form generation performance at 7B.

### 5.3 Independent diagnostic on entailment classification

We retrained readouts on archived DeBERTa v3 small representations without retraining or rerunning the encoder. The primary evaluation gave equal weight to sources and classes over 3,298 rows. The v15 cross term achieved balanced NLL of 0.695435 and accuracy of 66.813%. Just 30 shared coefficients achieved 0.526301 and 69.932%. The basic cross term on the shared path gave 0.525619 and 69.796%. The contextual recalibration control gave 0.524652 and 69.967%.

The directional cross term improved ranking by 5.266 pp on pairs sharing a premise or hypothesis, but joint accuracy fell by 0.582 pp. After adjustment for 28 comparisons the ranking interval was [−1.536, +12.532]. With added pair training, the directional variant had negative slopes at zero on all four primary and three supplementary tasks. Applying 1/8 strength reduced NLL on each task. Primary accuracy fell by 0.240 pp. We selected 1/8 during exploration on this sample and held it fixed on subsequent new tasks.

## 6. Separating order and retrieval in long contexts

Trace the earliest reachable input index backward from the final position of the 25-layer C4. Layers divisible by 4 reach the beginning of the current block. Other layers reach up to three positions back. At lengths 128, 512 and 4,096, the final position can access at most 128, 512 and 777 tokens, respectively. At 4,096, changing every input from index 0 through 3,318 left the final output unchanged. Low mean NLL over all 4,096 positions cannot establish long-range retrieval.

In a separate adjacent-pair memory with 4,560 trainable variables, global centering achieved 100% retrieval on 8 distant keys. Swapping two values for the same key while preserving the multiset of adjacent pairs leaves the static aggregate state unchanged. Since the answers are opposites, a deterministic readout has mean accuracy of 50% and joint accuracy of 0%. To address this counterexample we computed row-wise write strength s and retention g from each key embedding.

\[
s_t=\operatorname{sign}(k_t)\max(|k_t|-0.12,0),\qquad
g_t=\exp(-3s_t^2),\qquad
w_{ti}=\prod_{r>t}g_{ri}.
\]

Each row decays the previous contribution according to the current token. The two constants and directional structure are fixed by design. The model learns the key embeddings. See `recency/model.py` for updates to means and cross statistics. At fixed state size, sequential updates cost linear time in sequence length. Batched training retains intermediate values across the sequence.

| Length 4,096 | Copy (%) | Eight-key retrieval (%) | Most recent value (%) | Noise (%) |
|---|---:|---:|---:|---:|
| Static centering, mixed training, 4 seeds | 100 | 100 | 50 | 100 |
| Centering with row-wise decay, same training, 4 seeds | 100 | 99.95 | 100 | 100 |
| Centering with row-wise decay, 8 new seeds | 99.51 | 99.02 | 99.41 | 99.17 |
| Most-frequent-token baseline with decay, 8 new seeds | 100 | 100 | 100 | 100 |

Removing decay at evaluation on the 8 new seeds lowered most-recent-value accuracy to 49.12%. Averaged over lengths 512 and 4,096 with 64 events, centering achieved 93.79%, raw decay 92.11%, simple overwrite 95.66% and the frequency baseline 95.76%. All three Holm-adjusted p-values were 0.9375. The ability to overcome the order limitation reproduced. A distinct advantage for centering did not. These results come from a separate synthetic memory module. Integration into 7B or the 25-layer model remains untested.

## 7. Research contribution in light of prior work

| Comparison | Mathematical overlap | What the results support |
|---|---|---|
| [NoPE and length generalization](https://arxiv.org/abs/2305.19466) | Causal structure alone can retain positional cues | We isolated the effect of absolute waveform amplitude in a byte model. Removing explicit position signals has prior precedent. |
| [Differential Transformer](https://arxiv.org/abs/2410.05258) | Signed differences that cancel shared components | Our A is defined over token pairs as a difference of outer products between roles. Its objective and operation differ from subtracting two attention maps. |
| [Linearized 2-Simplicial Attention](https://arxiv.org/abs/2608.09307) | Linearizing interactions across two token axes | A directional rank-2 form with self-interactions removed reduces cost. It cannot represent every triple. |
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Kimi Linear](https://arxiv.org/abs/2510.26692), [LFM2](https://arxiv.org/abs/2511.23404) | Selective memory updates, channelwise decay and a hybrid of short convolutions and attention | Decay addressed the long-context retrieval problem in this setting. We found no exclusive advantage for centering. |
| [LoRA](https://arxiv.org/abs/2106.09685) | Adapting a frozen model with few trainable parameters | The rank-1 control at the final output projection achieved lower NLL on new tasks. |
| [Option order sensitivity](https://aclanthology.org/2024.findings-naacl.130/), [calibration](https://proceedings.mlr.press/v70/guo17a.html), [group robustness](https://arxiv.org/abs/1911.08731) | Separate treatment of order changes, confidence calibration and worst-group risk | We penalized excess loss relative to a reference branch. A directional pair operator alone failed to cancel order bias. |

Candidate contributions include identifying when a clear fixed-state relation effect disappears against retraining, quantifying the cost and limits of directional relations without self-interactions, and measuring the gap between ranking and joint accuracy on answer-reversal pairs. This literature comparison cannot establish priority exhaustively. The strongest evidence concerns the separation of these effects. Broad superiority over strong attention baselines remains unproven.

## 8. Conclusions and scope

- Retain positional waveform attenuation for short byte tasks, original and positive-scale controls, retraining without correction on the same inputs and selective option swaps within budget. Positive scaling preserves signs and cannot correct existing errors.
- Evidence does not support replacing the existing 7B readout across the board. On the four new tasks the temperature-scaled original was strong on single-query accuracy and LoRA on NLL. The leaders differed across metrics.
- Long-range evidence covers most-recent-value discrimination in a separate synthetic memory. Natural language understanding over long contexts at 7B, large-scale multilayer pretraining, long-term training stability, full-model speedups and a 100× improvement remain unverified.
- For the next architecture test, freeze a shared backbone and apply separate losses to the common component c and the answer-reversing component p of training minimal pairs. A smooth loss targeting two correct answers is \(\operatorname{softplus}(\sqrt{c^2+\epsilon}-p)\). We did not tune it on test data. Give the directional, quadratic, linear and LoRA variants identical pairs and budgets, then evaluate single-query NLL and joint accuracy together on unused data. Treat archived samples as development data for future work.

### Statistics and interpretation

For the main 7B analysis we used paired resampling of seeds and items within tasks. We kept both option orders together and held the four tasks fixed. Nominal 95% intervals used 5,000 resamples for the main comparison, 8,000 for repeat queries and 12,000 over seeds and books for GPU language modeling. Multiple seeds or option orders on the same input do not count as independent items. Some items share contexts, so item resampling may understate context-level uncertainty. The four-seed permutation p-values assume symmetric sign exchangeability. We applied no multiple-comparison adjustment except where specified. An interval containing zero does not demonstrate equivalence. Even data held out from correction training may have appeared in earlier studies or backbone pretraining.

The accompanying code archive contains the underlying records and reproduction procedures. We used [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [FLAN-T5-base](https://huggingface.co/google/flan-t5-base), [PAWS](https://aclanthology.org/N19-1131/), [GLUE](https://huggingface.co/datasets/nyu-mll/glue), [SuperGLUE](https://huggingface.co/datasets/aps/super_glue), [WinoGrande](https://winogrande.allenai.org/) and [Project Gutenberg](https://www.gutenberg.org/). Run logs and reproduction scripts identify the splits, data URLs, model revisions and archived input hashes.
