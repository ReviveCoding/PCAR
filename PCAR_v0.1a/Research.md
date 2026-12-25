# PCAR v0.1a research notes

This report preserves the v10 V equations and two validation experiments. K appears only in the equations and comparison tables. Δ is reference NLL minus comparator NLL. Tables reporting the difference for V use V as the reference.

### 3.1 Encoding temporal relations in values

Let $K_j,V_j$ be the original key and value of a head. Define $U_j=V_{j-1}$ and $B_j=V_{j-2}$, with zeros before the sequence. $J_i$ contains all positions in the current block through time $i$. The implementation computes

$$
p_{ij}=\operatorname{softmax}_{j\in J_i}\left(\frac{Q_i^\top K_j}{8}\right),\quad
W_j=U_j+U_j\odot Z_j,\qquad L_i=\sum_{j\in J_i}p_{ij} W_j.
$$

K uses $Z_j=K_j$ and V uses $Z_j=B_j$. Retrieval at $j$ transmits content from $j-1$. K combines the current retrieval representation with preceding content. V combines content from the two prior positions. Each token needs one multiplication and addition before attention. Given a remote read $R_i$ from the original keys and values of earlier blocks, the final representation is $(1-\alpha_i)L_i+\alpha_iR_i$. The first block uses $\alpha_i=0$. Subsequent blocks use $1/(2+(i\bmod32))$. Only the third of five layers reads the last two slots from every completed block. The other layers read only the preceding block. We retained residual connections, Pre-LN, positional encoding and the two slots.

The probabilities $p$ are nonnegative and sum to one. The coordinatewise multiplier $1+Z$ can be negative and has no magnitude bound. There is no separate validity classifier or per-token compute skipping. Access to earlier tokens across block boundaries can confound comparisons with the original HA2. We therefore added square and mean controls with the same information.

### 3.2 Expressivity

For one query, write the weighted mean as $E_p$. Then

$$
L_i=\mu_U+\mu_U\odot\mu_Z+
E_p[(U-\mu_U)\odot(Z-\mu_Z)] .
$$

The last term is the diagonal covariance that depends on keeping the pairs aligned. For K, $Z=K$ and $\partial p_j/\partial q=p_j(K_j-\mu_K)^\top/\sqrt d$, so the term is $\sqrt d\,\mathrm{diag}(\partial\mu_U/\partial q)$. For V, $Z=B$, and the same query derivative identity generally fails. Neither implementation needs to evaluate a Jacobian.

In one coordinate of V, the mixed partial derivative of $u(1+b)$ is 1. For $f(u)+g(b)$, both the mixed partial and the four-corner finite difference are zero. For V, the latter equals $(u_1-u_0)(b_1-b_0)$. A plain sum, a sum of independent squares or a one-sided transformation therefore cannot recover this product for every input. Changing the retrieval weights and earlier layers together can remove this restriction.

### 3.3 When should performance change?

Let $p$ be the baseline predictive distribution, $y$ the correct label and $d$ the final logit change. Then $p'_j=p_j e^{d_j}/\sum_k p_k e^{d_k}$. Substitution gives

$$
L'-L=\mathrm{KL}(p\Vert p')-(d_y-E_p d).
$$

Improvement requires the centered logit gain for the correct label to exceed the cost of changing the distribution. For an optimal classifier, adding joint features $C$ to a mean representation $S$ reduces ideal loss by $H(Y\mid S)-H(Y\mid S,C)=I(Y;C\mid S)$. For an actual classifier, expected log loss equals conditional entropy plus the mean KL error relative to the true conditional distribution. Subtract the new model's additional KL error from the ideal gain. Two large Transformers with the same input information have no guaranteed positive gain. The following experiments isolate the effects that can be identified.

### 3.4 Relation to prior work

[KV Shifting Attention](https://proceedings.mlr.press/v267/xu25ac.html) includes a one-step lag through a learned linear temporal shift. Both v10 transformations are special cases of the bilinear convolutions of [Dauphin et al.](https://proceedings.mlr.press/v70/dauphin17a.html) with suitable lag filters and biases. We claim no priority for shifts or products. Candidate contributions include reusing existing representations under a two-slot constraint, deriving falsifiable predictions by decomposing the interaction, and combining fixed-time, fixed-update and retrained controls.

## Validation experiments

We trained the entire model from scratch on an NVIDIA GeForce RTX 4090 Laptop GPU with PyTorch 2.7.1+cu126. The five layers used width 192, three heads of width 64, block size 32 and FFN width 768. Two 256-byte inputs supplied 512 targets per update. Of 2,265,306 registered parameters in the main comparison, 30 legacy gates were unused. Only the learned linear lag variant, kv, activated the 60 mixing coefficients. Other main variants had 2,265,216 active parameters each. The first three exploratory runs did not register mixing coefficients.

- We concatenated the body bytes of [Project Gutenberg](https://www.gutenberg.org/) books 1661, 2701 and 1342 and sampled random starts. Windows could cross book boundaries. We reset history for each training sequence. Evaluation used 16 evenly spaced windows per book, for 48 windows and 12,288 predicted bytes per main comparison. Books and windows received equal weight. Replications used different book IDs but could share authors or fictional settings. See `evidence.json` for the original SHA-256 values and `README.md` for the edition change in book 1342.

### 4.4 Independently selected learning rates

Books 76, 120 and 174, six seeds, v10 K as reference. We adjusted for eight comparisons. Wins count the seeds won by the reference and the windows won after averaging over seeds.

Fixed budget of 768 updates

| Model | NLL | Mean updates | Mean seconds | Δ | Adjusted interval | Seed wins | Window wins / 48 |
|---|---:|---:|---:|---:|---|---:|---:|
| v10 K | 1.88276 | 768.0 | 2.056 | Reference |  |  |  |
| Original HA2 | 2.11606 | 768.0 | 1.969 | −0.23330 | [−0.25850, −0.20628] | 6 / 6 | 48 |
| One-step lag | 1.97532 | 768.0 | 2.010 | −0.09256 | [−0.10824, −0.07081] | 6 / 6 | 47 |
| Previous value squared | 1.90855 | 768.0 | 2.033 | −0.02579 | [−0.03957, −0.01227] | 6 / 6 | 43 |
| v0.1a | 1.88022 | 768.0 | 2.005 | +0.00254 | [−0.01995, +0.02021] | 2 / 6 | 19 |

Training limit of 2.8 seconds

| Model | NLL | Mean updates | Mean seconds | Δ | Adjusted interval | Seed wins | Window wins / 48 |
|---|---:|---:|---:|---:|---|---:|---:|
| v10 K | 1.81828 | 1035.3 | 2.681 | Reference |  |  |  |
| Original HA2 | 2.01319 | 1072.0 | 2.717 | −0.19491 | [−0.22715, −0.16389] | 6 / 6 | 48 |
| One-step lag | 1.89676 | 1038.7 | 2.711 | −0.07849 | [−0.09346, −0.05781] | 6 / 6 | 47 |
| Previous value squared | 1.83923 | 1038.7 | 2.697 | −0.02095 | [−0.03982, +0.00035] | 6 / 6 | 41 |
| v0.1a | 1.80380 | 1045.3 | 2.699 | +0.01448 | [+0.00215, +0.02846] | 0 / 6 | 15 |

Direct follow-up comparisons with V used an adjustment for 20 contrasts covering ten possible pairs of five methods and two budgets. Each row reports V minus the row model. At 768 updates the results did not clearly distinguish K and V. At 2.8 seconds V won all six seeds. This includes the advantage of using two previous positions.

| Condition | Control | V difference | Adjusted interval | Seed wins |
|---|---|---:|---|---:|
| 768 updates | v10 K | −0.00254 | [−0.02243, +0.02224] | 4 / 6 |
| 768 updates | Original HA2 | −0.23584 | [−0.26947, −0.19847] | 6 / 6 |
| 768 updates | One-step lag | −0.09510 | [−0.11655, −0.06767] | 6 / 6 |
| 768 updates | Previous value squared | −0.02833 | [−0.04603, −0.00793] | 6 / 6 |
| 2.8 s | v10 K | −0.01448 | [−0.02988, −0.00086] | 6 / 6 |
| 2.8 s | Original HA2 | −0.20939 | [−0.24510, −0.17614] | 6 / 6 |
| 2.8 s | One-step lag | −0.09297 | [−0.11077, −0.06746] | 6 / 6 |
| 2.8 s | Previous value squared | −0.03543 | [−0.05280, −0.01735] | 6 / 6 |

### 4.5 Matching both positions and extending training to 1,536 updates

Books 46, 514 and 1184, six seeds, v0.1a as reference. We adjusted for 15 comparisons. Wins count seeds won by the reference and windows won after averaging over seeds.

Fixed budget of 768 updates

| Model | NLL | Mean updates | Mean seconds | Δ | Adjusted interval | Seed wins | Window wins / 48 |
|---|---:|---:|---:|---:|---|---:|---:|
| v0.1a | 2.01192 | 768.0 | 1.984 | Reference |  |  |  |
| v10 K | 2.02673 | 768.0 | 2.085 | −0.01481 | [−0.03565, +0.00803] | 5 / 6 | 37 |
| Previous value squared | 2.04190 | 768.0 | 1.927 | −0.02998 | [−0.04693, −0.01295] | 6 / 6 | 47 |
| Value two steps back squared | 2.05888 | 768.0 | 2.087 | −0.04696 | [−0.06756, −0.02651] | 6 / 6 | 48 |
| Mean of two values | 2.13553 | 768.0 | 2.051 | −0.12361 | [−0.14698, −0.09952] | 6 / 6 | 48 |
| Alternating | 2.00285 | 768.0 | 2.022 | +0.00907 | [−0.00896, +0.02209] | 1 / 6 | 16 |

Fixed budget of 1,536 updates

| Model | NLL | Mean updates | Mean seconds | Δ | Adjusted interval | Seed wins | Window wins / 48 |
|---|---:|---:|---:|---:|---|---:|---:|
| v0.1a | 1.88685 | 1536.0 | 3.907 | Reference |  |  |  |
| v10 K | 1.91114 | 1536.0 | 4.017 | −0.02429 | [−0.04754, −0.00826] | 6 / 6 | 41 |
| Previous value squared | 1.91697 | 1536.0 | 3.788 | −0.03012 | [−0.04498, −0.01169] | 6 / 6 | 44 |
| Value two steps back squared | 1.92023 | 1536.0 | 3.986 | −0.03338 | [−0.05178, −0.01660] | 6 / 6 | 46 |
| Mean of two values | 1.99033 | 1536.0 | 3.875 | −0.10348 | [−0.12136, −0.08086] | 6 / 6 | 48 |
| Alternating | 1.88739 | 1536.0 | 3.977 | −0.00054 | [−0.01881, +0.01259] | 4 / 6 | 24 |

Training limit of 4.4 seconds

| Model | NLL | Mean updates | Mean seconds | Δ | Adjusted interval | Seed wins | Window wins / 48 |
|---|---:|---:|---:|---:|---|---:|---:|
| v0.1a | 1.88368 | 1638.0 | 4.392 | Reference |  |  |  |
| v10 K | 1.89985 | 1650.7 | 4.355 | −0.01617 | [−0.04563, +0.01561] | 4 / 6 | 36 |
| Previous value squared | 1.90717 | 1744.0 | 4.396 | −0.02348 | [−0.06888, +0.03044] | 5 / 6 | 37 |
| Value two steps back squared | 1.91609 | 1632.7 | 4.368 | −0.03241 | [−0.05578, −0.01088] | 6 / 6 | 43 |
| Mean of two values | 1.97768 | 1689.3 | 4.397 | −0.09400 | [−0.13077, −0.05937] | 6 / 6 | 46 |
| Alternating | 1.87583 | 1630.7 | 4.360 | +0.00785 | [−0.01072, +0.02498] | 2 / 6 | 15 |

At 4.4 seconds V beat the two-step square control by 0.0280, 0.0500 and 0.0192 nats on the three books. It won 43 of 48 windows after averaging over seeds. Both paths read the same two positions and retain the previous value. Only one operand in the product changes. Under the time limit V averaged 1,638.0 updates and the control 1,632.7. At exactly 1,536 updates V also won all six seeds. Reversing execution order leaves only three effectively independent blocks, limiting exact tests.

A stronger counterexample is the alternating variant. At 4.4 seconds its mean of 1.87583 was lower than V's 1.88368. At 1,536 updates the two were close at 1.88739 and 1.88685, respectively. The difference remains uncertain under both budgets. Squaring the previous value allowed 106 more updates on average under the time budget, and its adjusted interval relative to V included zero. We retained V as the reference for combining two positions and kept the alternating variant as a strong comparator. The results do not identify a universal winner.
