# Milestone 1
## Group15
## 1. The result we will reproduce

We will use Nanda's one-layer modular-addition setup to reproduce the delayed train/test transition at 30% training data, comparing with Nanda Fig. 2 and the phenomenon in Power Fig. 1 left. We will also compare training fractions 25%, 30%, 35% and 40%, using Power Fig. 1 center and Nanda Figs. 20-21 as references. The card requires three initialization seeds per fraction and 40,000 full-batch steps per run. The 30% runs are shared, giving 12 unique core runs.

The course measures the first evaluated step at training accuracy >= 99.9% and test accuracy >= 99%, with delay defined as test-threshold step minus train-threshold step. Nanda Fig. 21 measures crossing loss < 1e-6. Power Fig. 1 center measures steps to 99% validation accuracy.

## 2. Claims, figures and supporting runs (Task 1)

### 2.1 Power et al. - claims and evidence

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| A transformer can memorize long before generalizing. For division modulo 97 using 50% of the equations, training accuracy is nearly perfect before 1,000 updates, while validation accuracy approaches that level only near 1,000,000 updates. | Fig. 1 left, p. 1; Section 3.1, p. 2. Appendix A.1.2, p. 7 specifies Adam without weight decay and the extended training budget. | 3 seeds. Appendix A.1.2, p. 7 states three seeds per experiment and dataset size, with a separate exception for Section 3.1.1. |
| Less training data requires substantially more optimization to generalize. The displayed learning-time experiment uses multiplication in S5 and measures steps to 99% validation accuracy. | Fig. 1 center, p. 1; Section 3.1.1, pp. 2-3. The line is the median; markers show individual runs, including runs that miss the threshold within 500,000 updates. | 7 seeds per dataset size. Explicit exception for Section 3.1.1 in Appendix A.1.2, p. 7. |
| Among the tested interventions on multiplication in S5, weight decay gives the largest improvement in data efficiency within 100,000 updates. | Fig. 2 left, p. 3; Section 3.3, pp. 3-4; intervention definitions in Appendix A.1.2, pp. 6-7. The y-axis is best validation accuracy. | 3 seeds per intervention and dataset size, under the general rule in Appendix A.1.2, p. 7. |
| Validation loss can fall, rise for a long period, and then fall again after memorization. The division-modulo-97 example rises roughly from 100 to 100,000 updates before its second descent. | Fig. 4 and Appendix A.2, p. 7; Section 3.1, p. 2. Appendix A.2 connects these losses to the accuracy curves in Fig. 1. | 3 seeds under Appendix A.1.2, p. 7. These are the same division runs shown in Fig. 1 left. |
| Generalization depends on the binary operation and available data. Some operations generalize from small fractions, while others fail within the tested budget even with large training fractions. | Fig. 2 right and Section 3.2, p. 3; operation definitions in Appendix A.1.1, p. 6. Plotted performance uses a 100,000-update budget. | 3 seeds per operation and dataset size. Both the Fig. 2 caption and Section 3.2 explicitly state the three-run average. |

### 2.2 Nanda et al. - generalization and mechanism

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| With one-layer transformers on addition modulo 113, using 30% of all input pairs, training accuracy reaches near 100% early and test accuracy improves much later. Section 3 describes generalization at around 10,000 full-batch epochs. | Fig. 2 and Section 3, p. 3. The plots include individual runs and average curves. Each full-batch epoch is one optimizer step. | 5 random seeds, explicitly stated in the Fig. 2 caption. |
| In the data-fraction sweep, grokking occurs at 30-50%. The 10% and 20% settings do not grok within 40,000 epochs, while fractions of 60% or more yield immediate generalization. | Appendix C.2.2, p. 22; Fig. 20 and caption, p. 23. Panels at 40% and above show only the first 5,000 epochs. The 40,000-epoch failure statement comes from the caption. | 1 train/test curve pair shown per fraction. Total seeds per fraction are unspecified; the public sweep file uses a different fraction grid (Section 2.4). |
| At lower fractions that generalize, test loss takes longer to cross 1e-6, while train-loss crossing times change much less. | Fig. 21 and caption, p. 24; Appendix C.2.2, p. 22. The x-axis covers fractions 0.3 through 0.9. | Seeds per fraction and aggregation are not explicitly reported for this plot. The nearby five-seed caption belongs to Fig. 22, a two-layer experiment. |
| The studied models implement modular addition using a sparse Fourier-based mechanism. Key-frequency ablations damage performance, while retaining only key frequencies can improve it. | Sections 3.1 and 4, pp. 3-8; Fig. 6, p. 7. Other runs are supported by Appendix C.2.1, Figs. 16-17 and Tables 3-4, pp. 18-21. | 1 mainline run in Fig. 6, plus 4 other seeds in Appendix C.2.1, for 5 runs in this same-setup check. Table 4 lists the four additional seeds individually. |
| Training can be separated into memorization, circuit formation and cleanup. Restricted loss declines before the test-loss drop, while excluded loss rises during circuit formation. The accuracy jump occurs during cleanup. | Fig. 7, p. 8; Sections 5.1-5.2, pp. 8-9; Fig. 13, p. 18. Four other runs are examined in Figs. 18-19, pp. 22-23, and Appendix C.2.1. | Three-phase account: 5 runs (1 mainline in Fig. 7 + 4 other seeds in Figs. 18-19), with varying phase timing. Excluded-loss rise: 1 run directly plotted in Fig. 7. Figs. 18-19 show train/test/restricted loss and Gini measures for the other four, without excluded-loss curves. |

### 2.3 Nanda et al. - regularization and evidence limits

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| In the displayed one-layer modular-addition run with weight decay removed, the model fits the training data but does not grok within the shown training horizon. Excluded loss does not show the increase associated with circuit formation. | Section 5.3, p. 9; Appendix D.1, p. 26; Fig. 26, p. 28. The caption explicitly identifies a selected run. | 1 seed displayed, identified by the caption. Total runs for this condition are unspecified; the public checkpoint ends at 5,000 steps, earlier than the plotted horizon (Section 2.4). |
| For the compared positive weight decays, weaker decay delays grokking. Fig. 27 shows later test-loss improvement with lambda = 0.3 than with lambda = 3.0. | Section 5.3, p. 9; Fig. 27 and its caption, p. 28. Appendix D.1, p. 26 contains a conflicting numerical sentence, recorded in Section 6. | 3 runs shown per decay (6 across the two settings). Each panel contains 3 individual training-loss curves and 3 individual test-loss curves, plus their respective means. |
| Other regularization can induce grokking. The authors report it for all three seeds at dropout p = 0.2 and p = 0.5, but for none of the tested L1-regularization settings. | Appendix D.1 and Fig. 28, p. 29. Tested dropout probabilities are 0.2, 0.5 and 0.8; L1 strengths are 1, 10 and 100. | 3 random seeds per regularization setting, explicitly stated on p. 29. This statement is attached to the dropout/L1 experiments. |

### 2.4 Unspecified run counts

For Figs. 20-21, Table 5 lists one analyzed model per 40-90% fraction but gives no total seed count or aggregation rule. The public `mod_addition_frac_train_sweep.pth` uses fractions 25%, 28%, 30%, 40%-90% and 95%, omitting Fig. 20's 10% and 20% settings. For Fig. 26, the public `mod_addition_no_wd.pth` ends at 5,000 steps, while the plotted trajectory extends to about 40,000. These artifacts do not establish the figures' total run counts.

## 3. Recipes, differences and implementation choices (Task 2)

### 3.1 Nanda's mainline recipe

We consulted the authors' `transformers.py`, `helpers.py` and `Grokking_Analysis.ipynb` at [commit 23d2c64](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/tree/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1) for architecture, initialization, splitting, loss, Adam settings and warm-up. The paper omits initialization distributions, attention/residual implementation, biases, dropout, Adam betas and warm-up; these follow the code. Below, CODE, HELP and NB refer to these files; notebook cell indices are zero-based.

| Component | Recipe |
| --- | --- |
| Task | Predict `(a + b) mod 113` for all ordered pairs with `0 <= a,b < 113`: 12,769 examples. |
| Tokens and target | Input is `a b =`, length 3. Integer tokens represent residues; token 113 is `=`. Read the answer at the final position. The code has 114 input and output vocabulary entries, with labels in 0-112. |
| Data split | Paper: 30% training, all remaining pairs for test, with no separate validation set. Code shuffles the complete pair list with Python `random.seed(seed)` and takes `int(frac_train * 12769)` examples: 3,830 train and 8,939 test at 30%. |
| Transformer | One layer; residual width 128; 4 attention heads of width 32; MLP hidden width 512 and ReLU. Learned token and positional embeddings; independent embedding and unembedding matrices. No LayerNorm. |
| Attention and residuals | Causal attention including the current position; scores divided by `sqrt(32)` before softmax. Add attention output to the residual stream, then add the MLP output. Keep both residual connections. |
| Biases and dropout | MLP input/output biases are trainable and initialized to zero. Attention projections and unembedding have no biases. No dropout in the mainline implementation. |
| Objective | Mean cross-entropy at the final input position only, with all 114 logits, including `=` as a possible but never correct answer. Public training uses float32 log-softmax; notebook cell 26 uses float64. Our float64 choice is specified in Section 3.4; the source difference is recorded in Section 6. |
| Optimizer | AdamW, learning rate 0.001, decoupled weight decay 1. The code supplies all model parameters in one group, so embeddings and MLP biases are included. |
| Adam details | `betas=(0.9, 0.98)`, from code. The paper omits these Adam details. `eps` and `amsgrad` are omitted in code; our choices are `eps=1e-8`, `amsgrad=False` ([AdamW defaults](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)). |
| Learning-rate schedule | `LambdaLR(optimizer, lambda step: min(step/10, 1))`: linear warm-up over scheduler indices 0-10, then constant learning rate. The training loop calls `optimizer.step()` before `scheduler.step()`. |
| Batch and budget | Full-batch training, one optimizer step per epoch; 40,000 epochs in the paper. At 30%, the code's split gives a batch of 3,830 examples. No gradient clipping in the published training step. |
| Evaluation and repetitions | Evaluate on all held-out pairs. Fig. 2 shows train/test accuracy and loss over 5 random seeds. The notebook's ordinary train/test metrics exclude the `=` logit, using 113 classes for the Fig. 2 comparison. The paper does not specify a universal evaluation cadence or numeric seed list in Section 3. |

#### Initialization recovered from code

Matrix entries are independent standard-normal samples divided by the listed denominator. Shapes use the authors' storage orientation.

| Parameter | Shape | Initialization |
| --- | --- | --- |
| Token embedding `W_E` | 128 x 114 | `randn / sqrt(128)` |
| Position embedding `W_pos` | 3 x 128 | `randn / sqrt(128)` |
| Each of `W_Q`, `W_K`, `W_V` | 4 x 32 x 128 | `randn / sqrt(128)` |
| Attention output `W_O` | 128 x 128 | `randn / sqrt(128)` |
| MLP input `W_in` | 512 x 128 | `randn / sqrt(128)` |
| MLP output `W_out` | 128 x 512 | `randn / sqrt(128)` |
| Unembedding `W_U` | 128 x 114 | `randn / sqrt(114)` |
| MLP biases `b_in`, `b_out` | 512; 128 | Zero |

Initialization source: [CODE] lines 158-245; [NB] cell 24. Baseline global scale factor: 1.

#### Appendix C.2.2

Appendix C.2.2 varies training fractions from 10% to 90% with the one-layer, P=113 setup. Fig. 21 records steps to loss < 1e-6. The two-layer and alternative-prime experiments are separate robustness conditions. [Nanda, pp. 22-26]

### 3.2 Power's recipe for Fig. 1 left

| Component | Fig. 1 left recipe |
| --- | --- |
| Task and domain | Division modulo 97: target `x * inverse(y) mod 97`, with `0 <= x < 97` and `1 <= y < 97`. There are 97 x 96 = 9,312 ordered examples; zero denominators are excluded. |
| Input and prediction | Equations are tokenized as `x op y = answer`, with a separate token for each residue. Use the preceding `x op y =` context to predict the answer. Loss and accuracy are evaluated only on the answer part. |
| Split | Random 50% training and 50% validation: 4,656 examples each. A fraction is chosen randomly for each training run. No third holdout is described. |
| Model | Decoder-only transformer with causal attention, 2 layers, width 128, 4 attention heads and about 400,000 non-embedding parameters. |
| Optimizer and decay | Adam with **no weight decay** for Section 3.1, which includes Fig. 1 left. |
| Learning rate, betas and schedule | Learning rate 0.001; betas 0.9 and 0.98; linear warm-up for the first 10 updates; no later annealing. Appendix A.1.2 gives these shared settings; Section 3.1 overrides the optimizer and budget. |
| Batch | `min(512, half the training-set size)` = 512 examples per update for this figure. |
| Budget | 1,000,000 gradient updates. These are minibatch steps, not full-data epochs. |
| Runs and outputs | 3 random seeds. Fig. 1 left shows training/validation accuracy; Fig. 4 shows the corresponding losses. |
| Details left open | Exact initialization, MLP width/activation, normalization placement, biases, embedding tying, positional-embedding implementation, numerical precision, loss implementation, Adam epsilon, gradient clipping, minibatch sampling/last-batch handling, numeric seeds and evaluation cadence are not specified in the cited recipe. Residual dropout 0.1 is listed as a separate intervention, not a Fig. 1 left setting. |

### 3.3 Differences and expected effect on grokking time

| Aspect | Power Fig. 1 left | Nanda mainline |
| --- | --- | --- |
| Operation and modulus | Division modulo 97, nonzero denominator | Addition modulo 113, all residue pairs |
| Dataset and fraction | 9,312 examples; 50% train = 4,656 | 12,769 examples; 30% train = 3,830 in code |
| Held-out set | Remaining 50%, called validation | Remaining 70%, called test |
| Token context | `x op y =` before answer | `a b =` before answer; operator implicit |
| Depth and size | 2 layers; about 400,000 non-embedding parameters | 1 layer; 512-unit ReLU MLP |
| Architectural detail | Width 128 and 4 heads specified; other internals incompletely specified | Width 128, 4 x 32 heads, learned positions, no LayerNorm, untied embeddings; biases/residuals specified by code |
| Initialization and numerical loss | Not specified in the recipe | Explicit Gaussian scaling; notebook uses float64 log-softmax, helper uses float32 |
| Optimizer and regularization | Adam, weight decay 0 | AdamW, decoupled weight decay 1 on all parameters |
| Batch and step meaning | Minibatch of 512; several updates per pass over training data | Full batch of 3,830; one update per epoch |
| Budget | 1,000,000 updates | 40,000 updates in paper; code default 50,000 |
| Repetitions | 3 seeds for this figure | 5 seeds for Fig. 2 |
| Split/seed documentation | Random split chosen for each run | Code's split is controlled by `config.seed`; the cited setup does not isolate initialization-only variation |
| Metric presentation | Training/validation accuracy; associated losses in Fig. 4 | Training/test accuracy and loss in Fig. 2; notebook comparison uses 113 classes, while public training loss uses 114. Fraction-sweep timing uses loss < 1e-6 in Fig. 21 |

**Pre-experiment expectation: the addition of strong decoupled weight decay will matter most for the grokking step.** Nanda's proposed cleanup mechanism removes memorizing components after a generalizing circuit has formed. With learning rate 0.001 and decay 1, the decay-only multiplier after warm-up is 0.999 per update, giving an e-fold shrinkage time of about 1,000 updates. That sustained pressure is absent in Power Fig. 1 left. Nanda's no-decay and positive-decay comparisons support a strong role for this factor. [Nanda, Section 5.3, p. 9; Appendix D.1, pp. 26, 28]

Operation, depth, training fraction and batch size also differ. Nanda's smaller training fraction tends to delay generalization, while its full-batch update processes about 7.5 times as many examples as Power's minibatch update. The cross-paper comparison does not isolate a causal effect of weight decay; Power eventually groks without it. [Power, pp. 1, 7; Nanda, pp. 22-24]

### 3.4 Decisions for our course replication

Code-derived settings are fixed without tuning. Numeric seeds, primary 114-class metrics, loss precision, step numbering and checkpoint contents below are our implementation choices.

| Setting | Choice and reason |
| --- | --- |
| Data and splits | Use the supplied `grokking_data.py`. One permutation of all pairs; first 10% validation, next f% training, remainder test, shared across fractions and runs. At 30%, the proportions are 10/30/60. |
| Split and initialization seeds | Fix split seed 0 if the generator exposes it; otherwise retain its supplied fixed split. Use initialization seeds 0, 1, 2, resetting model RNGs independently of split construction. Reuse each initialization seed across fractions. |
| Fractions and run budget | 25%, 30%, 35%, 40%; three seeds each; exactly 40,000 full-batch optimizer calls per run. Share the 30% runs with the grokking curve: 12 unique runs. |
| Model and initialization | Use the one-layer architecture and each initialization distribution in Section 3.1, including zero MLP biases, learned positions, residuals, no LayerNorm and no dropout. |
| Output and loss | Train with 114 logits at `=` and mean CE. Primary course loss/accuracy and threshold reports use 114 classes on all three splits. Also record 113-class loss/accuracy and threshold steps at the same checkpoints, labeled as notebook-comparison metrics. |
| Optimizer | AdamW on every trainable parameter; lr=0.001, weight_decay=1, betas=(0.9, 0.98), eps=1e-8, amsgrad=False. No clipping or extra regularizer. |
| Warm-up and step numbering | Preserve `min(k/10, 1)` at scheduler index k and optimizer-then-scheduler order. Step 0 means before any optimizer call; step s means after s calls. With initial scheduler index 0, the first call uses lr=0, the second 0.0001, and the eleventh 0.001; subsequent calls stay at 0.001. |
| Precision | Float32 model parameters/forward pass, float64 log-softmax for training and both evaluation class sets; no mixed precision. |
| Evaluation and checkpoints | At step 0 and every 100 steps through 40,000, evaluate all train/validation/test pairs in `model.eval()` with gradients disabled; resume with `model.train()`. Record accuracy, mean CE and the global L2 norm of all trainable parameters. Save these checkpoints and optimizer/scheduler/RNG state. |
| Thresholds and censoring | First evaluated step with train accuracy >=99.9%; first with test accuracy >=99%; delay = test step - train step, always within one class convention. Report each seed. A missing threshold is "not reached" with final accuracies; average delay only over seeds reaching both and report their count. Plot test-threshold step against training fraction in one panel and delay in a second. Show missing values as open markers at 40,000 steps, with the legend identifying them as not reached. |
| Selection and stopping | Run the full budget without stopping on test or validation loss. Use validation for any future permitted selection. Early stopping is evaluated retrospectively. |

## 4. Early stopping on paper (Task 3)

### 4.1 Rule

Every strict decrease in the best validation loss resets patience and saves the checkpoint. If the last improvement is at step b, stop at b + 1,000 and retain the accuracy at b. [topic card, p. 3]

Power uses minibatch steps on a logarithmic x-axis. Nanda uses full-batch epochs on a linear x-axis, with one epoch equal to one optimizer step.

### 4.2 Results

| Curve used | Best checkpoint | Estimated stop step | Retained held-out accuracy |
| --- | --- | --- | --- |
| Power Fig. 4, p. 7: prominent dark-green validation-loss curve, division modulo 97, 50% training data. | About 100 minibatch steps. | About **1,100 minibatch steps**. | About **1-2%**, from Fig. 1 left at the retained checkpoint. The paper calls this held-out split validation. |
| Nanda Fig. 2 right, p. 3: thin pale-red individual test-loss curve with the earliest large fall, reaching about 1e-6 around 5,000 steps. Test loss serves as validation loss for this exercise. | Approximately step 0. | About **1,000 full-batch steps**. | About **0-1%**, from the initial red-curve cluster in Fig. 2 left. |

**Power.** Validation loss reaches an early minimum near 100 updates, then rises for much longer than 1,000 updates. Appendix A.2 links this loss trajectory to the accuracy curves in Fig. 1. The shallow minimum gives a visual best-step range of roughly 50-200, corresponding to a stop around 1,050-1,200; retained accuracy remains in the low single digits. [Power, pp. 1, 7]

**Nanda.** The selected individual loss rises from its initial value and remains above it through about step 1,000, so patience expires before the later descent. The PDF does not label its numeric seed. Overlapping curves near the origin limit the best-step reading to approximately zero and the stop-time reading to within a few hundred steps of 1,000; the exact per-seed initial accuracy is unresolved. [Nanda, p. 3]

### 4.3 Application to our runs

Apply the same rule retrospectively to the validation losses of the three 30% runs, evaluated every 100 steps through 40,000. For each seed, report the best-validation step, trigger step and retained checkpoint's test accuracy, using the 114-class primary metrics defined in Section 3.4. [topic card, pp. 1-3]

## 5. Extension question, hypothesis and mechanism predictions (Task 4)

### 5.1 Extension question and hypothesis

**Extension A: initialization scale.** Does changing the initial weight norm change grokking delay in Nanda's one-layer modular-addition transformer with AdamW weight decay 1?

Multiply every randomly initialized parameter tensor by `alpha in {0.25, 0.5, 1, 2, 4}`, including token and positional embeddings. Zero-initialized biases remain zero. Alpha=1 is the replication baseline. This follows [the topic card, p. 3](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=3).

**Our pre-experiment hypothesis.** Alpha=0.5 will leave delay approximately unchanged as learning rebuilds weight norm. Alpha=2 and 4 will modestly increase delay, usually by no more than the baseline seed spread. Alpha=0.25 may move both thresholds later, without reliably reducing delay.

### 5.2 Predictions from the two explanations

Our predictions below apply [Prince's norm account, Section 20.4.4 and Fig. 20.13, printed pp. 413-414](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=427) and [Nanda's cleanup account, Fig. 7 and Sections 5.2-5.3, pp. 8-9](https://github.com/IssacBytes/Grokking/releases/download/Readings/ProgressMeasuresforGrokkingviaMechanis-.pdf#page=8) to this extension.

| Explanation | Direction of grokking-delay change relative to alpha=1 | Expected size relative to seed spread | Direction of the 99.9% training-accuracy threshold step |
| --- | --- | --- | --- |
| Prince: initial norm controls entry into a generalizing regime | Alpha=0.5 should shorten delay if it moves initialization toward that regime; alpha=2 and 4 should lengthen it. Alpha=0.25 may fall below a useful norm range, making its delay direction ambiguous. | A systematic ordering by scale is expected when initial norm remains influential. With this strong decay, we expect modest changes at 0.5 and 2, usually within the seed spread; alpha=4 is the strongest candidate for a shift comparable to that spread. | Alpha=0.5: approximately unchanged or earlier if fitting remains efficient. Alpha=0.25: later if the norm is too small. Alpha=2 and 4: later, following Fig. 20.13, with the test threshold delayed more than the training threshold. |
| Nanda: learning forms a generalizing circuit and decay removes memorizing components | Alpha=0.5 should leave delay approximately unchanged if memorization restores the norm. Alpha=2 and 4 may modestly lengthen cleanup if excess memorizing components persist. Alpha=0.25 has no fixed delay direction because slower fitting can move both thresholds. | Generally smaller than the seed spread if the norm trajectories converge during memorization/circuit formation. A persistent separation through cleanup would instead predict a larger effect. | Alpha=0.5: approximately unchanged. Alpha=0.25: later if small activations slow fitting. Alpha=2 and 4: possibly later during the initial optimization transient. These fitting-time predictions are auxiliary hypotheses; the cleanup explanation alone does not determine them. |

With the decay multiplier 0.999 from Section 3.3, an excess initial factor alpha decays to the baseline initial scale in `log(alpha) / -log(0.999)` updates: about 693 for alpha=2 and 1,386 for alpha=4. These decay-only times exclude gradients and are shorter than the several-thousand-step seed variation in Nanda Fig. 2, motivating our weak-effect hypothesis. [Topic card, pp. 3-4](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=3).

### 5.3 Controlled comparison

Use Section 3.4's recipe, fixed 30% training split, evaluation schedule and missing-threshold rules. Write the two threshold steps as `T_train` and `T_test`, and delay as `D = T_test - T_train`.

| Setting | Protocol |
| --- | --- |
| Initialization | Seeds 0, 1, 2. For each seed, construct one baseline set of initial tensors and scale copies by each alpha. Apply scaling once, before training, to every randomly initialized tensor; retain zero biases. |
| Budget | Five scales x three seeds = 15 runs, each with 40,000 full-batch steps. Reuse the three alpha=1 replication runs: 12 additional runs, or 24 unique runs including the full 12-run core replication. |
| Initial norm | The paired initial norms satisfy `norm(alpha, seed, 0) = alpha * norm(1, seed, 0)`. |

### 5.4 Comparison and interpretation

For each seed, calculate changes relative to its alpha=1 run:

```text
delta_T_train = T_train(alpha) - T_train(1)
delta_T_test  = T_test(alpha)  - T_test(1)
delta_D       = delta_T_test - delta_T_train
```

For each alpha, report every seed's threshold steps, delay and final accuracies, with two separate counts:

- `n_complete`: runs at that alpha reaching both thresholds. The mean delay uses these runs only; it is unavailable when `n_complete=0`.
- `n_paired`: seeds reaching both thresholds at both that alpha and alpha=1. The median paired delay change uses this intersection only and is reported alongside `n_paired`; it is unavailable when `n_paired=0`.

Unreached thresholds remain missing, with each affected run listed separately. They are not replaced by 40,000 in delay calculations. Each paired threshold change uses only seeds with that threshold observed in both conditions, with its own pair count. [Topic card, pp. 2-3](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=2).

Compare paired delay changes with the baseline delay range, `max(D at alpha=1) - min(D at alpha=1)`, when all three baseline delays are observed. This range describes seed spread. Plot norm trajectories alongside threshold results; equal shifts in `T_test` and `T_train` leave delay unchanged.

Across three valid pairs, a consistent reduction at alpha=0.5 and increase at alpha=2 or 4 beyond the baseline spread would support an initial-norm effect. Similar delays accompanied by converging norm trajectories would support the hypothesis that early learning and decay erase much of the scale effect, while also remaining compatible with Prince's account under strong decay. With only one valid pair, a small change describes that pair only; the other runs' unreached thresholds remain separate outcomes, and the condition is not summarized as having no effect. A longer delay alone would not uniquely establish Nanda's cleanup mechanism, since both explanations can predict it.

## 6. Source discrepancies

**Weight-decay timing.** Nanda Appendix D.1, p. 26 assigns about 3,000 epochs to lambda=0.3 and 20,000 to lambda=3.0. This reverses the direction in Section 5.3 and Fig. 27. We use the figure-supported conclusion that weaker decay delays grokking; exact timings remain unresolved. [Nanda, pp. 9, 26, 28]

**Restricted-loss caption.** Fig. 18 says restricted loss declines before train loss. Its curves, Fig. 7 and Section 5.2 show the relevant decline preceding test loss instead. [Nanda, pp. 8-9, 22]

**Training horizon.** The code and saved notebook configuration specify 50,000 epochs; the paper specifies 40,000, and notebook cell 36 analyzes epoch 40,000. Our budget is 40,000, matching the paper and card. [Nanda, p. 3; topic card, p. 1; CODE; NB, cells 34-36]

**Output classes.** Public training uses 114 logits. Notebook cells 53-54 remove the `=` logit for ordinary train/test metrics, plotted in cell 77. Removing that class changes loss and can change accuracy and threshold steps when `=` is the highest logit. Our primary metrics use 114 classes; separate 113-class metrics provide the notebook comparison. [CODE; NB]

**Loss precision.** The public training path uses the float32 cast in `helpers.py` line 111; notebook cell 26 uses float64. We choose float64 log-softmax to reduce low-loss rounding. Historical mainline training precision is unconfirmed. Appendix D.2 reports that reduced loss precision can induce slingshots. [HELP; NB; Nanda, pp. 29-30]
