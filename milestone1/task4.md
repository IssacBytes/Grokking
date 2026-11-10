# Milestone 1 / Task 4

## 1. Extension question and hypothesis

**Extension A: initialization scale.** Does changing the initial weight norm change grokking delay in Nanda's one-layer modular-addition transformer with AdamW weight decay 1?

Multiply every randomly initialized parameter tensor by `alpha in {0.25, 0.5, 1, 2, 4}`, including token and positional embeddings. Zero-initialized biases remain zero. Alpha=1 is the replication baseline. This follows [the topic card, p. 3](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=3).

**Our pre-experiment hypothesis.** Alpha=0.5 will produce little change in grokking delay relative to alpha=1 because learning rebuilds weight norm during memorization. Alpha=2 and 4 will tend to increase delay, but the shift will usually be comparable to or smaller than the baseline seed spread. Alpha=0.25 may slow fitting enough to move both threshold steps later; we do not predict a reliable reduction in delay for this setting. We expect the clearest scale effect to appear in the initial norm and early training trajectory, with weaker separation by the time grokking occurs.

## 2. Predictions from the two explanations

Prince describes generalization improving when weight norm enters a suitable range: excess norm delays generalization, while too little norm limits the model's ability to fit variation. Fig. 20.13 also shows slower training at larger initial norms. [Understanding Deep Learning, Section 20.4.4, printed pp. 413-414; PDF pp. 427-428](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf#page=427).

Nanda describes memorization, circuit formation and cleanup. During cleanup, weight decay favors the lower-norm Fourier solution over memorizing components; the total weight norm changes during the preceding phases as well. [Nanda, Fig. 7 and Sections 5.2-5.3, pp. 8-9](https://github.com/IssacBytes/Grokking/releases/download/Readings/ProgressMeasuresforGrokkingviaMechanis-.pdf#page=8).

The table gives our extension-specific predictions from these explanations. Effect sizes and the extrapolation to this initialization sweep are hypotheses, not measured results from either source.

| Explanation | Direction of grokking-delay change relative to alpha=1 | Expected size relative to seed spread | Direction of the 99.9% training-accuracy threshold step |
| --- | --- | --- | --- |
| Prince: initial norm controls entry into a generalizing regime | Alpha=0.5 should shorten delay if it moves initialization toward that regime; alpha=2 and 4 should lengthen it. Alpha=0.25 may fall below a useful norm range, making its delay direction ambiguous. | A systematic ordering by scale is expected when initial norm remains influential. With this strong decay, we expect modest changes at 0.5 and 2, usually within the seed spread; alpha=4 is the strongest candidate for a shift comparable to that spread. | Alpha=0.5: approximately unchanged or earlier if fitting remains efficient. Alpha=0.25: later if the norm is too small. Alpha=2 and 4: later, following Fig. 20.13, with the test threshold delayed more than the training threshold. |
| Nanda: learning forms a generalizing circuit and decay removes memorizing components | Alpha=0.5 should leave delay approximately unchanged if memorization restores the norm. Alpha=2 and 4 may modestly lengthen cleanup if excess memorizing components persist. Alpha=0.25 has no fixed delay direction because slower fitting can move both thresholds. | Generally smaller than the seed spread if the norm trajectories converge during memorization/circuit formation. A persistent separation through cleanup would instead predict a larger effect. | Alpha=0.5: approximately unchanged. Alpha=0.25: later if small activations slow fitting. Alpha=2 and 4: possibly later during the initial optimization transient. These fitting-time predictions are auxiliary hypotheses; the cleanup explanation alone does not determine them. |

At learning rate 0.001 and decay 1, decay alone multiplies weights by 0.999 per update after warm-up. The time for an excess factor alpha to decay to the baseline initial scale is:

```text
t_excess(alpha) = log(alpha) / -log(0.999)
t_excess(2)     ≈ 693 steps
t_excess(4)     ≈ 1,386 steps
```

These are decay-only times to a fixed reference norm, not predicted grokking delays. Gradients also change the weights. The short timescale relative to the several-thousand-step variation in Nanda Fig. 2 motivates our expectation of a weak effect under this optimizer. [Topic card, pp. 3-4](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=3).

## 3. Controlled comparison

| Setting | Protocol |
| --- | --- |
| Task and data | Addition modulo 113; 30% training data, 10% validation and 60% test, using the same fixed split for every condition. |
| Initialization | Seeds 0, 1, 2. For each seed, construct one baseline set of initial tensors and scale copies by each alpha. Apply scaling once, before training, to every randomly initialized tensor; retain zero biases. |
| Fixed recipe | One layer, residual width 128, four 32-dimensional heads, 512-unit ReLU MLP, no LayerNorm or dropout. AdamW with lr=0.001, decay=1, betas=(0.9, 0.98), eps=1e-8 and the same 10-step warm-up. Float32 model and float64 log-softmax; primary metrics use 114 output classes throughout. |
| Budget | Five scales x three seeds = 15 runs, each with 40,000 full-batch steps. Reuse the three alpha=1 replication runs: 12 additional runs, or 24 unique runs including the full 12-run core replication. |
| Measurements | At step 0 and every 100 steps: full train/validation/test accuracy and loss, and global L2 norm over all parameters. The paired initial norms satisfy `norm(alpha, seed, 0) = alpha * norm(1, seed, 0)`. |
| Thresholds | `T_train`: first evaluated step with training accuracy >=99.9%. `T_test`: first with test accuracy >=99%. `D = T_test - T_train`. |
| Missing thresholds | Record unreached thresholds and final accuracies at step 40,000. A run without `T_train` is not fit. Delay is available only when both thresholds are reached. |

The run grid, scaling rule and budget follow [the topic card, pp. 1-3](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf#page=1); numeric seeds, paired initial tensors and the loss-precision choice follow our Task 2 protocol.

## 4. Comparison and interpretation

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
