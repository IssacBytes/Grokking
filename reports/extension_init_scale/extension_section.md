# Extension A: Initialization Scale and Grokking Delay

## A.1 Question and pre-registered hypothesis

The replication uses Nanda's one-layer transformer on `(a + b) mod 113` with 30% training data, AdamW learning rate `1e-3`, weight decay `1`, and 40,000 full-batch steps. Extension A asks whether multiplying every randomly initialized parameter tensor by a common scale `alpha` changes the grokking delay.

The alpha grid is `{0.25, 0.5, 1, 2, 4}`. The alpha=1 condition is the three 30% replication runs, so the extension adds 12 new runs and reuses 3 shared baselines. Each matched seed uses the same data split; only the initialization is scaled.

The pre-registered hypothesis, written in Milestone 1 before these runs, was:

- alpha=0.5 leaves the delay approximately unchanged;
- alpha=2 and alpha=4 modestly increase the delay, usually by no more than the baseline seed spread;
- alpha=0.25 may move both thresholds later without reliably reducing delay.

We compare that prediction with two accounts. The initial-norm account (Prince, Section 20.4.4) predicts that a norm that is too large delays generalization, while a norm that is too small slows learning. The cleanup account (Nanda, Sections 5.2-5.3) predicts that weight decay removes memorizing components after a generalizing circuit forms; under strong decay, much of the initial-scale difference may be erased before cleanup. Both accounts predict a monotone direction for alpha>1, so a non-monotone result would not support either simple version.

## A.2 Design and analysis rules

| Item | Setting |
|---|---|
| Task | `(a + b) mod 113`, all 113 x 113 ordered pairs |
| Split | One fixed permutation; 10% validation, 30% training, 60% test |
| Model | One-layer transformer, width 128, 4 heads x 32, MLP 512, no LayerNorm |
| Optimizer | AdamW, lr `1e-3`, weight decay 1, betas (0.9, 0.98) |
| Training | Full batch, 40,000 steps; one step is one epoch |
| Evaluation | Step 0 and every 100 steps on all train/val/test pairs |
| Thresholds | First train accuracy >= 99.9%; first test accuracy >= 99% |
| Delay | `D = T_test - T_train` |
| Missing thresholds | Reported as not reached; never replaced by 0 or 40,000 |
| Primary classes | 114 (including `=`); 113-class thresholds recorded as a check |
| Initialization | All random tensors multiplied by alpha; zero biases stay zero |
| Norm | Global L2 norm of all trainable parameters at every evaluation |

Two accounting rules matter for the tables. `n_complete` counts runs that reach both thresholds; mean and median delay use only those runs. `n_paired` counts matched seeds with a delay in both the alpha run and the alpha=1 baseline. The train and test threshold changes use their own pair counts, which can differ from `n_paired`: a run can have a train threshold but no test threshold.

The full per-run record is in [per_run.csv](per_run.csv); the report-ready tables are in [tables.md](tables.md). The data checks are in [data_checks.md](data_checks.md).

## A.3 Results

### A.3.1 Baseline and per-run thresholds

The three alpha=1 baselines reach the test threshold at 9,400, 5,900 and 8,100 steps; their delays are 9,200, 5,700 and 7,900. The baseline mean delay is 7,600, the median is 7,900, and the seed spread is 3,500 steps. This spread is the yardstick for the extension effects.

| alpha | Seed | T_train | T_test | Delay | Final train | Final test |
|---|---|---|---|---|---|---|
| 0.25 | 0 | not reached | not reached | not reached | 0.7755 | 0.4076 |
| 0.25 | 1 | 5,500 | 14,400 | 8,900 | 1.0000 | 0.9997 |
| 0.25 | 2 | 30,800 | not reached | not reached | 0.9990 | 0.8670 |
| 0.5 | 0 | 400 | 14,000 | 13,600 | 1.0000 | 0.9993 |
| 0.5 | 1 | 300 | 6,700 | 6,400 | 1.0000 | 1.0000 |
| 0.5 | 2 | 400 | 23,800 | 23,400 | 1.0000 | 1.0000 |
| 1 | 0 | 200 | 9,400 | 9,200 | 1.0000 | 1.0000 |
| 1 | 1 | 200 | 5,900 | 5,700 | 1.0000 | 1.0000 |
| 1 | 2 | 200 | 8,100 | 7,900 | 1.0000 | 1.0000 |
| 2 | 0 | 400 | 3,500 | 3,100 | 1.0000 | 1.0000 |
| 2 | 1 | 400 | 3,400 | 3,000 | 1.0000 | 1.0000 |
| 2 | 2 | 300 | 4,500 | 4,200 | 1.0000 | 1.0000 |
| 4 | 0 | 900 | 7,700 | 6,800 | 1.0000 | 1.0000 |
| 4 | 1 | 900 | 7,600 | 6,700 | 1.0000 | 1.0000 |
| 4 | 2 | 900 | 7,700 | 6,800 | 1.0000 | 1.0000 |

Two runs are censored. At alpha=0.25, seed 0 never reaches the train threshold (final train accuracy 77.6%, final test accuracy 40.8%). Seed 2 reaches the train threshold at 30,800 steps but not the test threshold by 40,000 (final test accuracy 86.7%). They are listed in [censored.csv](censored.csv) and are excluded from delay means, not imputed. All alpha>1 runs reached both thresholds.

### A.3.2 Paired comparison

| alpha | n_complete | Mean delay | Median delay | Delay range | n_paired | Median delta delay | n_paired train | Median delta train | n_paired test | Median delta test | Initial norm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 1 | 8,900 | 8,900 | — | 1 | +3,200 | 2 | +17,950 | 1 | +8,500 | 0.2500 |
| 0.5 | 3 | 14,466.7 | 13,600 | 17,000 | 3 | +4,400 | 3 | +200 | 3 | +4,600 | 0.5000 |
| 1 | 3 | 7,600 | 7,900 | 3,500 | 3 | 0 | 3 | 0 | 3 | 0 | 1.0000 |
| 2 | 3 | 3,433.3 | 3,100 | 1,200 | 3 | -3,700 | 3 | +200 | 3 | -3,600 | 2.0000 |
| 4 | 3 | 6,766.7 | 6,800 | 100 | 3 | -1,100 | 3 | +700 | 3 | -400 | 4.0000 |

The per-seed paired changes are in [paired_changes.csv](paired_changes.csv). The main pattern is:

- **alpha=0.5**: all three pairs have a longer delay, with changes +4,400, +700 and +15,500 (median +4,400). Two of the three exceed the 3,500-step baseline spread. The train threshold moves only +100 to +200; the test threshold moves +800 to +15,700.
- **alpha=2**: all three pairs have a shorter delay, with changes -6,100, -2,700 and -3,700 (median -3,700). Two of the three exceed the baseline spread in magnitude. The train threshold is slightly later (+100 to +200), but the test threshold is earlier by -2,500 to -5,900.
- **alpha=4**: the paired changes are -2,400, +1,000 and -1,100 (median -1,100); all three are within the baseline spread. The train threshold is consistently later by +700, while the test threshold moves -1,700, +1,700 and -400.
- **alpha=0.25**: only seed 1 gives a complete delay, +3,200 within the baseline spread. Seed 2 contributes a train-only pair (+30,600) but no test pair. Seed 0 contributes no pair. This condition cannot be summarized as "no effect"; its main outcome is censoring.

Figure 3 shows the threshold steps (panels A-B), the paired delay changes with the baseline-spread band (panel C), and the weight-norm trajectories (panel D):

[Figure 3, PDF](../figures/03_initialization_scale.pdf) · [PNG](../figures/03_initialization_scale.png)

### A.3.3 Weight norm

The scaling is exact: for every seed, the step-0 norm ratio `norm(alpha, seed, 0) / norm(1, seed, 0)` equals alpha to six decimal places. The baseline initial norms are 42.23, 42.27 and 42.18; the extension initial norms are their alpha multiples.

| alpha | Initial norm (mean) | Norm at 1k (mean) | Norm at 10k (mean) | Final norm (mean) |
|---|---|---|---|---|
| 0.25 | 10.6 | 35.1 | 39.7 | 40.7 |
| 0.5 | 21.1 | 57.1 | 40.8 | 30.4 |
| 1 | 42.2 | 60.0 | 33.0 | 30.2 |
| 2 | 84.5 | 65.2 | 29.9 | 29.5 |
| 4 | 168.9 | 76.2 | 32.8 | 31.1 |

The complete norm series at every 100-step evaluation is stored in each run's `metrics.csv`; Figure 3D plots all 15 trajectories. Most completed runs are near 29-32 by the end of training, though some converge later: alpha=0.5 seed 2 is still at 44.1 at 20,000 steps, and the completed alpha=0.25 seed 1 ends at 36.2. The two censored alpha=0.25 runs remain higher at the end (48.5 for seed 0 and 37.5 for seed 2).

The norm at the threshold crossings is also informative. At the train threshold, the norm is higher for larger alpha: about 53-56 at alpha=0.5, 60 at alpha=1, 72-75 at alpha=2, and 78-79 at alpha=4. At the test threshold, by contrast, the norm is similar across conditions, roughly 35-43. Panel D of Figure 3 and the [per_run.csv](per_run.csv) snapshots show the same pattern. This is descriptive, not causal: the model reaches generalization at a similar norm range even though its initial scale and its memorization-time norm differ substantially.

The decay-only time scale is also relevant. With lr `1e-3` and weight decay `1`, the multiplicative decay factor is about `0.999` per step, so the excess initial scale decays by a factor of `e` every 1,000 steps. A factor of 2 in the initial norm should fade in about 693 steps, and a factor of 4 in about 1,386 steps. The observed norm trajectories are broadly consistent with that transient, but the delay differences persist well after the initial scale has been erased.

## A.4 Interpretation

### A.4.1 Prediction versus observation

| Account | Prediction | Observation | Verdict |
|---|---|---|---|
| Initial-norm (Prince) | alpha=0.5 unchanged or shorter; alpha=2/4 longer | alpha=0.5: 3/3 longer, median +4,400; alpha=2: 3/3 shorter, median -3,700; alpha=4: median -1,100 within the 3,500 spread | Not supported |
| Cleanup (Nanda) | alpha=0.5 approximately unchanged; alpha=2/4 modestly longer, usually within the seed spread | alpha=0.5: 3/3 longer, 2/3 beyond the spread; alpha=2: 3/3 shorter, 2/3 beyond the spread; alpha=4: within the spread | Not supported for alpha=0.5 and alpha=2; alpha=4 is compatible with "no reliable change" |
| Null for alpha<=1 | Delay unchanged because the norm grows during memorization | alpha=0.5: 3/3 longer; alpha=0.25: one complete pair +3,200 within the spread, two censored | Not supported for alpha=0.5; inconclusive for alpha=0.25 |

The pre-registered hypothesis was therefore largely not supported. The effect is not a simple monotone function of the initial norm. The clearest patterns are sign-consistent rather than magnitude-consistent: alpha=0.5 is longer in all three pairs, and alpha=2 is shorter in all three pairs, but the per-seed magnitudes vary substantially, especially at alpha=0.5 (+700 to +15,500). The matched-seed design is what makes these reversals visible despite the large natural variation between seeds; the result is a substantive finding rather than a failed replication.

### A.4.2 What drives the delay changes

The delay is a difference of two thresholds, and the two thresholds respond differently:

- The train threshold is similar for alpha=0.5, 1 and 2 (median 200-400); it is later at alpha=4 (900) and much later at alpha=0.25 (5,500 and 30,800, with one run never reaching it).
- The test threshold moves much more: median 14,000 at alpha=0.5, 8,100 at alpha=1, 3,500 at alpha=2, and 7,700 at alpha=4.
- Consequently, alpha=2 shortens the delay mainly by moving the test threshold earlier, not by making memorization faster. Alpha=0.5 lengthens the delay mainly by moving the test threshold later, not by slowing memorization much.

This decomposition is more informative than the delay alone. It also means that a claim such as "alpha=2 generalizes faster" should be stated carefully: the model's train threshold is slightly later, but the gap between memorization and generalization is smaller.

### A.4.3 Mechanism

The runs do not identify a mechanism. The norm trajectories show that the initial-scale difference is largely erased by 10,000-20,000 steps, while the delay differences remain. A simple "final norm controls delay" story is therefore insufficient. A more plausible family of explanations is that the initial scale changes the early optimization transient: attention scores and softmax sharpness, MLP activation magnitudes, and the effective strength of weight decay all depend on the scale, and these can change how quickly the generalizing circuit becomes dominant. The observation that the norm at the test threshold is similar across conditions, while the norm at the train threshold scales with alpha, is consistent with this family, but it does not isolate a mechanism.

We did not compute restricted loss, excluded loss, Fourier components or Gini coefficients. We therefore cannot say whether alpha changes the timing of circuit formation, the cleanup rate, or both. Those are hypotheses for follow-up work, not conclusions of this extension.

## A.5 What this shows and does not show

**Shows:**

- The matched-seed scaling was implemented exactly: the initial norm ratio equals alpha for all 12 extension runs.
- In this setup, alpha=0.5 lengthens the delay in all three pairs, alpha=2 shortens it in all three, alpha=4 is within the baseline seed spread, and alpha=0.25 often prevents or delays generalization within 40,000 steps.
- The test threshold moves much more than the train threshold; the effect is not simply faster or slower memorization.
- The initial norm difference is largely erased during training, but the delay difference remains, so the final norm alone does not explain the result.

**Does not show:**

- A mechanism, or which of Prince's or Nanda's accounts is correct.
- Generality to other primes, training fractions, depths, optimizers or budgets.
- What happens beyond 40,000 steps, especially for the censored alpha=0.25 runs.
- Which parameter group (embeddings, attention, MLP, unembedding) drives the effect; all tensors were scaled together.
- A causal effect of the initial norm alone, independent of the early optimization dynamics it induces.

## A.6 Limitations

- Only three seeds per condition. The baseline spread is 3,500 steps, and several effects are of comparable size; the results are provisional and do not support confidence intervals.
- alpha=0.25 has one complete delay pair. Its mean/median delay describe one seed, and two runs are censored. Censoring is an outcome, not a nuisance to be imputed.
- Evaluation is every 100 steps, so threshold steps have a resolution of about 100 steps.
- The experiment covers one prime (113), one training fraction (30%), one architecture, one optimizer/weight-decay setting and one 40,000-step budget.
- All random tensors were scaled together. The design cannot separate the roles of token embeddings, positional embeddings, attention, MLP and unembedding.
- The runs were produced on a local RTX 4060 Laptop GPU with PyTorch 2.10.0 and CUDA 12.6; the environment is recorded in each run's `config.json`.
- No mechanistic progress measures were computed, and no independent replication was run. The alpha=0.5 and alpha=2 patterns are hypothesis-generating.

## A.7 Conclusion

Initialization scale does change the grokking delay in this setup, but the relationship is non-monotone and does not follow the pre-registered monotone predictions. The strongest sign-consistent effects are a longer delay at alpha=0.5 (median +4,400 steps, 3/3 pairs positive) and a shorter delay at alpha=2 (median -3,700 steps, 3/3 pairs negative). Alpha=4 is indistinguishable from the baseline at the level of the 3,500-step seed spread, while alpha=0.25 mostly prevents or delays generalization within 40,000 steps and leaves only one complete delay pair.

The effect is carried mainly by the test threshold: train thresholds move little for alpha=0.5-2, whereas test thresholds move by thousands of steps. The initial norm difference is largely erased by 10,000-20,000 steps, yet the delay difference remains, so the result is not explained by the final norm alone. A plausible interpretation is that the initial scale changes the early optimization transient and hence when the generalizing solution becomes dominant, but these runs do not identify the mechanism. More seeds, intermediate alphas, per-parameter scaling, and circuit-level progress measures would be needed to test that interpretation.
