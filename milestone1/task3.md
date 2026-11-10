# COMP4163 - Milestone 1 / Task 3

*Grokking on Modular Arithmetic - Early Stopping on Paper*

## 1. Rule and checkpoint convention

Use a patience of 1,000 training steps. Keep the checkpoint with the lowest validation loss observed so far. Any strictly lower loss updates that checkpoint and resets the patience clock; an equal loss does not. Stop at the first evaluation where 1,000 steps have elapsed since the latest improvement. Check for an improvement before deciding whether patience has expired. [C, p. 3]

For a best-so-far checkpoint at step `b`, if no new minimum occurs during the following 1,000 steps:

```text
stop step = b + 1,000
kept model = checkpoint at b
kept accuracy = held-out accuracy at b
```

These are estimates from the published curves. The original figures do not provide every evaluated loss or enough resolution to resolve tiny improvements. We do not impose the course's later 100-step logging grid on the paper figures. Power's x-axis counts minibatch updates on a logarithmic scale; Nanda's counts full-batch epochs on a linear scale, with one epoch equal to one optimizer step. Patience is added in step units, even on Power's logarithmic axis.

## 2. Readings from the figures

| Curve used | Best checkpoint before stopping | Estimated stop step | Accuracy of the kept checkpoint |
| --- | --- | --- | --- |
| Power Fig. 4, p. 7: the prominent dark-green validation-loss curve for division modulo 97 at 50% training data. | About `10^2` minibatch steps, in the shallow early minimum before validation loss starts rising. | About **1,100 minibatch steps**: `100 + 1,000`. | Roughly **1-2% held-out accuracy**, read near step 100 from the green curve in Fig. 1 left, p. 1. Power calls this split validation; it is the available held-out accuracy for this exercise. |
| Nanda Fig. 2 right, p. 3: the thin pale-red test-loss curve with the earliest large fall, reaching approximately `1e-6` around 5,000 steps. Treat this curve's test loss as validation loss, as the card instructs. | Approximately **step 0**, at the initial low point before the loss rises. | About **1,000 full-batch steps**: `0 + 1,000`. | Approximately **0-1% test accuracy**, from the initial red-curve cluster in Fig. 2 left. The selected curve's exact initial accuracy is not separable at this resolution. |

The Nanda selection is an individual faint curve, not the bold average. Its numeric seed is not labeled in the PDF, so it is identified by its visible trajectory rather than assigned a seed number. All individual accuracy curves begin near zero; this supports the coarse kept-accuracy reading without guessing a cross-panel seed identity. The later 5,000-step loss crossing identifies the selected curve; it is not a stopping time.

### Power: why the rule stops before the second descent

1. Validation loss initially decreases and reaches a shallow low region around the `10^2` tick. The Fig. 4 caption describes the subsequent increase from about `10^2` to `10^5` steps. [P, p. 7]
2. During the next 1,000 minibatch updates, the validation curve rises above that early best. The red training-loss curve improving does not reset validation-loss patience.
3. The rule therefore triggers near `1.1 x 10^3` updates and restores the checkpoint around `10^2`, rather than the model at the trigger or at the eventual late minimum.
4. Appendix A.2 explicitly links Fig. 4's losses to Fig. 1's accuracy curves. Reading Fig. 1 left at the retained early checkpoint gives roughly 1-2% held-out accuracy. The much later rise toward 100% occurs only after training that this rule would already have stopped. [P, pp. 1, 7]

The early minimum is nearly flat in a small raster figure. A reasonable coarse reading band is about 50-200 updates for the retained checkpoint, hence about 1,050-1,200 for the stop. This is a visual uncertainty range, not a statistical confidence interval. Accuracy remains in the low single digits over that region; reporting an exact percentage or integer checkpoint would require the original logs. Chance accuracy `1/97`, about 1.03%, is a reference value, not a substitute for the plotted accuracy.

### Nanda: why a later decrease does not rescue the run

1. At the start, the selected pale-red test-loss trace rises above its initial value. At approximately 1,000 steps, it is still above that initial best. [N, Fig. 2 right, p. 3]
2. Thus the first patience window expires around step 1,000, keeping the initial checkpoint. A later decrease from the elevated loss does not reset the clock unless it beats the historical minimum; in this case the rule has already stopped.
3. The corresponding kept-accuracy reading is at the beginning of Fig. 2 left, where the individual test-accuracy traces are near zero. It is not the higher accuracy around the trigger, and not the near-perfect accuracy after the later transition.

The first few hundred steps occupy only a few pixels in the published figure, and the five traces overlap near the origin. We therefore report the best checkpoint as approximately zero and the stop to the nearest few hundred steps around 1,000, rather than claiming an exact initial logged minimum. The approximate 0-1% initial accuracy is a plot reading; chance accuracy `1/113`, about 0.885%, is only a reference. The figure does not justify a precise per-seed initial percentage.

## 3. Interpretation and later replication

For both selected trajectories, this loss-based rule would retain an early model with very low held-out accuracy and miss the later grokking transition. Power's retained checkpoint follows a small initial loss improvement; Nanda's is near initialization because its early test loss rises. This is a conclusion about these plotted trajectories and this patience rule, not a claim that every seed or every early-stopping configuration behaves identically.

Power does not show a separate third test split for this experiment. We report its published validation accuracy as the held-out proxy requested by the exercise, rather than inventing a separate test result. For Nanda, using test loss to select a checkpoint is specifically the card's paper exercise. Our own runs will use the separate validation split for checkpoint selection. [P, Appendix A.1.1, p. 6; C, pp. 1-3]

At the end of the project, apply the same patience rule retrospectively to each of our three 30% runs, using the full recorded validation-loss trajectory. Evaluate at step 0 and every 100 steps, count every strict loss decrease as an improvement, and restore the best-validation checkpoint when patience expires. Report the best step, trigger step and test accuracy of that retained checkpoint for each seed. Use the primary metric convention consistently; any separately recorded 113-class notebook comparison remains labeled separately. Keep training the core runs for the full 40,000-step budget so that their later grokking behavior remains available for comparison. [C, pp. 1-3]

No training runs or synthetic curve values were used for this task. The estimates above come from inspecting the original PDF pages and their embedded plot images.

## 4. Sources

**[P]** Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv:2201.02177v1, 10 pages. Fig. 4 and Appendix A.2, p. 7, provide the loss curve and its link to Fig. 1 left, p. 1. Appendix A.1.1, p. 6, defines the train/validation split; Appendix A.1.2, pp. 6-7, establishes minibatch-update units.

[GrokkingGeneralizationBeyond.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/GrokkingGeneralizationBeyond.pdf)

**[N]** Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability*, ICLR 2023, arXiv:2301.05217v3, 35 pages. Fig. 2, p. 3: right panel for the selected individual test-loss trajectory; left panel for the initial test accuracy. Section 3 on the same page establishes full-batch training.

[ProgressMeasuresforGrokkingviaMechanis-.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/ProgressMeasuresforGrokkingviaMechanis-.pdf)

**[C]** Grokking topic card, 5 pages. Task 3, p. 3, specifies patience 1,000, the two paper curves, the temporary use of Nanda's test loss as validation, and the later exercise on our own runs. Pages 1-2 specify the separate validation split, evaluation cadence and training budget.

[grokking-card.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf)

AI assistance: OpenAI Codex assisted with PDF inspection, rule application and drafting. The step and accuracy estimates are visual readings with the limitations stated above; the team should verify them against the cited figures before submission.
