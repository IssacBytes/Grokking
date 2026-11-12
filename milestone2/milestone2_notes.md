# Milestone 2: First run

Group 15

## Training run and paper comparison

We trained our one-layer transformer on `(a + b) mod 113` using the supplied generator, 30% training data, initialization seed 0, and 40,000 full-batch steps. The fixed split contains 3,831 training, 1,277 validation, and 7,661 test pairs. We evaluated all three sets at step 0 and every 100 steps, using 114-class accuracy and cross-entropy.

| Measurement | Our run | Nanda et al. (2023), Figure 2 / Section 3 |
|---|---|---|
| First evaluated train accuracy >=99.9% | Step 200 | Exact threshold step not reported |
| First evaluated test accuracy >=99% | Step 9,400 | Generalization around 10,000 steps (approximate, not this exact threshold) |
| Delay between the two thresholds | 9,200 steps | Matching numerical delay not reported |
| Final train / test accuracy | 100.0% / 100.0% | Both approach 100% |

Our split reserves 10% for validation, unlike the paper's 30% train / 70% test split. Our metrics retain the `=` output class; the paper's plotting notebook excludes it. This run's threshold steps are unchanged when that class is excluded.

## Accuracy curves

Top: Nanda's Figure 2, five seeds. Bottom: our training and test accuracy, seed 0.

![Paper Figure 2 and our training/test accuracy curves](./assets/paper_vs_ours_stacked.png)


## Next run

Next we will run seeds 1 and 2 at 30% training data for 40,000 steps to measure variation in grokking delay.
