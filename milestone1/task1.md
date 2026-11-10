# COMP4163 - Milestone 1 / Task 1

*Grokking on Modular Arithmetic - Working Notes*

## 1. Power et al. - claims and evidence

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| A transformer can memorize long before generalizing. For division modulo 97 using 50% of the equations, training accuracy is nearly perfect before 1,000 updates, while validation accuracy approaches that level only near 1,000,000 updates. | Fig. 1 left, p. 1; Section 3.1, p. 2. Appendix A.1.2, p. 7 specifies Adam without weight decay and the extended training budget. | 3 seeds. Appendix A.1.2, p. 7 states three seeds per experiment and dataset size, with a separate exception for Section 3.1.1. |
| Less training data requires substantially more optimization to generalize. The displayed learning-time experiment uses multiplication in S5 and measures steps to 99% validation accuracy. | Fig. 1 center, p. 1; Section 3.1.1, pp. 2-3. The line is the median; markers show individual runs, including runs that miss the threshold within 500,000 updates. | 7 seeds per dataset size. Explicit exception for Section 3.1.1 in Appendix A.1.2, p. 7. |
| Among the tested interventions on multiplication in S5, weight decay gives the largest improvement in data efficiency within 100,000 updates. | Fig. 2 left, p. 3; Section 3.3, pp. 3-4; intervention definitions in Appendix A.1.2, pp. 6-7. The y-axis is best validation accuracy. | 3 seeds per intervention and dataset size, under the general rule in Appendix A.1.2, p. 7. Each panel represents an intervention. |
| Validation loss can fall, rise for a long period, and then fall again after memorization. The division-modulo-97 example rises roughly from 100 to 100,000 updates before its second descent. | Fig. 4 and Appendix A.2, p. 7; Section 3.1, p. 2. Appendix A.2 connects these losses to the accuracy curves in Fig. 1. | 3 seeds under Appendix A.1.2, p. 7. These are the same division runs shown in Fig. 1 left. |
| Generalization depends on the binary operation and available data. Some operations generalize from small fractions, while others fail within the tested budget even with large training fractions. | Fig. 2 right and Section 3.2, p. 3; operation definitions in Appendix A.1.1, p. 6. Plotted performance uses a 100,000-update budget. | 3 seeds per operation and dataset size. Both the Fig. 2 caption and Section 3.2 explicitly state the three-run average. |

Power Figs. 1 left and 4 use modular division. Figs. 1 center and 2 left use multiplication in S5. Their observations supply context for our modular-addition replication, with task differences kept explicit.

## 2. Nanda et al. - generalization and mechanism

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| With one-layer transformers on addition modulo 113, using 30% of all input pairs, training accuracy reaches near 100% early and test accuracy improves much later. Section 3 describes generalization at around 10,000 full-batch epochs. | Fig. 2 and Section 3, p. 3. The plots include individual runs and average curves. Each full-batch epoch is one optimizer step. | 5 random seeds, explicitly stated in the Fig. 2 caption. Timing varies across seeds; around 10,000 is an approximate description. |
| In the data-fraction sweep, grokking occurs at 30-50%. The 10% and 20% settings do not grok within 40,000 epochs, while fractions of 60% or more yield immediate generalization. | Appendix C.2.2, p. 22; Fig. 20 and caption, p. 23. Panels at 40% and above show only the first 5,000 epochs. The 40,000-epoch failure statement comes from the caption. | 1 train/test curve pair shown per fraction. Total seeds per fraction are unspecified; the public sweep file uses a different fraction grid (Section 4). |
| At lower fractions that generalize, test loss takes longer to cross 1e-6, while train-loss crossing times change much less. This is a loss-threshold timing comparison. | Fig. 21 and caption, p. 24; Appendix C.2.2, p. 22. The x-axis covers fractions 0.3 through 0.9. | Seeds per fraction and aggregation are not explicitly reported for this plot. The nearby five-seed caption belongs to Fig. 22, a two-layer experiment. |
| The studied models implement modular addition using a sparse Fourier-based mechanism. Key-frequency ablations damage performance, while retaining only key frequencies can improve it. | Sections 3.1 and 4, pp. 3-8; Fig. 6, p. 7. Other runs are supported by Appendix C.2.1, Figs. 16-17 and Tables 3-4, pp. 18-21. | 1 mainline run in Fig. 6, plus 4 other seeds in Appendix C.2.1, for 5 runs in this same-setup check. Table 4 lists the four additional seeds individually. |
| Training can be separated into memorization, circuit formation and cleanup. Restricted loss declines before the test-loss drop, while excluded loss rises during circuit formation. The accuracy jump occurs during cleanup. | Fig. 7, p. 8; Sections 5.1-5.2, pp. 8-9; Fig. 13, p. 18. Four other runs are examined in Figs. 18-19, pp. 22-23, and Appendix C.2.1. | Three-phase account: 5 runs (1 mainline in Fig. 7 + 4 other seeds in Figs. 18-19), with varying phase timing. Excluded-loss rise: 1 run directly plotted in Fig. 7. Figs. 18-19 show train/test/restricted loss and Gini measures for the other four, without excluded-loss curves. |

Mechanistic interpretation. Nanda et al. interpret cleanup as weight decay removing memorizing components after a generalizing circuit has formed. This is the authors' account supported by the progress measures and ablations. The phase boundaries in Section 5.2 describe the mainline run; the other seeds have different boundaries. [N, pp. 8-9, 21-23]

## 3. Nanda et al. - regularization and evidence limits

| Claim and setting | Supporting evidence | Seeds / runs and basis |
| --- | --- | --- |
| In the displayed one-layer modular-addition run with weight decay removed, the model fits the training data but does not grok within the shown training horizon. Excluded loss does not show the increase associated with circuit formation. | Section 5.3, p. 9; Appendix D.1, p. 26; Fig. 26, p. 28. The caption explicitly identifies a selected run. | 1 seed displayed, identified by the caption. Total runs for this condition are unspecified; the public checkpoint ends at 5,000 steps, earlier than the plotted horizon (Section 4). |
| For the compared positive weight decays, weaker decay delays grokking. Fig. 27 shows later test-loss improvement with lambda = 0.3 than with lambda = 3.0. | Section 5.3, p. 9; Fig. 27 and its caption, p. 28. Appendix D.1, p. 26 contains a conflicting numerical sentence, recorded below. | 3 runs shown per decay (6 across the two settings). Each panel contains 3 individual training-loss curves and 3 individual test-loss curves, plus their respective means, verified from the PDF vector paths. |
| Other regularization can induce grokking. The authors report it for all three seeds at dropout p = 0.2 and p = 0.5, but for none of the tested L1-regularization settings. | Appendix D.1 and Fig. 28, p. 29. Tested dropout probabilities are 0.2, 0.5 and 0.8; L1 strengths are 1, 10 and 100. | 3 random seeds per regularization setting, explicitly stated on p. 29. This statement is attached to the dropout/L1 experiments. |

### Source issues retained for review

**Weight-decay timing conflict.** Appendix D.1, p. 26 associates about 3,000 epochs with lambda = 0.3 and about 20,000 with lambda = 3.0. This conflicts with the direction stated in the same paragraph, Section 5.3, and Fig. 27. The labeled plots show the 0.3 condition improving later. The weight-decay claim above records the qualitative direction supported by those plots and their caption. Exact numerical timings remain unresolved.

**Restricted-loss caption conflict.** The Fig. 18 caption on p. 22 says restricted loss declines before train loss. In the plotted curves, train loss falls early, and restricted loss later precedes the test-loss decline. Fig. 7 and Section 5.2 support this latter reading. The progress-measures claim above follows the plotted curves and the main-text account.

**Scope of the regularization claim.** Section 5.3 discusses the absence of weight decay or another regularizer in this setup. Nanda Fig. 28 shows that dropout can also produce grokking. Power's division experiment in Fig. 1 left uses Adam without weight decay and a much longer budget. Together, these sources support a setting-dependent claim about regularization, with optimizer, task and budget differences stated explicitly. [N, pp. 9, 26-29; P, p. 7]

## 4. Replication target and source audit

### The result our project will reproduce

We will use Nanda's one-layer modular-addition setup to reproduce the delayed train/test transition at 30% training data, comparing with Nanda Fig. 2 and the phenomenon in Power Fig. 1 left. We will also compare training fractions 25%, 30%, 35% and 40%, using Power Fig. 1 center and Nanda Figs. 20-21 as references. The card requires three initialization seeds per fraction and 40,000 full-batch steps per run. The 30% runs are shared, giving 12 unique core runs. These are planned course runs. [C, pp. 1-2]

The course measures the first evaluated step at training accuracy >= 99.9% and test accuracy >= 99%, with delay defined as test-threshold step minus train-threshold step. Nanda Fig. 21 measures crossing loss < 1e-6. Power Fig. 1 center measures steps to 99% validation accuracy. The labels and thresholds must stay explicit when comparing the results. [C, pp. 1-2; P, pp. 1, 3; N, p. 24]

### How counts were checked

Power's full 10-page PDF, including Appendix A, was checked for the general repeat rule and its exception. Nanda's full PDF was searched for seed/run statements, with the relevant figures inspected visually. The targeted count audit covered Section 3, Sections 5.1-5.3, Appendix C.2.1 (pp. 18-22), C.2.2 (pp. 22-26), Tables 5-6 (p. 27), and D.1 (pp. 26, 28-29).

For Nanda Fig. 27, the PDF vector paths confirm three individual train/test curve pairs and their means in each decay panel: 3 displayed runs at lambda = 0.3 and 3 at lambda = 3.0. This count comes directly from Fig. 27; the three-seed statement on p. 29 refers separately to dropout/L1. Numeric seed values and any additional unplotted runs are unspecified. For the progress measures, Fig. 7 directly shows excluded loss for the mainline run; Figs. 18-19 add four runs supporting the three-phase account using train/test/restricted loss and Gini measures. Repeated figures of the same runs are counted once.

For Nanda Figs. 20-21, Fig. 20 shows one train/test curve pair per fraction, and Table 5 lists one analyzed model for each 40-90% fraction. We also checked the authors' public saved runs [R]. The fraction-sweep file contains the grid 25%, 28%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 95%, which differs from the paper's Fig. 20 grid and does not include its 10% and 20% settings. It therefore does not establish the total seeds per fraction or Fig. 21's aggregation rule. For Fig. 26, the caption establishes one displayed seed; the public no-weight-decay checkpoint records 5,000 optimizer steps (epoch index 4,999), shorter than the roughly 40,000-epoch plotted horizon. It does not establish the experiment's total run count.

### Sources used

**[P]** Alethea Power et al. (2022). Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. arXiv:2201.02177v1, 6 January 2022. 10 pages.

[GrokkingGeneralizationBeyond.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/GrokkingGeneralizationBeyond.pdf) | [Versioned arXiv record](https://arxiv.org/abs/2201.02177v1)

**[N]** Neel Nanda et al. (ICLR 2023). Progress Measures for Grokking via Mechanistic Interpretability. arXiv:2301.05217v3, 19 October 2023. 35 pages.

[ProgressMeasuresforGrokkingviaMechanis-.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/ProgressMeasuresforGrokkingviaMechanis-.pdf) | [Versioned arXiv record](https://arxiv.org/abs/2301.05217v3)

**[C]** Course topic card. Task 1 instruction on p. 2; replication targets and definitions on pp. 1-2. 5 pages.

[grokking-card.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf)

**[H]** COMP4163 Course Project handout. Working-notes format and M1 requirements on p. 2; source and AI declarations on p. 5. 5 pages.

[handout.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/handout.pdf)

All four local PDFs used here match the SHA-256 digests of the corresponding assets in the repository's Readings release. The release filenames above identify the exact review copies.

**[R]** Authors' public experiment artifacts, `progress-measures-paper`, commit `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`. Checked the serialized fraction grid and checkpoint metadata in these files:

[mod_addition_frac_train_sweep.pth](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/saved_runs/mod_addition_frac_train_sweep.pth) | [mod_addition_no_wd.pth](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/saved_runs/mod_addition_no_wd.pth)

AI assistance. OpenAI Codex assisted with PDF extraction, evidence organization, source checks, drafting and layout. Claims and run counts are tied to the cited papers, figure contents and public artifacts. The team should verify these notes and be able to explain the evidence before course submission.
