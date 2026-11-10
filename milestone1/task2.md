# COMP4163 - Milestone 1 / Task 2

*Grokking on Modular Arithmetic - Recipes and Comparison*

## 1. Nanda's mainline recipe

| Component | Recipe | Evidence |
| --- | --- | --- |
| Task | Predict `(a + b) mod 113` for all ordered pairs with `0 <= a,b < 113`: 12,769 examples. | [N] Section 3, p. 3. |
| Tokens and target | Input is `a b =`, length 3. Integer tokens represent residues; token 113 is `=`. Read the answer at the final position. The code has 114 input and output vocabulary entries, with labels in 0-112. | [N] Section 3, p. 3; [CODE] `Config`, `full_loss`; [NB] cells 24, 26, 34. |
| Data split | Paper: 30% training, all remaining pairs for test, with no separate validation set. Code shuffles the complete pair list with Python `random.seed(seed)` and takes `int(frac_train * 12769)` examples: 3,830 train and 8,939 test at 30%. | [N] Section 3, p. 3; [CODE] lines 437-444. |
| Transformer | One layer; residual width 128; 4 attention heads of width 32; MLP hidden width 512 and ReLU. Learned token and positional embeddings; independent embedding and unembedding matrices. No LayerNorm. | [N] Section 3, p. 3. |
| Attention and residuals | Causal attention including the current position; scores divided by `sqrt(32)` before softmax. Add attention output to the residual stream, then add the MLP output. Keep both residual connections. | [CODE] lines 208-234, 263-280; [NB] cell 24. The paper's later ablation of the MLP skip is an analysis, not the training architecture. |
| Biases and dropout | MLP input/output biases are trainable and initialized to zero. Attention projections and unembedding have no biases. No dropout in the mainline implementation. | [CODE] lines 158-260; [NB] cell 24. These details are not specified in Section 3. |
| Objective | Mean cross-entropy at the final input position only, with all 114 logits, including `=` as a possible but never correct answer. The public `Trainer -> full_loss -> helpers.cross_entropy_high_precision` path uses float32 log-softmax. Notebook cell 26 uses float64. Our float64 loss is a team implementation choice; the historical mainline training precision is unconfirmed. | [CODE] lines 447-452, 497-509; [HELP] lines 105-114; [NB] cell 26. |
| Optimizer | AdamW, learning rate 0.001, decoupled weight decay 1. The code supplies all model parameters in one group, so embeddings and MLP biases are included. | [N] Section 3, p. 3; [CODE] line 470. |
| Adam details | `betas=(0.9, 0.98)`, from code. The call omits `eps` and `amsgrad`; we will explicitly use `eps=1e-8`, `amsgrad=False`, matching AdamW's documented defaults. | [CODE] line 470; [API]. The paper omits these values. |
| Learning-rate schedule | `LambdaLR(optimizer, lambda step: min(step/10, 1))`: linear warm-up over scheduler indices 0-10, then constant learning rate. The training loop calls `optimizer.step()` before `scheduler.step()`. | [CODE] lines 471, 506-509. Warm-up and betas are recovered from code, not the paper. |
| Batch and budget | Full-batch training, one optimizer step per epoch; 40,000 epochs in the paper. At 30%, the code's split gives a batch of 3,830 examples. No gradient clipping in the published training step. | [N] Section 3, p. 3; [CODE] lines 497-510. |
| Evaluation and repetitions | Evaluate on all held-out pairs. Fig. 2 shows train/test accuracy and loss over 5 random seeds. The notebook's ordinary train/test metrics exclude the `=` logit, using 113 classes for the Fig. 2 comparison. The paper does not specify a universal evaluation cadence or numeric seed list in Section 3. | [N] Fig. 2 and Section 3, p. 3; [NB] cells 53-54, 77. The course's cadence and three-seed requirement are specified below. |

### Initialization recovered from code

Each random matrix entry is sampled independently from a standard normal and divided by the stated denominator. Shapes below use the authors' storage orientation. A reimplementation using `nn.Linear` must transpose where necessary without changing the distribution.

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

Source: [CODE] lines 158-245 and [NB] cell 24. In particular, `W_out` uses `sqrt(128)`, not `sqrt(512)`, and `W_U` uses `sqrt(114)`. We will set these explicitly instead of inheriting PyTorch layer initialization. No additional global scale factor is applied in the baseline.

### Appendix C.2.2

The fraction experiment changes the amount of training data while retaining the one-layer modular-addition setup. Fig. 20 covers 10%-90%: its caption reports grokking at 30%-50%, failure at 10%-20% within 40,000 epochs, and immediate generalization at 60% or more. Fig. 21 measures steps to loss below `1e-6`. These are context for the course's 25%, 30%, 35%, 40% sweep; the course measures accuracy thresholds instead. Appendix C.2.2 also explores two layers and other primes. Those are separate robustness experiments, not changes to our baseline. [N, pp. 22-26]

### Source differences to retain in the final notes

- **Training horizon.** `Config.num_epochs` and [NB] cell 34 default to 50,000; the saved configuration printed in cell 35 also says 50,000. Section 3 says 40,000, and [NB] cell 36 describes analysis at epoch 40,000. We adopt the paper and card's 40,000 optimizer calls, with no early stopping during the core replication.
- **Output classes.** Training `full_loss` keeps all 114 logits. The notebook removes the `=` logit for ordinary train/test losses in cell 53 and accuracies in cell 54; cell 77 plots these cached metrics for the Fig. 2 comparison. The 113-class convention therefore also applies to the ordinary learning curves, not just mechanistic analysis. Our primary course metrics retain 114 classes, with `=` predictions counted as wrong. At the same checkpoints, we will also record separately labeled 113-class loss/accuracy and threshold steps for comparison with the notebook. If `=` has the highest logit and the correct residue is the best remaining class, removing `=` changes an incorrect prediction into a correct one; accuracy and threshold steps can therefore differ. Loss also changes because the softmax denominator changes. The two metric series will not be mixed.
- **Loss precision.** The public training call chain is `Trainer.do_a_training_step -> full_loss -> helpers.cross_entropy_high_precision`; its backward pass uses the float32 cast at [HELP] line 111. [NB] cell 26 instead implements a float64 cast. **Team implementation choice:** use the notebook's float64 log-softmax for our training and evaluation to reduce precision loss at very small cross-entropy. This departs from the public `Trainer` path. Neither the conflicting code nor its comment confirms the precision used to train the historical mainline checkpoints. Appendix D.2 reports that reducing loss precision can induce slingshots, so this choice may affect dynamics and must remain explicit in the comparison. [N, Appendix D.2, pp. 29-30]

The published split function uses `config.seed` to shuffle data. Changing that value changes the split. Our course protocol instead fixes the split once and varies only initialization; we will not reuse a run's initialization seed as the split seed. [CODE, lines 437-444; C, pp. 1-2]

## 2. Power's recipe for Fig. 1 left

| Component | Fig. 1 left recipe | Evidence |
| --- | --- | --- |
| Task and domain | Division modulo 97: target `x * inverse(y) mod 97`, with `0 <= x < 97` and `1 <= y < 97`. There are 97 x 96 = 9,312 ordered examples; zero denominators are excluded. | [P] Appendix A.1.1, p. 6. |
| Input and prediction | Equations are tokenized as `x op y = answer`, with a separate token for each residue. Use the preceding `x op y =` context to predict the answer. Loss and accuracy are evaluated only on the answer part. | [P] Fig. 1 caption, p. 1; Appendices A.1.1-A.1.2, p. 6. |
| Split | Random 50% training and 50% validation: 4,656 examples each. A fraction is chosen randomly for each training run. No third holdout is described. | [P] Fig. 1 caption, p. 1; Appendix A.1.1, p. 6. |
| Model | Decoder-only transformer with causal attention, 2 layers, width 128, 4 attention heads and about 400,000 non-embedding parameters. | [P] Appendix A.1.2, p. 6. |
| Optimizer and decay | Adam with **no weight decay** for Section 3.1, which includes Fig. 1 left. | [P] Appendix A.1.2, p. 7. This overrides the paper's usual AdamW/weight-decay-1 setting. |
| Learning rate, betas and schedule | Learning rate 0.001; betas 0.9 and 0.98; linear warm-up for the first 10 updates; no later annealing. These are the shared settings in Appendix A.1.2, with optimizer and budget overridden for Section 3.1. | [P] Appendix A.1.2, pp. 6-7. |
| Batch | `min(512, half the training-set size)` = 512 examples per update for this figure. | [P] Appendix A.1.2, p. 6; the numeric batch size follows from the 4,656-example training set. |
| Budget | 1,000,000 gradient updates. These are minibatch steps, not full-data epochs. | [P] Appendix A.1.2, p. 7. The general 100,000-update setting does not apply to this figure. |
| Runs and outputs | 3 random seeds. Fig. 1 left shows training/validation accuracy; Fig. 4 shows the corresponding losses. | [P] Appendix A.1.2 and A.2, p. 7. |
| Details left open | Exact initialization, MLP width/activation, normalization placement, biases, embedding tying, positional-embedding implementation, numerical precision, loss implementation, Adam epsilon, gradient clipping, minibatch sampling/last-batch handling, numeric seeds and evaluation cadence are not specified in the cited recipe. Residual dropout 0.1 is listed as a separate intervention, not a Fig. 1 left setting. | [P] Appendix A.1.2, pp. 6-7. We do not infer an exact implementation from the phrase "standard decoder-only transformer." |

Our implementation target is Nanda's setup, as required by the card. We do not invent values for the unspecified Power implementation. The corresponding choices for our actual replication are fixed in Sections 1 and 4. A later exact Power reimplementation would require resolving those additional details first.

## 3. Differences and expected effect on grokking time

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

The shared settings are learning rate 0.001, betas (0.9, 0.98), a 10-update warm-up followed by a constant rate, width 128, 4 heads, causal attention, and answer-position prediction. The Power source does not give enough detail to claim that its MLP, initialization or normalization matches Nanda's.

**Pre-experiment expectation: the addition of strong decoupled weight decay will matter most for the grokking step.** Nanda's proposed cleanup mechanism removes memorizing components after a generalizing circuit has formed. With learning rate 0.001 and decay 1, the decay-only multiplier after warm-up is 0.999 per update, giving an e-fold shrinkage time of about 1,000 updates. That sustained pressure is absent in Power Fig. 1 left. Nanda's no-decay and positive-decay comparisons support a strong role for this factor. [N, Section 5.3, p. 9; Appendix D.1, pp. 26, 28]

This is a prediction about the largest contributor, not an attribution of the entire difference between the two papers. Operation, depth, data fraction and minibatch noise also change. Nanda uses a smaller training fraction, which its fraction experiment associates with slower rather than faster generalization. Full-batch updates see about 7.5 times as many examples as Power's 512-example updates, so a ratio of optimizer steps is not a ratio of data processed or wall time. A matched experiment varying weight decay alone would be needed to isolate its effect. Power's eventual grokking without decay also shows that decay is not universally necessary. [P, pp. 1, 7; N, pp. 22-24]

## 4. Decisions for our course replication

Paper omissions that the authors' code resolves are fixed to the code above; we will not tune them. Where code paths disagree, the selected path is labeled as a team choice. Course requirements override the paper's two-way split and seed count. The remaining operational choices below are for the planned implementation, not claims about the authors' runs.

| Setting | Choice and reason | Basis |
| --- | --- | --- |
| Data and splits | Use the supplied `grokking_data.py`. One permutation of all pairs; first 10% validation, next f% training, remainder test, shared across fractions and runs. At 30%, the proportions are 10/30/60. | [C] pp. 1-2. The generator is not present in this checkout; its integer rounding and API must be checked when supplied. |
| Split and initialization seeds | Fix split seed 0 if the generator exposes it; otherwise retain its supplied fixed split. Use initialization seeds 0, 1, 2, resetting model RNGs independently of split construction. Reuse each initialization seed across fractions. | Team choice of numeric seeds; [C] requires a fixed split and 3 initialization-only seeds. This pairs conditions without selecting favorable seeds. |
| Fractions and run budget | 25%, 30%, 35%, 40%; three seeds each; exactly 40,000 full-batch optimizer calls per run. Share the 30% runs with the grokking curve: 12 unique runs. | [C] pp. 1-2. |
| Model and initialization | Use the one-layer architecture and each initialization distribution in Section 1, including zero MLP biases, learned positions, residuals, no LayerNorm and no dropout. | [N] plus [CODE]; implements the specified baseline without library-default substitutions. |
| Output and loss | Train with 114 logits at `=` and mean CE. Primary course loss/accuracy and threshold reports use 114 classes on all three splits. Also record 113-class loss/accuracy and threshold steps at the same checkpoints, labeled as notebook-comparison metrics. | 114-class objective from [CODE]; 113-class evaluation from [NB] cells 53-54, 77. Using 114 classes for the primary course metrics is a team choice. |
| Optimizer | AdamW on every trainable parameter; lr=0.001, weight_decay=1, betas=(0.9, 0.98), eps=1e-8, amsgrad=False. No clipping or extra regularizer. | [N], [CODE], [API]. Explicit epsilon/AMSGrad choices match documented defaults. |
| Warm-up and step numbering | Preserve `min(k/10, 1)` at scheduler index k and optimizer-then-scheduler order. Step 0 means before any optimizer call; step s means after s calls. With initial scheduler index 0, the first call uses lr=0, the second 0.0001, and the eleventh 0.001; subsequent calls stay at 0.001. | [CODE] plus explicit indexing convention. Verify this short LR trace in the implementation environment before training. |
| Precision and runtime | Float32 model parameters/forward pass, float64 log-softmax for training and both evaluation class sets; no mixed precision. Record the actual Python/PyTorch/CUDA versions, device, configuration and code commit with each run; pin the environment before Milestone 2. | Team choice of [NB] cell 26's float64 loss, departing from the float32 public training helper. Historical mainline training precision is unconfirmed. Runtime recording and avoiding mixed precision are also team choices. |
| Evaluation and checkpoints | At step 0 and every 100 steps through 40,000, evaluate all train/validation/test pairs in `model.eval()` with gradients disabled; resume with `model.train()`. Record accuracy, mean CE and the global L2 norm of all trainable parameters. Save these checkpoints and optimizer/scheduler/RNG state. | Evaluation/norm requirements from [C] p. 2 and [H] p. 5; checkpoint contents are a team choice to support later analysis and resumption. |
| Thresholds and censoring | First evaluated step with train accuracy >=99.9%; first with test accuracy >=99%; delay = test step - train step, always within one class convention. Report each seed. A missing threshold is "not reached" with final accuracies; average delay only over seeds reaching both and report their count. Plot test-threshold step against training fraction in one panel and delay in a second. Show missing values as open markers at 40,000 steps, with the legend identifying them as not reached. | [C] p. 2. The 40,000 marker is a plotting position only; missing thresholds/delays remain missing and do not enter the delay mean. |
| Selection and stopping | Run the full budget without stopping on test or validation loss. Use validation for any future permitted selection. Keep the later early-stopping exercise separate from the recorded full trajectories. | [C] pp. 1-4. Task 3 will handle the paper-based exercise. |

No model has been trained for these notes. The missing course generator and the as-yet-unpinned training environment are implementation dependencies for Milestone 2; neither changes the extracted recipe.

## 5. Sources and code declaration

**[N]** Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability*, ICLR 2023, arXiv:2301.05217v3, 35 pages. Section 3 / Fig. 2: p. 3; Section 5.3: p. 9; Appendix C.2.2 / Figs. 20-21: pp. 22-26; Appendix D.1: pp. 26, 28-29; Appendix D.2 (loss precision and slingshots): pp. 29-30.

[ProgressMeasuresforGrokkingviaMechanis-.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/ProgressMeasuresforGrokkingviaMechanis-.pdf)

**[P]** Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv:2201.02177v1, 10 pages. Fig. 1 left: p. 1; Appendix A.1.1: p. 6; Appendix A.1.2: pp. 6-7, especially the Section 3.1 override on p. 7.

[GrokkingGeneralizationBeyond.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/GrokkingGeneralizationBeyond.pdf)

**[C]** Grokking topic card, 5 pages. Task 2: pp. 2-3; replication protocol: pp. 1-2; implementation pitfalls: p. 4.

[grokking-card.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/grokking-card.pdf)

**[H]** COMP4163 project handout, 5 pages. Recipe and open choices: p. 2; code/citation and AI declarations: p. 5.

[handout.pdf](https://github.com/IssacBytes/Grokking/releases/download/Readings/handout.pdf)

All author-code references below are pinned to commit `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1` of `mechanistic-interpretability-grokking/progress-measures-paper`. Notebook cell numbers are zero-based indices in its JSON `cells` array.

- **[CODE]** [transformers.py](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py): [configuration, lines 27-63](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L27-L63); [initialization and architecture, lines 158-312](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L158-L312); [data/loss/optimizer/schedule, lines 437-509](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/transformers.py#L437-L509).
- **[NB]** [Grokking_Analysis.ipynb](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/Grokking_Analysis.ipynb): cell 24 architecture; cell 26 loss; cell 34 setup/split; cells 35-36 saved configuration and analysis horizon; cell 43 exclusion of the `=` logit for analysis; cells 53-54 ordinary 113-class train/test losses and accuracies; cell 77 plots of these metrics for the Fig. 2 comparison.
- **[HELP]** [helpers.py, lines 105-114](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1/helpers.py#L105-L114): cross-entropy helper; its float32 implementation conflicts with its float64 comment and the notebook implementation.
- **[API]** [PyTorch AdamW documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) and [LambdaLR documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LambdaLR.html), consulted for API semantics/defaults, not as evidence of the authors' historical runtime version.

Code use: we consulted the authors' model definitions, initialization, split function, loss, optimizer, schedule and analysis notebook to recover omitted details. The course model will be implemented by the team from PyTorch layers. AI assistance: OpenAI Codex assisted with source extraction, code inspection, comparison and drafting. The team should verify and be able to explain these notes before course submission.
