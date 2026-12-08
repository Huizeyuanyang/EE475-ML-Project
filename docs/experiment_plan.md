# EE 475 Experiment Plan (v2): Query by Humming on MIR-QBSH

**Team:** Huiyuan Zhao, Yuming Zhang, Taiyu Jin, Minjae Choi  ·  **Revised:** November 20, 2026 (v1 sent November 10)

> **What changed since v1**
>
> - A systematic comparison of **6 feature representations × 4 matching strategies** under one protocol (Section 5.1).
> - Every experiment now states a **hypothesis, its exact settings, and the figure or table it produces**. The noise levels are fixed.
> - **Clearer model selection:** hyperparameters are chosen by grouped K-fold CV inside the training years. The validation year is used to compare settings, and the test years are scored once. Results are reported with uncertainty.
> - **New sections:** current progress with a first baseline result (Section 7), and a timeline (Section 8).

## 1. Problem Statement

Given an 8-second hum, the system ranks the 48 songs by how likely each one is the song being hummed. Retrieval is treated as 48-class classification: every model outputs one score per song, and sorting the scores gives the ranking.

The goal is also to find out which design choices matter most for retrieval accuracy:

- key normalization,
- query length,
- feature representation (hand-designed vs. learned),
- robustness to inaccurate humming.

## 2. Data and Protocol

- **Data:** MIR-QBSH corpus, 4,431 queries of 48 songs. Each query is a hand-labelled pitch contour in semitones: 250 frames at 31.25 frames per second, which is 8 seconds.
    - Unvoiced frames (about 27%) are treated as missing values.
    - Every query starts at the beginning of its song.
- **Class imbalance:** songs 1–10 have 11–19 queries each, while most other songs have 50–170.
- **Split by recording year.** Person IDs restart every year and each year is a separate recording session, so no singer appears in two splits. All 48 songs appear in the training years.

| Split | Years | Queries |
|---|---|---|
| Train | 2003, 2004a, 2004b, 2005, 2006a, 2006b | 2,749 |
| Validation | 2007 | 454 |
| Test | 2008, 2009 | 1,228 |

- **Protocol (three levels):**
    1. **Hyperparameters** are chosen by 5-fold cross-validation inside the training years, with folds grouped by singer (Sec. 11.10). This covers the L2 strength λ, the learning rate, the MLP width and the number of PCA components.
    2. **Settings are compared** on the validation year.
    3. **The test years are scored once**, at the end, with all settings fixed beforehand.

    Every fitted step (scaler, PCA, K-means, model) is fit on training data only.

## 3. System Pipeline and Demo

`pitch contour → key normalization → missing-value imputation → features → (optional PCA) → classifier → 48 scores → ranking`

- **Shared interfaces:**
    - Every feature step has `fit` / `transform`.
    - Every classifier has `fit` / `predict_scores`, which returns an n × 48 array.

    Any representation can therefore be paired with any matching strategy. This is what makes the comparison grid in Section 5.1 possible.

- **Demo:** pitch is extracted from a newly recorded hum (.wav) with pYIN and converted to the corpus format: semitones, 31.25 frames per second, missing unvoiced frames, 250 frames. The trained model then lists the top-10 songs.
- **Known limitation:** the demo uses automatically extracted pitch, while the corpus labels were made by hand. Demo accuracy is therefore expected to be lower than the experimental results.

## 4. Algorithms

| Component | Method | Textbook | Status |
|---|---|---|---|
| Similarity baseline | **Nearest query:** Euclidean distance between the key-normalized contour and every training query. A song's score is minus the distance to its closest training query. No learning. | — | Done |
| Reference | Nearest centroid on raw pitch, with no key normalization | — | Done |
| Linear model | Softmax (multinomial logistic) regression with categorical cross entropy and L2 regularization, trained by gradient descent and mini-batch gradient descent | 3.5, 7.5, 7.8 | To do |
| Nonlinear model | Multilayer perceptron with batch normalization and early stopping. Its last hidden layer gives the learned features. | Ch. 13 (13.6, 13.7) | To do |
| Feature engineering | Key normalization (5 methods); missing-value imputation; 23 contour statistics with degree-2 polynomial expansion; standard normalization | 9.3, 9.4, 10.5 | Done |
| Histogram features | Pitch histogram and pitch-interval histogram (the interval histogram is key-invariant by construction) | 9.2 | To do |
| Dimensionality reduction and clustering | PCA; K-means | 8.3, 8.5 | To do |
| Model selection | K-fold cross-validation grouped by singer | 11.10 | To do |
| Pitch extraction (demo only) | pYIN | — | To do |

## 5. Experiments

### 5.1 Main comparison: feature representations × matching strategies

Every combination below is run under the protocol in Section 2. Each cell reports Top-1, Top-5 and MRR on the validation year, and the best cells are scored once on the test years. The grid shows whether the learned models beat the similarity baseline, and on which features.

| Representation | Dim. | Nearest centroid | Nearest query (baseline) | Softmax regression | MLP |
|---|---|---|---|---|---|
| R1 Raw pitch (no key normalization, unvoiced = 0) | 250 | ✓ | ✓ | ✓ | ✓ |
| R2 Key-normalized contour (median, imputed, standardized) | 250 | ✓ | ✓ | ✓ | ✓ |
| R3 Contour statistics + degree-2 polynomial features | 299 | ✓ | ✓ | ✓ | ✓ |
| R4 R3 + pitch and interval histograms | 349 | ✓ | ✓ | ✓ | ✓ |
| R5 PCA of R2 (components chosen by CV) | *k* | ✓ | ✓ | ✓ | ✓ |
| R6 Learned: MLP embedding (last hidden layer, trained on R2) | 128 | ✓ | ✓ | ✓ | same as R2 + MLP |

**Expected result:** key normalization (R1 → R2) helps every matching strategy. The learned models beat nearest query on R3 and R4, while nearest query stays competitive on R2.

### 5.2 Factor experiments

The defaults are median key normalization, features R4 and softmax regression. Each experiment changes one factor and keeps the others at their defaults.

| Experiment | Question | Settings | Hypothesis | Output |
|---|---|---|---|---|
| **A. Key normalization** | Does removing the singer's key help? Which method is best? | Method: none, mean, median, mode, first note. Representation: R2 or R4. After training, test queries are transposed by 0, +2, +4 and +6 semitones. | Any normalization beats "none". "None" drops sharply under transposition, while normalized pipelines are unchanged. Median and mode beat first note, which depends on a single frame. | Top-1 by method; Top-1 vs. transposition |
| **B. Query length** | How much of a song must be hummed? Do the linear and nonlinear models degrade differently? | First L = 1, 2, …, 8 s. Matched protocol: train and test on L seconds. Full-train protocol: train on 8 s, test on L seconds (uses R4, which works for any length). Models: nearest centroid, softmax (full-batch and mini-batch, batch size 64), MLP. | Accuracy rises steeply up to about 3–4 s, then levels off. The full-train protocol is worse at short lengths. Mini-batch reaches the same cost in fewer passes. | Top-1 vs. L, one line per model and protocol; cost vs. iteration, full-batch vs. mini-batch |
| **C. Dimensionality reduction and clustering** | How many dimensions do the features need? Do queries cluster by song without labels? | PCA on R2 and R4 with 2, 5, 10, 20, 50 or 100 components, chosen by grouped 5-fold CV. K-means with k = 48, scored by cluster purity against a random-assignment baseline. Optional: K-means distances as features. | 20–50 components keep almost all of the accuracy. Purity is well above the random baseline but far from 1, because the songs overlap. | Explained-variance curve; CV Top-1 vs. components; 2-D PCA plot colored by song; purity table |
| **D. Hand-designed vs. learned features** | Do features learned by an MLP beat hand-designed ones? | R4 + MLP vs. R2 + MLP (hidden layers 256 and 128). MLP embedding (R6) fed to softmax regression. Ablations: batch normalization off, early stopping off. | With only 2,749 training queries, hand-designed features match or beat the learned features, and the learned embedding is close to linearly separable. Turning off early stopping causes overfitting. | Bar chart of Top-1 per setting; 2-D PCA plot of the embeddings |
| **E. Noise robustness** | How much does accuracy drop on inaccurate humming? | Train on clean queries, then corrupt the scored queries one kind at a time. Pitch jitter (Gaussian, std 0, 0.25, 0.5, 1 or 2 semitones). Dropped voiced frames (fraction 0, 0.1, 0.2 or 0.4). Tempo change (rate 0.7, 0.8, 0.9, 1.0, 1.1 or 1.25). Models: nearest query (R2), softmax (R4), MLP (R4). Each noisy setting is averaged over 3 random seeds. | Histogram and statistics features are robust to dropped frames and small tempo changes. Frame-by-frame contour matching suffers most from tempo changes. Jitter of 1 semitone or more hurts every model. | Top-1 vs. noise strength, one panel per noise kind |
| **F. Confusion analysis** | Which songs are confused, and why? | Best setting of nearest query, softmax and MLP: 48 × 48 confusion matrix, the 10 most confused song pairs (with titles), and per-song accuracy vs. number of training queries. | Errors cluster in songs with similar openings and in songs 1–10, which have few training queries. | Table of confused pairs with explanations from the MIDI files; plot of per-song accuracy |

## 6. Evaluation Metrics and Analysis

- **Metrics:** Top-1, Top-5 and Top-10 accuracy, and mean reciprocal rank (MRR), following the MIREX QBSH task.
    - Per-song accuracy is also reported, because the classes are imbalanced.
    - Chance level: Top-1 = 2.1%, Top-5 = 10.4%, MRR = 0.093.
- **Uncertainty:**
    - Cross-validation results are reported as the mean ± standard deviation over the 5 folds.
    - Final test results get a 95% bootstrap confidence interval (1,000 resamples of the test queries).
    - With 454 validation queries, the standard error of Top-1 is up to about 2.3 points. A difference of less than about 5 points between two settings is therefore called inconclusive unless cross-validation agrees.
- **Analysis:** each experiment produces its plot and a results CSV in one shared format, so the results can be merged into a single results table for the report.

## 7. Progress (as of November 20)

- **Shared codebase on GitHub:**
    - common interfaces for data, feature steps and classifiers;
    - a `Pipeline` that fits every step on training data only;
    - the year split, metrics and CSV result files;
    - unit tests for every module.

    All six experiment scripts already run end to end with placeholder models. They switch to the real models as each module is completed.

- **Done:**
    - data loading and the year split;
    - key normalization (5 methods);
    - missing-value imputation (4 methods);
    - 23 contour statistics with polynomial expansion;
    - standard normalization;
    - all metrics;
    - the nearest-centroid and nearest-query baselines.
- **First result:** raw pitch + nearest centroid, with no key normalization. Every experiment must beat this reference.

| Split | Top-1 | Top-10 | MRR |
|---|---|---|---|
| Validation (2007) | 15.6% | 60.8% | 0.297 |
| Test (2008–2009) | 14.3% | 60.3% | 0.279 |
| Chance | 2.1% | 20.8% | 0.093 |

- **Remaining:**
    - softmax regression and optimizers (B);
    - histograms, grouped K-fold CV, PCA and K-means (C);
    - MLP and noise functions (D);
    - pYIN demo (B).

## 8. Timeline

| Week | Milestone |
|---|---|
| Nov 23 – Nov 29 | Softmax regression with gradient descent and mini-batch (B); histograms and grouped K-fold CV (C); noise functions (D). Nearest-query baseline and Experiment A on the validation year. |
| Nov 30 – Dec 6 | MLP (D); PCA and K-means (C). Run Experiments B–F and the main grid (5.1) on the validation year; tune hyperparameters with CV. |
| Dec 7 onward | Score the test years once; confusion analysis; figures; final report and demo video. |

## 9. Team Roles

| Member | Code | Experiments and analysis |
|---|---|---|
| A | `data.py`, `features.py`: loading, year split, key normalization, imputation, contour statistics, polynomial features, scaler | A. Key normalization |
| B | `linear.py`, `optimizers.py`: softmax regression, gradient descent, mini-batch; `audio.py` and the demo (pYIN) | B. Query length; live demo |
| C | `histograms.py`, `evaluation.py` (metrics, grouped K-fold CV, confidence intervals), `reduction.py` (PCA, K-means) | C. Dimensionality reduction and clustering; F. Confusion analysis; main grid (5.1) |
| D | `nonlinear.py` (MLP), `noise.py` | D. Hand-designed vs. learned features; E. Noise robustness |

The pipeline, baselines and interfaces are shared. Each member produces the figures and written results for their own experiments.
