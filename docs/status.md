# Status: what worked and what did not

Date: 2027-01-02  
Competition: Predict Rental Price  
Metric: RMSE, lower is better  
Frozen CV: `KFold(5, shuffle=True, random_state=42)`  
Current public score: **93.75** (v19, ours-only, best CV 101.425; v17 93.72; best ever 93.28 with other authors' banks, v15)  
Current notebook: [5-fold LightGBM XGBoost CatBoost | LB 93.75](https://www.kaggle.com/code/moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-75)

Public leaderboard scores sit about 8 points below 5-fold CV on this dataset.
The public split is about 20% of test. Model choice follows CV. The final
ranking uses the other 80%.

## Submissions

| Notebook version | What was submitted | Local / notebook CV | Public LB |
|---|---|---:|---:|
| v1 | Squared-error LightGBM / XGBoost blend | 102.68 | 95.95 |
| v6 | Gamma LightGBM + Gamma XGBoost + Tweedie CatBoost | 102.11 | 94.44 |
| v9 | Same own models, then nested ridge on public KF42 OOF banks | 100.90 | 93.80 |
| v11 | v9 + original-rows LightGBM + group-effect stack column (verification) | 99.05 | **93.95 (worse)** |
| v12 | Stack without Roman KF42 and Vedant `more/`, + original-rows LightGBM | 100.86 (local 100.84; leak-free about 101.2) | **93.68** |
| v14 | v12 minus leaking `grd_stack`, NNLS stack, honest-score section | failed on Kaggle: goodpjw dataset lost `pair_p18.npy` in a new version | none |
| v15 | v14 with the goodpjw locator file changed to `oof_bag_p12.npy` | 101.174 (ridge reference 101.24) | **93.28** |
| v17 | **Ours only**: own model (Kaggle Model v3) + own OOF bank v2 (31 models), other 6 banks removed, nested NNLS | 101.649 | **93.72** |
| v19 | Ours only, bank v3: + anchor model, + digit-ending corrections, mean of 3 per-split stacks (KF 42 / 7 / 2027) | 101.425 (split 42 alone 101.594) | **93.75** |

v18 is v17 with the title changed to `| LB 93.72` (same id, vote kept; slug
is now `...-lb-93-72`). Decision (user, 2027-01-02, v19): keep the better-CV v19 (93.75) over v17
(93.72) and retitle to `| LB 93.75`. Decision (user, 2027-01-02): the notebook uses only our
own model and dataset, accepting a worse public score than 93.28, so every
stacked column is ours and reproducible.

All scores came from the public notebook output (Kaggle kernel versions). No
local CSV was uploaded. Kaggle's kernel version numbers run one ahead of the
"v" labels used before v11.

Goal update (2027-01-02): the aim is a top public notebook (votes, medals), so
the public score in the title matters. Honest gains still come first.

## Kaggle Model and OOF bank (published 2027-01-02)

**OOF bank v2 (2027-01-02):** 6 new level-1 models, each kept only if it
lowered the nested NNLS score of the bank alone (101.794 -> 101.648 together).
Scripts `src/exp_bank2.py`, `src/exp_bank3.py`.

| Model | Single OOF | Bank v1 + this column |
|---|---:|---:|
| target encoding of exact values (`b3_lgb_te`) | 102.122 | **101.708** kept |
| city specialists (`b3_lgb_city`) | 102.310 | **101.711** kept |
| position in city (`b2_lgb_place`) | 101.995 | 101.765 kept |
| counts + place + digits (`b2_lgb_all`) | 102.129 | 101.770 kept |
| value counts (`b2_lgb_counts`) | 102.075 | 101.780 kept |
| place, 127 leaves, refit on full fold, 3 seeds | 102.069 | 101.780 kept |
| trailing digits alone | 102.270 | 101.794 dropped |
| refit on full fold, no new features (2 variants) | 102.02-102.10 | 101.794-101.795 dropped |
| soft 24-band classifier | 106.751 | 101.809 dropped |

None of these move the old full stack with other authors' banks (101.172).
The gap to that stack is mostly Naji's and Abishek's finished blends (each
-0.5 to -0.6 on top of our bank alone).

The separate inference notebook was deleted; the main notebook now loads
LightGBM, CatBoost and LightGBM + original rows from the Kaggle Model
(`TRAIN_FROM_SCRATCH = False`, with a train fallback). XGBoost still trains in
the notebook (XGBoost 3.5 files do not load in Kaggle's XGBoost).

**Model: "Rental Price GBDT: 5-Fold Models + Honest OOF"**
<https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt> (public,
Apache 2.0, variation `Other/default`, **version 2**; the slug keeps the old name).

- Content: LightGBM Gamma, CatBoost Tweedie 1.9, LightGBM Gamma + original
  rows, 5 KF42 folds each. Native formats only (no pickle), plus `features.py`,
  `predict.py`, prior tables, `metadata.json`, README model card with credits,
  LICENSE.
- CV, reproduced exactly from the packaged files on Kaggle (LightGBM 4.6,
  CatBoost 1.2.10): lgb 102.392, cat 102.323, lgb_orig 102.092; NNLS blend
  101.959 (nested weights 101.990).
- Version 1 also had XGBoost Gamma (OOF 102.622). XGBoost 3.5 model files do
  not load in the older XGBoost on Kaggle (`map::at`; reproduced locally with
  2.1.4, JSON and UBJ both fail). Its blend weight was 0.000, so version 2
  drops it.
- Build: `scripts/build_kaggle_model.py` -> `models/kaggle_model/` (gitignored),
  round-trip check. Source: `model_pkg/rental_price_gbdt/`.
- Inference notebook: "Rental Price GBDT: Honest OOF Model Inference"
  (`moranzavdi/rental-price-gbdt-honest-oof-model-inference`, version 2,
  COMPLETE). It reproduces the OOF scores, then writes `submission.csv`.
  Built by `scripts/build_model_notebook.py`.
- The competition Models tab lists hub models used by public competition
  notebooks. It was still empty right after the inference run (indexing).
- Rules check: public sharing is allowed (only private sharing is banned). The
  data is CC BY 4.0 and attributed; no competition rows are in the model.

**Dataset: "Rental Price Honest KF42 OOF Bank"**
<https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank>
(public, CC BY 4.0).

- 25 level-1 models (OOF + test `.npy`), `folds.npy`, id orders, `models.csv`,
  README with usage, leak-safe stacking rules and credits. No stacks or blends,
  no competition rows or labels.
- Built by `scripts/build_oof_bank.py`, which checks ids and folds against
  frozen KF42, drops near-duplicates and runs the nested-stack leak scan (all
  passed; smallest per-fold residual 3.24).
- Reference: nested NNLS over the 25 columns alone = 101.79.
- Not added to the main stack: the same columns were already neutral there.

Publishing lesson: to rename a Kaggle notebook, keep the **same `id`** in
`kernel-metadata.json` and change only the title. Changing the id creates a new
notebook (this happened once; the duplicate was deleted on the owner's OK).

## January 2, round 2: best-practice levers and a stacking leak

Goal set by the owner: **honest, professional, no public-leaderboard tuning**.
Gains must come from notebook quality. The public score is used only to check
that a CV change is real.

Research (best practice, searched online):
- NVIDIA / Chris Deotte Playground write-ups: many diverse level-1 models,
  ratio / residual targets, hill climbing or a GBDT / NN level-2 stacker.
- TabArena: RealMLP and TabM are the strongest tabular NNs.
- Robust stacking literature: non-negative stack weights often match or beat
  free weights.

Scripts: `src/exp_levers.py`, `src/exp_segstack.py`, `src/exp_nonneg.py`,
`src/exp_nnls.py`, `src/exp_neg_diag.py`, `src/exp_leak_scan.py`,
`src/exp_noleak.py`, `src/exp_noleak_banks.py`, `src/exp_noleak_select.py`.
Logs: `logs/exp_levers*.log`, `logs/exp_*leak*.log`, `logs/exp_nnls.log`.

### Found: a nested-stack leak (the real lever)

Free ridge on the v12 stack gives **100.844**. Non-negative weights (NNLS) give
**101.18**, so about 0.33 of CV came from negative weights. A per-bank check
showed the gap comes **only from the GenerateRealData bank** (+0.45). With
every other bank, NNLS ties or wins. Inside that bank, `grd_stack` (their ready
stack) got a weight of **-5.95**.

`grd_stack`'s OOF is an exact per-fold linear mix of the 32 `grd_*` models
(residual 0.000 within each fold), with weights fit on the other four folds.
Its test file is the average-weight mix. Stacking it next to its own inputs
lets the outer ridge recover label information about each fold, through the
other folds' weights, which were fit using that fold. Checks:

| Check | OOF | Test |
|---|---:|---:|
| Residual std of `grd_stack` regressed on its 32 inputs | 1.31 | 0.31 |

| Stack | Nested CV |
|---|---:|
| v12 (with the leak) | 100.844 |
| v12 without `grd_stack`, ridge alpha 1e3 .. 1e5 | 101.21 to 101.22 |
| v12 without `grd_stack`, **NNLS** (models >= 0, corrections signed) | **101.18** |
| `grd_stack` kept, its 32 inputs dropped, NNLS | 101.17 |
| Greedy bank selection, nested inside outer folds | 101.21 (unstable picks) |

The leak scan (`src/exp_leak_scan.py`) found no other column with this
pattern. Test predictions move only about 1.7 RMSE from v12, so the public
change should be small. The point is that the CV is now honest.
**The honest CV of the v12 stack is about 101.2, not 100.84.** That reopens the
v12 bank choices (made with the leak present), but the leak-free bank checks
below show no bank matters much beyond Naji and Abishek.

Leak-free NNLS, drop one bank: grd 101.164, ved 101.183, monya 101.177,
pjw 101.174, **naji 101.319**, abi 101.205, abicorr 101.169, own 101.173.
Naji's blend carries the stack. Everything else is within about 0.02.

Notebook v14/v15 (Kaggle) = v12 banks minus `grd_stack`, NNLS stack, plus a
"Why this score is honest" section. **Public 93.68 -> 93.28** (v15): the
leak fix is a real test gain, even though the reported CV went from 100.84 to 101.17.

### Did not work (round 2)

Scored as v12 + column (ridge, base 100.844) and, where noted, leak-free NNLS
(base 101.18):

| Idea | Single CV | v12 + col | NNLS + col |
|---|---:|---:|---:|
| LightGBM level-2 over the ridge anchor + raw features | | 100.849 | |
| Ratio target: Gamma LightGBM with `init_score=log(orig city/room/day mean)`, + original rows | 102.13 | 100.846 | 101.18 |
| Hill climbing (greedy forward, with replacement), nested | | 101.16 | |
| Segment-specific stack weights (city, room, city x room) | | 100.88 to 102.6 | |
| ExtraTrees, min leaf 20 | 104.10 | 100.850 | 101.18 |
| Per-city KNN (k=50, weighted location + listing features) | 108.16 | 100.845 | 101.18 |
| XGBoost Gamma + original rows w 0.25 | 102.30 | 100.847 | 101.18 |
| CatBoost Tweedie 1.9 + original rows w 0.25 | 102.16 (plain 102.40) | 100.843 | |
| Non-negative ridge (sklearn `positive=True`) | | 101.44 to 101.48 | (solver issue; exact NNLS used instead) |
| RealMLP (pytabkit) | not run: pytabkit needs `torch.jit.script`, missing in torch 2.16 | | |

Lesson: the honest stack is saturated. New level-1 models, even diverse
ones, add nothing once Naji's blend and the Abishek blends are in.

## January 2 experiments

Scripts: `src/stack_lib.py` (rebuilds v9, scores new columns), `src/exp_next.py`
(LightGBM variants, Huber, seeds), `src/exp_nn.py` (MLP, two-domain NN, GA2M),
`src/exp_effects.py` + `src/check_effects_nested.py` +
`src/check_effects_anchor.py` (group effects), `src/exp_prune.py` +
`src/exp_prune_nested.py` (pruning), `src/exp_clean_banks.py` (bank subsets),
`src/exp_final_candidate.py` (v12 stack). Every number is on the frozen KF42
folds; results are in `logs/exp_next.json` and `logs/exp_*.log`.

Three ways to score a new column were used: its own CV, CV of the v9 stack
with the column added, and Sefa-style residual gain over the fixed v9 stack.
The residual test is **biased**: refitting a copy of our existing LightGBM
already "gains" 0.07 (100.920 -> 100.846). Compare residual numbers against that
reference, not against the anchor.

### Worked

| Idea | Single CV | v9 + column |
|---|---:|---:|
| Reference: refit own LightGBM Gamma | 102.18 | 100.920 |
| Original listings as training rows, weight 0.25, `is_original` flag, price <= 5600 | **101.97** | **100.899** |
| Same, weight 0.5 | 101.98 | 100.918 |
| Same, weight 1.0 | 102.03 | 100.910 |

| Stack base (all include the original-rows LightGBM) | Nested CV |
|---|---:|
| v9 members | 100.899 |
| without Roman KF42 | 100.958 |
| **without Roman KF42 and Vedant `more/`** (v12) | **100.844** |
| also without Abishek blends | 100.905 |
| only own + goodpjw | 101.65 |

v12 is the best honest stack so far and moved public from 93.80 to **93.68**: better CV and less reliance on banks whose
OOF rows show the artifact described below. Alpha 3000 / 30000 were not better.

Pruning the v9 stack (drop any column whose removal helps): in-sample
**100.920 -> 100.536**, but fully nested (pruning inside each outer fold)
only **100.808**. Most of that came from dropping the same artifact banks.
On the v12 base, nested pruning made things worse (100.844 -> 100.889), so v12
is not pruned.

### Did not work

**Group-effect column (goodpjw style), the big one.** Group effects on the
stack's log residual, backfitting ridge over exact rounded lat / lng / dist /
metro / index families, penalty 2000, price-weighted.

- Multiplying the stack by `exp(effect)`: worse at every penalty
  (101.09 to 102.23; half strength 100.94 to 101.34).
- As an extra stack column: **99.08** CV, still **99.17** fully nested, and
  **99.05** in the Kaggle run, with a stable weight of -1.8 to -2.4.
- Public score: **93.95**, worse than v9's 93.80. **Dead end.**

Why: fully nested tests per anchor show the gain only on banks that memorise
small groups. On our own clean models it gives nothing (gain -0.008, weight
+0.03). goodpjw's bank, which applied its own group fixes properly nested,
shows none either (-0.000).

| Anchor bank | Gain | Weight |
|---|---:|---:|
| own 3 models | -0.008 | +0.03 |
| goodpjw | -0.000 | -0.18 |
| Naji | +0.046 | -0.55 |
| monya1 | +0.084 | -0.45 |
| GenerateRealData | +0.110 | -0.55 |
| Vedant top level | +0.113 | -0.76 |
| Abishek 46 | +0.394 | -1.03 |
| Roman KF42 | +0.573 | -1.68 |
| Vedant `more/` | +0.589 | -1.35 |

If a model memorises group means, row i's OOF prediction uses row l's label,
and row l's OOF prediction uses row i's label. Neighbouring OOF residuals are
then negatively correlated, and a negative-weight correction exploits that.
Test labels never enter training, so nothing carries over to test.
Lesson: **a large CV gain with a negative stacking weight on a
neighbour-derived feature is a red flag**, even when it passes a nested check.

| Other idea | Single CV | v9 + column | Note |
|---|---:|---:|---|
| Sefa features `beds_x_cap`, `attr_rest_ratio` (no original rows) | 102.20 | 100.929 | worse than plain Gamma |
| Same + original rows w=0.5 | 102.03 | 100.923 | no better than rows alone |
| Gamma-deviance MLP, 3 seeds, 256-128, embeddings | 103.33 | 100.924 | no stack gain |
| Two-domain MLP (competition head + original head, original w=0.5) | 103.17 | 100.926 | no stack gain |
| GA2M: binned mains + all pairwise crosses, ridge on log price | 104.64 | 100.917 | -0.003, noise |
| Huber LightGBM + original rows, alpha 60 | 104.11 | 100.925 | |
| Huber LightGBM + original rows, alpha 150 | 103.52 | 100.928 | |
| 5-seed LightGBM Gamma + original rows (lr 0.03, ff 0.7) | **101.90** | 100.931 | better alone, not in the stack; on v12 base 100.872 vs 100.844 with the single model |
| Pruning the v12 base | | 100.889 nested | worse than unpruned 100.844 |



## What worked

### Gamma and Tweedie losses

Squared-error LightGBM scored CV **103.15**. Gamma LightGBM scored **102.18**.
Tweedie LightGBM scored **102.27**. CatBoost RMSE scored **102.84**. CatBoost
Tweedie `variance_power=1.9` scored **102.40**.

The submitted own blend used LightGBM Gamma, XGBoost Gamma, and CatBoost
Tweedie. Local blend CV was **102.06**. The Kaggle rerun of that blend was
**102.11** and public **94.44**.

Credits for the loss change: Tharun Edirisinghe, Marc Maldonado Lorca,
OneTwoNet, Sadam Torres, Takayuki, Denys Pugovkin.

### Original-listing priors

Group means, medians, and counts from the public original listings, joined by
city, day type, room type, and bedrooms, are part of the current feature set.
They are computed only from the original file, then joined to competition rows.

### Public out-of-fold stacking

This is the change that moved the public score from **94.44** to **93.80**.

The submitted stack uses models whose out-of-fold files match the frozen folds:

- this notebook's LightGBM, XGBoost, CatBoost, and own blend
- Roman M KF42 columns from `oof_kfold42.csv`
- GenerateRealData 33-model library and its ready stack
- Vedant Singhal OOF bank, including the `more/` models
- monya1 KF42 CatBoost / NN bank
- goodpjw2008 power-loss / two-domain bank
- Naji blend
- Abishek split-42 blend and 3-split mean blend
- Abishek digit and original-listing correction columns

Nested ridge, `alpha=10000`, scored local CV **100.92**. The Kaggle notebook
rerun scored **100.90**. Public score: **93.80**.

Useful stack measurements on the frozen folds:

| Stack | Nested CV |
|---|---:|
| Own Gamma / Tweedie blend | 102.06 |
| Naji blend alone | 101.21 |
| Roman KF42 `rounded` alone | 101.34 |
| GenerateRealData ready stack | 101.67 |
| 129 public + own models, no Abishek | 100.98 |
| Those 129 plus Abishek blends | 100.92 |
| Those plus Abishek correction columns | **100.92** |

Naji helped the first 129-model stack. Removing Naji moved that stack from
**100.99** to **101.04**.

### Abishek blend columns, not the full 44-model dump

Adding only Abishek's split-42 blend and 3-split mean blend improved CV from
**100.98** to **100.92**. Adding all 44 Abishek split-42 models made the same
ridge stack worse, about **101.16**.

## What did not work

### Extra geometry features on Gamma LightGBM

These were screened on the frozen folds against Gamma LightGBM **102.18**:

| Idea | CV |
|---|---:|
| City-center / haversine features | 102.25 |
| Metro-pin features | 102.19 |
| Extra ratios | 102.28 |
| City z-scores, ranks, frequencies | 102.18 |
| Geo + metro + ratios together | 102.21 |

None beat plain Gamma. They stayed out of the notebook.

The Mauregato 48 geospatial-feature dataset was downloaded. It was not added to
the submitted model after the simpler geometry screen failed.

### Clipping the top 0.1% of training prices

Clipping helped squared error: L2 LightGBM moved from **103.15** to **102.80**.
It hurt Gamma: **102.18** became **102.39**. Gamma without clipping stayed.

### Group residual corrections

Roman M / goodpjw2008 group corrections helped the own blend:
**102.06** to **101.96** at penalty 2000.

They hurt the public stack: **100.99** became **101.26** even at penalty 2000.
The stack already contained those repeated location errors, so the extra
correction was left out of the submitted file.

### Other stack variants that lost to plain ridge

| Variant | Nested CV |
|---|---:|
| Plain ridge, submitted recipe | **100.92** |
| Standardized ridge | worse, about 101.1 to 101.4 |
| GenerateRealData skewed ridge | 101.10 to 101.49 |
| All Abishek 44 models added | about 101.16 |
| Abishek light 12 models added | 101.02 |
| Relative ridge on the first public banks | 101.07 to 101.18 |

### Roman M `oof_blend.csv` V9 on the frozen-fold stack

Roman V9 scores CV **101.06**, but those predictions use city-and-bedroom
balanced folds, not `KFold(..., random_state=42)`. Mixing that OOF into the
KF42 stack would make the CV dishonest. The notebook uses only the KF42 file.

### Public-leaderboard leaning

This is the method behind the leading **92** public scores.

GenerateRealData published the measurement:

- honest stack: CV **101.05**, public about **93.3**
- after leaning toward the public rows: public **92.08**
- the other 80% of test rows: **0.52** worse

Sefa Çiçek's 92 notebook repeats the same warning and tells readers to keep the
clean file for the private ranking.

This project did **not** apply that lean. The current public score is **93.68**.
A public **92** from that method would be a public-list score, not a better
model for the private 80%.

## Current submitted recipe (v19)

1. Load LightGBM, CatBoost and LightGBM + original rows from our Kaggle Model;
   train XGBoost on the frozen folds.
2. Load our own OOF bank v3 (32 leak-scanned models). No other author's
   predictions.
3. Add 6 digit-ending correction columns (endings of dist, metro_dist, the two
   indexes, lng, lat; k=3 digits; base `lgb_gamma_rows_w025`; residual means
   from the other folds only, shrink 200). Signed weights.
4. Fit nested NNLS (model weights >= 0; corrections and intercept signed).
5. Stack the 8 split models of KF seeds 7 and 2027 on their own folds; average
   the three split stacks with equal weights.
6. Write `submission.csv` from the notebook.

## January 2, round 3: closing the ours-only gap

Base: bank v2 nested NNLS 101.648 (v17).

| Lever | Nested OOF | Verdict |
|---|---:|---|
| Digit-ending corrections k=1 / 2 / 3 (scrambled control 101.645 / 101.665 / 101.667) | 101.647 / 101.617 / **101.609** | **kept k=3** (optimism about 0.005-0.01) |
| Mixture density NN (3 log-normal components, single 103.03) | 101.615 with corrections (vs 101.609) | dead end |
| Rich MDN (counts / place / digits inputs) | worse on folds 0-1, stopped | dead end |
| `anchor_lgb_gamma`: LightGBM on original listings only (single 111.12) | **101.590** | **kept** |
| anchor Tweedie 1.7 / LightGBM Tweedie 1.45, 1.7 / XGBoost raw + rows | 101.591 / 101.590 / 101.588 / 101.595 | noise, not kept |
| Geo location memory (exact-coordinate and kNN stats of original listings) | 101.598 / 101.594 | dead end |
| 3-split averaging: 8 models retrained on KF seeds 7 and 2027, stacked per split, equal-weight mean | 8-col stacks 101.655 / 101.522 / 101.544 -> mean 101.468; with the full split-42 stack **101.424** | **kept**; OOF overstates the test gain (bagging) |
| More splits (seeds 99, 314, 1234) with the same 8 models | 4 / 5 / 6 splits: 101.428 / 101.429 / 101.437 (3 splits 101.424) | no gain, stopped |
| Digit-ending corrections inside each extra split stack (own folds, own base OOF) | 3 splits 101.410 (vs 101.424); 4 / 5 / 6: 101.408 / 101.403 / 101.408 | small gain (0.015), not submitted alone; keep 3 splits (no choosing the split count on OOF) |
| Anchor column in every split stack (it has no folds, so it is the same on all splits) | 3 splits 101.407 | kept (tiny) |
| GA2M, two-domain NN, MLP retrained on splits 7 / 2027 | split stacks 101.454 / 101.477, but 3-split mean 101.405 (vs 101.407): splits become more alike | noise |
| **Early-stopping optimism**: `cv_lgb`, target encoding and CatBoost stop on the scored fold | one LightGBM: 101.987 early-stopped vs **102.122** with rounds from the other folds (0.135 optimistic) | **fix**: `RENT_HONEST=1` stops on an 8% inner holdout and refits (the b2 recipe); retraining |
| Honest retrain (split 42): lgb rows w0.25 / w1, city specialists, target encoding | singles 101.971->102.107, 102.025->102.086, **102.310->102.660**, 102.122->102.264; stack 101.590 -> 101.694 (honest, not comparable) | city specialists' 0.185 weight falls to 0.040: most of it was early-stopping luck on small per-city folds; weight moves to the already-honest b2 models and to CatBoost (still early-stopped, next) |
| Honest CatBoost Tweedie (split 42) | 102.156 -> 102.184 (small optimism); stack with all 5 honest: 101.693 | honest splits 7 / 2027 retraining |
| Honest 3-split (5 models honest on splits 42 / 7 / 2027, corrections + anchor + GA2M/NNs per split) | split stacks 101.700 / 101.531 / 101.517 -> mean **101.484** (honest; v19's 101.425 is early-stopping-optimistic) | ready; LB test needs the user's OK |

Dataset: usability 6.47 -> 10.0 (cover image, file and column descriptions,
sources, update frequency). Column descriptions of `models.csv` had to be
saved in Kaggle's editor: the metadata API kept the file descriptions but not
the column ones.

The notebook credits the authors whose ideas our models use, and thanks the
banks stacked up to v16.

## Next honest checks

Done on January 2: original rows (kept), seed averaging (no stack gain),
smaller stack (kept as the v12 bank choice; column pruning dropped).

Still open:

- retrain more bank models on the extra splits (xgb, refit, NN)

- when adding any public bank, run `src/exp_leak_scan.py`: never stack a
  ready-made stack next to its own inputs

- Mauregato geospatial features on Gamma, then on the stack
- screen the remaining public banks for the neighbour-residual artifact
  column by column, not bank by bank, and drop the worst ones
- new honest public banks (check each for the artifact before adding)

Public-leaderboard leaning stays out unless the goal is only the public list.
