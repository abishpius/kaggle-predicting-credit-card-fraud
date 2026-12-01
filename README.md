# Predicting credit card fraud · Kaggle S6E11

We finished **98th of 3,783 teams**. Our best private submission was **Round 42**, a 30-input rank-logit stack. It scored **0.94954 private ROC AUC**, **0.95225 public ROC AUC**, and **0.95204458 pooled out-of-fold (OOF) AUC**. The scored Kaggle submission was `58392024`. [Final leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

## What worked

The competition asks for a fraud probability for each test transaction. Training contains 699,960 rows, of which 11,689 are frauds. Test contains 299,984 rows. We used five shuffled stratified folds with seed 42 and evaluated the pooled OOF predictions by ROC AUC. [Competition and data](https://www.kaggle.com/competitions/playground-series-s6e11)

1. **Represent numeric values at several levels.** The internal models combined raw features, numeric value and digit keys, cross-fitted target encodings, and features learned from the separately published source dataset. Exact values and digit fragments offered different views of the synthetic data. [Source dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
2. **Combine models with different ranking errors.** The final bank included elastic-net and boosted models, RealMLP, explainable boosting, target-first GPT-2 scores, and additional public tabular and language-model predictions. Round 42 added eight inputs to Round 37, raising pooled OOF AUC from **0.95198592** to **0.95204458**, with gains on all five folds. The paired fixed-prediction interval for that gain included zero. Public AUC moved from **0.95224** to **0.95225**.
3. **Keep the meta-model simple.** We converted each input to tie-aware percentile ranks and then to logits. We averaged two related language-model columns in rank-logit space to form one additional input. The stack was an L2 logistic regression with `C=1` and scaling fit separately in each meta-training fold. The final coefficients and scaler were fit on all OOF rows and applied to the corresponding rank-transformed test streams.

The meta-fold results use saved OOF inputs. Base models were not all rebuilt inside each meta-training split, and public inputs used different test inference policies, including refits. The pooled OOF score is a research comparison under that setup.

## What we left out

Softer stack ranks lost **0.00014918** pooled AUC. Fold-local low-risk rules demoted five held-out frauds and lost **0.00014781**. The Fourier and exact-count tree corrections produced small gains over Round 42 as blends, but fell short of the **+0.00005** pooled gain screen. The exploratory amount-tapered blend scored **0.94950 private AUC**, below Round 42. See [the experiment log](EXPERIMENT_PLAN.md) for the controls, repeat splits, and eligibility decisions.

## Reproduce the final submission

Open [final_model.ipynb](final_model.ipynb) from the repository root and run all cells with Python 3.11+ and NumPy, SciPy, and scikit-learn. The verified versions for replay are `numpy==2.1.3`, `scipy==1.15.3`, and `scikit-learn==1.6.1`.

The notebook uses the original workspace archives under `artifacts/round{10,11,12,14,20,22,37,42}/`, the GPT-2 arrays under `data/public_gpt2/`, and `data/sample_submission.csv`. These data and prediction files are stored separately from the tracked source. It rebuilds the stack's 30 columns, replays the five validation fits and final test fit with the saved parameters, and writes a byte-verified `artifacts/round42/submission_r42_reproduced.csv`. The notebook replays the final model from saved base predictions. The training implementation and Kaggle orchestration are in [model.py](model.py) and [kaggle.mjs](kaggle.mjs).

## Credits

The workflow drew on Chris Deotte’s Kaggle guides and public OOF work. Masaya Kawamata’s target-first GPT-2 predictions are CC BY 4.0. Other key sources include goodpjw2008, Georgy Mamarin (megayak), Alex Chilton’s frozen banks, Mathsonchain’s single models, and Masaya Kawamata’s TabPack. The Round 37 and Round 42 manifests record the exact inputs. [Target-first GPT-2 and attribution](https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof) · [goodpjw2008 OOF bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) · [Alex Chilton's frozen banks](https://www.kaggle.com/datasets/alexchilton/s6e11-frozen-public-banks) · [Mathsonchain's model bank](https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models) · [TabPack](https://www.kaggle.com/datasets/masayakawamata/s6e11-tabpack-cpu-starter-predictions)
