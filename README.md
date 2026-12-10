# Do Kinase Potency Models Generalize to New Chemistry?

Machine-learning models for drug potency are often evaluated with a random train/test split.
That can place the same molecule, or a near-identical one, on both sides, so the score partly
measures memory. This project measures how large that effect is on ChEMBL 37 kinase data, and
where it comes from.

**Short answer:** random splits do overstate accuracy, moderately rather than catastrophically,
and more than half of the overstatement is leakage.

---

## Contents

- [Background](#background)
- [Data pipeline](#data-pipeline)
- [Experimental design](#experimental-design)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Running it](#running-it)
- [Engineering notes](#engineering-notes)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Data source](#data-source)

---

## Background

**Kinases** are enzymes that regulate cell activity, and many medicines work by inhibiting them.
Potency is measured as **IC50** and modeled as **pIC50**, the negative base-10 log of IC50 in
molar units. Higher means stronger, and a difference of 1.0 is a factor of ten.

The task is to predict pIC50 from a compound's structure and the kinase it was tested against.
The question that matters for drug discovery is whether this works on chemistry the model has
not seen.

## Data pipeline

1. **Select.** Kinase-family targets, exact IC50 records with a pChEMBL value and assay
   confidence score 9, with publication year and SMILES.
2. **Clean.** Remove duplicate activity IDs and repeated (compound, target, pIC50) values, drop
   invalid structures, and canonicalize SMILES with RDKit.
3. **Dataset A.** One row per compound–kinase pair.
4. **Cluster.** Within each Bemis-Murcko scaffold, Butina clustering at Tanimoto ≥ 0.80.
5. **Dataset B.** One row per analog cluster and kinase.

| Dataset | Rows | Units | Kinases | Scaffolds |
|---|---|---|---|---|
| A (compound level) | 204,607 | 139,182 compounds | 563 | 50,868 |
| B (analog clusters) | 141,864 | 93,141 clusters | 563 | 50,868 |

Both come in mean- and median-labeled versions. Because repeated identical values are removed,
`n_measurements` counts distinct pIC50 values, not assays.

## Experimental design

**Features:** 210 RDKit descriptors, a 2048-bit Morgan fingerprint (radius 2, no chirality) and
a kinase one-hot.

**Models:** Ridge, Random Forest (XGBoost's RF mode), XGBoost and an MLP (512, 128), plus
logistic and tree/neural classifiers for the hit / no-hit task (pIC50 threshold 6.0).

**Splits:**

| Split | What is held together | What it tests |
|---|---|---|
| Random | nothing (row level) | common practice, leaky |
| Cluster-grouped random | compound (A) or analog cluster (B) | random without identity leakage |
| Scaffold | Bemis-Murcko scaffold | new chemical frameworks |
| Held-out kinase | kinase | new protein targets (exploratory) |
| Time | publication year | train up to 2021, test after |

**Rules:**
- Hyperparameters are fixed across splits, so the split is the only thing that changes. A tuned
  XGBoost arm is reported alongside.
- Early stopping and tuning use a validation fold grouped the same way as the split.
- Repeated splits use 10 repeats. With 3, the smallest possible two-sided p-value is about 0.1.
- The gap is tested with permutation tests, bootstrap intervals and Bonferroni correction.

## Results

### Test RMSE (pIC50 units, lower is better)

| Model | A random | A scaffold | A held-out kinase | A time | B random | B scaffold |
|---|---|---|---|---|---|---|
| Ridge | 0.946 | 0.989 | 1.209 | 1.348 | 0.958 | 0.990 |
| Random Forest | 0.991 | 1.035 | 1.120 | 1.188 | 0.991 | 1.028 |
| XGBoost | 0.786 | **0.861** | 1.103 | 1.169 | 0.804 | 0.862 |
| MLP | **0.761** | 0.874 | 1.174 | 1.255 | 0.796 | 0.885 |

- The random-to-scaffold gap is significant for every model on both datasets
  (Bonferroni p ≤ 0.0012).
- The MLP wins on the random split but XGBoost wins on the scaffold split. Choosing a model by
  random-split score picks the wrong one.
- Tuning XGBoost widens the gap on A from 0.075 to 0.124 RMSE.

### Where the gap comes from (dataset A, R² points)

| Model | Identity leakage | Analog leakage | Scaffold novelty | Total | Leakage share |
|---|---|---|---|---|---|
| Ridge | 0.010 | 0.021 | 0.026 | 0.057 | 54% |
| Random Forest | 0.013 | 0.021 | 0.026 | 0.060 | 56% |
| XGBoost | 0.019 | 0.028 | 0.036 | 0.084 | 57% |
| MLP | 0.041 | 0.038 | 0.047 | 0.125 | 63% |

*Identity leakage* is the same compound in training against another kinase. *Analog leakage* is
a close analog in training. Higher-capacity models gain more from both.

### The noise floor

Different labs disagree about the same measurement, which limits any model. The data cannot
separate duplicate deposits from independent agreement, so the noise level is a range:
0.626 ≤ σ ≤ 0.834, giving a maximum R² on A between 0.529 and 0.735.

XGBoost and the MLP exceed the lower ceiling under random splits in all four cases, and in none
under scaffold splits. This is evidence of leakage that uses no similarity measure, although an
overestimated σ would also contribute.

Compounds within one analog cluster still differ by 0.518 log units on average spread, about
3.3× in IC50.

### Time split

R² falls to between −0.26 and +0.05. The average label barely changes over time (−0.034), but
82% of test rows have a scaffold never seen in training, compared with 15% under a random split.

### Protein embeddings (ESM-2)

Mean-pooled kinase-domain embeddings improved scaffold-split R² by about 0.035 on average, but
were worse than a one-hot on unseen kinases in all six model–dataset combinations. They identify
known kinases better without transferring to new ones.

### Other findings

- Classification ROC-AUC drops by 0.019–0.048 from random to scaffold.
- Mean versus median labels makes no measurable difference (p = 0.46 on A, 0.33 on B).
- Per-kinase RMSE ranges from 0.076 to 2.714 (A, scaffold, XGBoost), so the pooled number hides
  a lot of variation.
- XGBoost's gain is 82% Morgan bits, 11% kinase identity and 7% descriptors.

## Repository layout

| Path | Contents |
|---|---|
| `kinase_generalization.ipynb` | Main notebook: data pipeline, EDA, modeling, analysis, discussion |
| `modal_kinase.py` | Features, splits, models and distributed GPU training |
| `results/` | Per-fit metrics and analysis tables from the full run |
| `CIS_5450_Project_Difficulty_Topics_FILLED.ipynb` | Course difficulty-topics write-up |

`data/` is not tracked. The notebook downloads the processed datasets on first run and caches
them there.

## Running it

### Analysis (no GPU)

Open `kinase_generalization.ipynb` in Jupyter or Colab and choose **Restart and run all**.
It takes roughly 15 minutes end to end and needs no GPU.

Requirements: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib` and `rdkit`, plus
`torch` and `xgboost` for the training demo in section 11b. Colab has all but `rdkit` and
`xgboost` preinstalled, and the notebook installs those two itself if they are missing.

On first run the setup cell downloads two things: the processed datasets from the shared
archive, and the cached per-fit metrics from `results/` in this repository. Both are skipped if
the files are already present. By default the notebook analyses the saved results rather than
retraining; the training code, a full-retraining switch and a small demo are in section 11b.

### Training (Modal GPUs)

```bash
pip install modal
modal setup
modal run modal_kinase.py::main        # main fits
modal run modal_kinase.py::extra_run   # follow-up split arms
modal run modal_kinase.py::esm_run     # ESM-2 experiment
modal run modal_kinase.py::fetch       # copy results to ./results/
```

The main run is 528 fits, about 4.8 A100 GPU-hours. The ESM-2 experiment adds about 1.3.
`KINASE_GPU` and `KINASE_FANOUT` set the GPU type and parallelism.

## Engineering notes

- Each fit is an independent Modal task, cached on a Volume, so an interrupted run resumes.
- Ridge is solved in closed form in PyTorch. XGBoost receives a host copy of each split, which
  avoids a CuPy library problem at some cost in speed.
- Protein sequences come from ChEMBL and UniProt, requested in batches to respect rate limits.

## Limitations

- Confidence intervals are likely too narrow, because rows sharing a compound are correlated.
- The analog and scaffold terms of the decomposition compare two different datasets, so they are
  approximate.
- Every tuned model chose the largest values in the search grid, so tuning is incomplete.
- The held-out-kinase and ESM-2 results are exploratory.
- Compound features are fixed. Learned representations were not tested.

## Next steps

- Pool ESM-2 over binding-site residues instead of the whole domain.
- Try learned compound representations (ChemBERTa-2, Chemprop).
- Repeat the analysis at several clustering thresholds.
- Re-extract assay and document IDs to pin down the noise level.
- Use a bootstrap that resamples whole scaffolds.

## Data source

[ChEMBL 37](https://www.ebi.ac.uk/chembl/), distributed under CC BY-SA 3.0.

## Acknowledgements

Developed from a CIS 5450 course project. Parts of the data engineering and exploratory
analysis were contributed by teammates.
