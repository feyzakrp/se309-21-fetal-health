# se309-21-fetal-health

SE309-21: Fetal health classification from cardiotocography (UCI CTG data). SE309 AI and Data Science for Innovation in Health Science, Fall 2026-27.

**Course:** SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27
**Topic code:** SE309-21 · **Working as:** Group (2 members)

## Members

| Name | Student no. | GitHub username |
|---|---|---|
| Feyza Karapehlivan | 220201010 | @feyzakrp |
| Furkan Güneş | 220201042 | @Gnsfurkan |

## What the project does

Cardiotocography (CTG) records the fetal heart rate and uterine contractions during pregnancy, and obstetricians use it to judge whether the fetus is in distress. This project uses the public UCI Cardiotocography dataset (2,126 recordings) to predict the fetal state (Normal, Suspect, Pathological) from 21 CTG features. It compares a majority-class baseline (ZeroR), logistic regression, a decision tree and random forests, with macro-F1 and the recall of the rare Pathological class as the main metrics, and adds confusion matrices, ROC/precision-recall curves, a threshold analysis, a subgroup analysis and a discussion of limitations. It is a course project and **not** a diagnostic tool.

## How to install and run

### Google Colab (recommended)

1. Open `se309-21-fetal-health.ipynb` (repository root) in Google Colab (**File → Open notebook → GitHub**, paste this repository's URL).
2. **Runtime → Run all.** The notebook installs `ucimlrepo`, downloads the data from UCI itself and creates the `data/` and `images/` folders; no other step is needed. A full run takes a few minutes (random forests and cross-validation).

### Local (optional)

```
pip install -r requirements.txt
jupyter notebook se309-21-fetal-health.ipynb
```

### Weka (optional, not required)

Section 6.6 of the notebook exports the cleaned data to `data/ctg.arff` and cross-checks J48 and RandomForest in Weka 3.9.6 (5-fold stratified cross-validation, seed 42). The commands are in `weka/run_weka.sh`; the saved result buffers (`weka/*.txt`) and models (`weka/*.model`) can be opened in the Weka Explorer.

## Example output

5-fold stratified cross-validation on the training set (mean over folds, Section 6.5 of the notebook):

| Model | Macro-F1 | Recall Pathological |
|---|---|---|
| ZeroR (majority class) | 0.292 | 0.000 |
| Logistic regression | 0.791 | 0.755 |
| Decision tree (depth 5) | 0.849 | 0.878 |
| Random forest, final model | 0.890 | 0.863 |
| Random forest (balanced) | 0.877 | 0.862 |

![Cross-validation comparison](images/model_cv_comparison.png)

## Data

| Dataset | Source (link) | Size | Licence / terms of use |
|---|---|---|---|
| Cardiotocography (UCI) | https://archive.ics.uci.edu/dataset/193/cardiotocography | 2,126 rows, 21 features + 2 label columns (`NSP` is used, `CLASS` is not, to avoid leakage) | CC BY 4.0 |

> Only public or properly released data is used. No real patient records, and no identifiable health data uploaded to online tools.

A short **data note** (who, why, when/where, label, missingness, impossible values, timing, consent) is in Section 2 of the notebook and in the final report.

## Folder structure

```
├── README.md
├── se309-21-fetal-health.ipynb   # main notebook
├── requirements.txt
├── data/                 # ctg.csv, train/test CSV files, ctg.arff (created by the notebook)
├── images/               # figures created by the notebook
├── weka/                 # Weka commands, result buffers (.txt) and saved models (.model)
├── reports/
│   └── final_report.pdf
└── video.md              # link to the presentation video
```

## Who did what

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @feyzakrp | Repository set-up, problem and data note, data loading, preparation code (leakage check, duplicates, split, scaling), evaluation, limitations, README | §1–§3, §5 (code), §7, §8, `README.md` |
| @Gnsfurkan | Dependencies, exploratory analysis, running the preparation, models and cross-validation, Weka cross-check, final clean run, report, video | §4, §5 (run), §6, §7 (final run), §9–§11, `weka/`, `reports/`, `video.md` |

Every member commits their own work from their own GitHub account.

## External code, libraries and AI tools

| What | Used for | Where |
|---|---|---|
| `ucimlrepo` | downloading the UCI Cardiotocography dataset | notebook §3 |
| pandas, NumPy | data handling and summaries | notebook §3–§7 |
| matplotlib, seaborn | figures | notebook §4, §6, §7 |
| scikit-learn | split, imputation, scaling, models, cross-validation, metrics | notebook §5–§7 |
| Weka 3.9.6 (J48, RandomForest) | cross-check of the tree and forest results | notebook §6.6, `weka/` |
| Claude (AI assistant, Claude Code) | helper used by Furkan Güneş: consistency review, clean re-run of the notebook, "What we see" comments in §7, source-based facts in §2 and §8, report draft, `video.md` and the contribution tables; the numbers come from the executed code | notebook §1–§3, §7–§10, `README.md`, `video.md`, `reports/` |

## Report and video

- Final report: [`reports/final_report.pdf`](reports/final_report.pdf)
- Presentation video: see [`video.md`](video.md) (TODO: YouTube link, added at the final; both members appear)