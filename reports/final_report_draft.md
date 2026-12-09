# Fetal Health Classification from Cardiotocography

**Final report: SE309-21**
SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27

| | |
|---|---|
| Members | Feyza Karapehlivan (220201010, @feyzakrp) · Furkan Güneş (220201042, @Gnsfurkan) |
| Repository | https://github.com/feyzakrp/se309-21-fetal-health |
| Presentation video | TODO (YouTube link, see `video.md`) |
| Date | December 2026 |

## Abstract

Cardiotocography (CTG) is used to judge whether a fetus is in distress, but reading a trace is partly subjective. We asked how well standard classifiers reproduce the experts' consensus label (Normal, Suspect, Pathological) on the public UCI Cardiotocography dataset (2,126 recordings, 21 features) and how reliably they detect the rare Pathological class. After removing a leakage column, duplicates and one impossible value, we split the data in a stratified way and compared a majority-class baseline, logistic regression, a depth-5 decision tree and random forests with and without class weights, using macro-F1 and Pathological recall as the main metrics, 5-fold stratified cross-validation and a Weka cross-check. The random forest was the best model (cross-validated macro-F1 0.89; test macro-F1 0.91), and the tree-based models found about 9 in 10 pathological test recordings, compared with 0 for the baseline that still reached 78 % accuracy. The Suspect class remained the hardest, with about 3 in 10 suspect recordings missed. Class weights did not help, while a lower decision threshold for the Pathological class traded false alarms for fewer missed cases. The results show that the experts' reading can be imitated well on this dataset, but the data come from one software and one country, the label is an opinion rather than an outcome, and the model is not a diagnostic tool. *(~200 words)*

## 1. Introduction

During pregnancy and labour, CTG records the fetal heart rate together with uterine contractions. Obstetricians read the trace to decide whether the fetus is doing well or needs attention. This reading is partly subjective, and less experienced staff in particular may benefit from a second opinion. Automated analysis software such as SisPorto already summarises a trace into numeric features (baseline heart rate, variability, accelerations, decelerations, histogram statistics).

Our project asks two questions:

1. How well do standard classifiers reproduce the experts' consensus label (Normal, Suspect or Pathological) from these features?
2. How reliably do they detect the rare Pathological class, compared with a model that always predicts the majority class?

Because the classes are strongly imbalanced, a high accuracy alone says little. We therefore focus on macro-F1 (every class counts equally) and on the recall of the Pathological class (how many pathological recordings are found), and we look at which errors each model makes. The project is a course project and is **not** a diagnostic tool.

## 2. Data

**Source.** UCI Machine Learning Repository, Cardiotocography (dataset 193), CC BY 4.0. It is downloaded automatically with the `ucimlrepo` package. The data contain 2,126 recordings, 21 CTG features and two expert label columns.

**Data note.**

1. **Who:** 2,126 fetal CTG recordings. Only pregnancies that were monitored with CTG are included. Mother's age, gestational week and other patient details are not included, and it is unknown whether several recordings come from the same mother.
2. **Why:** The recordings were processed automatically by the SisPorto software and classified by experts to develop and evaluate CTG analysis. They were not collected for this prediction task.
3. **When and where:** Portugal; the dataset was donated by D. Ayres de Campos and J. Bernardes (Faculty of Medicine, University of Porto). Years and hospitals are not stated in the public sources. We could not access the full paper, so they are not reported here.
4. **Label:** `NSP` is the fetal state (1 Normal, 2 Suspect, 3 Pathological), the consensus of three expert obstetricians. It is the experts' reading of the trace, not a measured clinical outcome. Class shares are 77.8 % / 13.9 % / 8.3 % (1,655 / 295 / 176 recordings).
5. **Missing values:** none (0 NaN). Zeros are not hidden missing values: the columns where 0 would be impossible (`LB`, `ASTV`, `MSTV`, `Width`, `Min`, `Max`, `Mode`, `Mean`, `Median`) contain none. One caveat is that 40 % of the Pathological recordings have `MLTV` exactly 0 (Normal 3.9 %); we keep them but cannot tell whether this is a true signal or a software artefact.
6. **Impossible values:** all baseline heart rates (106–160 bpm) and percentage columns are plausible. One recording has `Mean` (137) above `Max` (126) and is handled by a domain rule. There are 13 duplicated rows and an extreme right tail in `FM`.
7. **Timing and leakage:** the 10-class morphologic pattern `CLASS` comes from the same expert reading as `NSP` and is excluded as a feature.
8. **Consent:** not stated on the UCI page or in the paper's abstract; the data are public (CC BY 4.0), anonymised numeric features without identifiers. We could not access the full paper, so we cannot confirm an ethics statement.

**What the exploration showed.** The classes are strongly imbalanced (Figure 1): a model that always answers "Normal" is right 77.8 % of the time but never finds a pathological recording. `ASTV` separates Normal from the other two classes (medians 41 / 63 / 65), accelerations (`AC`) are present in 70 % of Normal recordings but only about 16 % of the others, and prolonged decelerations (`DP`) occur almost only in Pathological recordings (53 % vs about 5 %). The Pathological class is the most heterogeneous one, which already suggested that it mixes several patterns. Several histogram features are almost the same information (`Mean`, `Median`, `Mode`, r = 0.91–0.96), and no single feature has a rank correlation with the label much above |0.5|.

*Figure 1: Class distribution (`images/eda_class_distribution.png`).*
*Figure 2: Share of recordings with a non-zero value, by class (`images/eda_nonzero_share_by_class.png`).*

## 3. Methods

**Preparation.** We followed the order from the course (Week 4):

1. Rules that need no statistics are applied first. `CLASS` is excluded. Exact duplicates are removed before the split, so identical recordings cannot end up in both sets. The impossible `Mean` value is set to missing.
2. A stratified train/test split (75 / 25 %, fixed seed 42) keeps the class shares in both sets. The test set has 529 recordings, 44 of them Pathological and 73 Suspect.
3. Every statistic is learned on the training set only. The missing value is imputed with the training median, and features are standardised for logistic regression. Both steps sit inside a scikit-learn `Pipeline`, so in cross-validation they are refitted inside every fold.

**Models.** From simple to complex:

- ZeroR (always the majority class) as the baseline.
- Logistic regression.
- A decision tree limited to depth 5, so its rules can be read.
- A random forest, with and without `class_weight="balanced"` as a remedy for the imbalance.

**Evaluation.**

- **Main metrics:** macro-F1 and Pathological recall. Accuracy and balanced accuracy are reported for completeness.
- **Cross-validation:** because one test set with 44 pathological recordings is small, every model is also compared with 5-fold stratified cross-validation on the training set.
- **Final evaluation on the test set:**
  - confusion matrices
  - a bootstrap (1,000 resamples) for 95 % intervals
  - one-vs-rest ROC and precision–recall curves
  - a decision-threshold analysis for the Pathological class
  - a subgroup analysis by signal features
- **Weka cross-check:** J48 and RandomForest (Weka 3.9.6, 5-fold stratified cross-validation, seed 42) on the cleaned data exported as ARFF.

**Threshold.** A recording is called Pathological once its predicted probability reaches a threshold *t*; otherwise the more likely of Normal and Suspect is predicted. *t* is chosen on out-of-fold probabilities of the training set with the F2 score (recall counts twice as much as precision) and applied once to the test set.

## 4. Results

### 4.1 Model comparison

![Cross-validated model comparison](../images/model_cv_comparison.png)

| Model | CV macro-F1 (mean ± SD) | CV recall Pathological (mean ± SD) | Test macro-F1 | Test recall Suspect | Test recall Pathological |
|---|---|---|---|---|---|
| ZeroR | 0.292 ± 0.000 | 0.000 ± 0.000 | 0.292 | 0.000 | 0.000 |
| Logistic regression | 0.791 ± 0.033 | 0.755 ± 0.054 | 0.783 | 0.589 | 0.727 |
| Decision tree (depth 5) | 0.849 ± 0.022 | 0.878 ± 0.028 | 0.873 | 0.616 | 0.909 |
| **Random forest (final)** | 0.890 ± 0.019 | 0.863 ± 0.039 | 0.907 | 0.712 | 0.909 |
| Random forest (balanced) | 0.877 ± 0.029 | 0.862 ± 0.047 | 0.898 | 0.685 | 0.909 |

- **Baseline:** ZeroR reaches 77.9 % accuracy but finds none of the Suspect or Pathological recordings (macro-F1 0.29, balanced accuracy 0.33). Accuracy alone would make a useless model look good.
- **Logistic regression** clearly beats the baseline but is weak on Suspect (recall 0.59) and is the weakest model for the rare class in cross-validation (Pathological recall 0.69–0.81 between folds). Suspect differs from the other classes in non-linear ways; for example, Pathological recordings look like Normal ones on `LB`.
- **The depth-5 tree** finds 40 of 44 pathological test recordings. Its first rules match the exploration: low short-term variability (`MSTV` ≤ 0.55) leads to a mostly Suspect node, and high `ALTV` on top of that to a node that is 88 % Pathological.
- **The forests** are the best models (test accuracy about 95 %). They mainly improve the Suspect class. For the Pathological class alone, the tree and the forests are level (cross-validated recall 0.88 vs 0.86, within one SD).
- **Class weights** did not help. The balanced forest was slightly worse in cross-validation (macro-F1 0.877 vs 0.890), within the fold-to-fold spread.
- **Weka** gives the same picture. RandomForest beats J48 (macro-F1 0.891 vs 0.867, accuracy 94.0 % vs 92.1 %), and Suspect is again the hardest class (recall 0.77 and 0.73).

**Final model.** By our criterion (best cross-validated macro-F1) the final model is the plain random forest. It also has the best test macro-F1 (0.907) and finds 52 of 73 suspect and 40 of 44 pathological test recordings.

*Figure 3: Cross-validation comparison (`images/model_cv_comparison.png`).*

![Confusion matrices on the test set](../images/results_confusion_matrices.png)

### 4.2 Errors that matter

The most serious error is a Pathological recording predicted as Normal. On the test set:

- Logistic regression makes this error 3 times and the tree 4 times.
- Both forests make it only once.
- Most remaining errors are Suspect recordings predicted as Normal: 27 for logistic regression and the tree, 20 for the plain forest and 22 for the balanced one.
- False alarms on Normal recordings: 19 for logistic regression, 6 for the tree and only 1 for the plain forest.

*Figure 4: Confusion matrices (`images/results_confusion_matrices.png`).*

### 4.3 Uncertainty

With 44 Pathological and 73 Suspect test recordings, a single recording moves a recall by 1–2 points. Bootstrap 95 % intervals for the final model (plain random forest):

- Macro-F1 0.907 (0.867–0.941).
- Pathological recall 0.909 (0.809–0.980).
- Suspect recall 0.712 (0.605–0.814).

The intervals are wide. Differences of a few points between the forests are therefore within noise.

### 4.4 ROC, precision–recall and threshold

![ROC and precision–recall curves](../images/results_roc_pr_curves.png)

![Threshold tuning for the Pathological class](../images/results_threshold_tuning.png)

- **Curves:** one-vs-rest ROC AUC is 0.991 (Normal), 0.974 (Suspect) and 0.995 (Pathological). Average precision is 0.997, 0.891 and 0.972, against class shares of 0.779, 0.138 and 0.083. For the rare classes, the precision–recall curve is the more informative one, because ROC hides false alarms behind the large Normal class.
- **Threshold:** lowering the threshold for Pathological finds more pathological recordings but costs precision. The threshold chosen on out-of-fold F2 is t = 0.2. Applied once to the test set, it raises the Pathological recall from 0.909 to 0.955 (42 instead of 40 of 44), and no pathological recording is called Normal any more. The cost is 13 instead of 1 false alarms for Pathological and a lower Suspect recall (0.630 instead of 0.712).

*Figure 5: ROC and precision–recall curves (`images/results_roc_pr_curves.png`).*
*Figure 6: Recall and precision of the Pathological class by threshold (`images/results_threshold_tuning.png`).*

### 4.5 Subgroups

The data contain no patient information, so a check by age or other patient groups is not possible. Groups defined by signal features show:

- **High baseline heart rate:** for `LB` > 140 bpm, Pathological recall is lowest (0.70, 7 of 10), possibly because pathological traces with a high baseline resemble suspect ones.
- **No contractions vs contractions:** Suspect recall is higher without contractions (`UC` = 0: 0.85) than with contractions (0.63).
- **`MLTV` = 0:** all 14 pathological recordings with `MLTV` = 0 are found, which supports the concern that the model may rely on this possibly artefactual zero.

All subgroup numbers rest on very few recordings and are less certain than the overall results.

## 5. Limitations and possible harms

- **One dataset, one software, one country.** All recordings were processed with SisPorto in Portugal. Other devices, software versions and populations can produce different feature values.
- **No patient information.** We could not check whether the model works equally well for different groups of women or pregnancies.
- **Possibly several recordings per pregnancy.** If so, the random split can put recordings of the same pregnancy into both sets and the test results are too optimistic.
- **The label is an expert opinion, not an outcome.** The model learns to imitate three obstetricians and was never checked against what happened to the baby (e.g. pH, Apgar). Two pairs of recordings with identical features but different labels show that the labels contain noise.
- **Small numbers for the rare classes.** See the bootstrap intervals.
- **The Suspect class is detected worst.** About 3 in 10 suspect recordings are missed. These are borderline cases, where experts also disagree most.
- **An unclear feature.** 40 % of the Pathological recordings have `MLTV` = 0, possibly a software artefact that the model may use.

**What could go wrong in practice?**

- A false negative (Pathological predicted as Normal) could delay a necessary intervention.
- A false alarm can lead to unnecessary interventions and anxiety.
- Staff may trust a confident-looking output too much (automation bias).
- The model can silently get worse when the device, software or population changes.

Before any real use, the model would need:

- validation on other hospitals and a prospective study
- outcome-based labels
- calibration and subgroup checks with patient information
- a clinical evaluation
- regulatory approval

## 6. Conclusion

On this dataset, tree-based models reproduce the experts' CTG reading well:

- The random forest reaches a cross-validated macro-F1 of 0.89.
- The tree and the forests find about 9 in 10 pathological test recordings, where the majority-class baseline finds none despite 78 % accuracy.
- The Suspect class remains the main weakness.
- Class weights did not improve the forest. A lower decision threshold is a more direct way to reduce missed pathological recordings, at the cost of more false alarms.
- A single depth-5 tree is almost as good for the Pathological class and its rules can be read, which may matter for clinical acceptance.

Future work:

- data from other hospitals with patient information
- grouping recordings by pregnancy
- outcome labels
- a calibrated probability output instead of a hard class

## 7. Contributions

Both members commit from their own GitHub accounts (5 commits each); the division below matches the commit history and Section 9 of the notebook.

| Member | Responsibilities | Notebook sections / files | Approx. share |
|---|---|---|---|
| Feyza Karapehlivan (@feyzakrp) | Repository set-up, problem and data note, data loading, preparation code, evaluation, limitations, README | §1–§3, §5, §7, §8 | ~50 % (5 of 10 commits) |
| Furkan Güneş (@Gnsfurkan) | Dependencies, exploratory analysis, running the preparation, models, cross-validation, Weka cross-check, final clean run, report, video | §4, §5, §6, §7, §9–§11 | ~50 % (5 of 10 commits) |

## 8. External code, libraries and AI tools

- **Libraries:** pandas, NumPy, scikit-learn, matplotlib, seaborn and `ucimlrepo` (versions in `requirements.txt`), plus Weka 3.9.6.
- **Claude (Claude Code, Anthropic):** used by Furkan Güneş as a helper, as described in Section 10 of the notebook: consistency review, clean re-run, short interpretation comments in Section 7, source-based facts in Sections 2 and 8, this report draft and the contribution tables. All numbers come from the executed notebook code.

## References

- Ayres de Campos, D., Bernardes, J., Garrido, A., Marques de Sá, J., Pereira Leite, L. (2000). SisPorto 2.0: A Program for Automated Analysis of Cardiotocograms. *Journal of Maternal-Fetal Medicine* 9(5):311–318.
- Hall, M., Frank, E., Holmes, G., Pfahringer, B., Reutemann, P., Witten, I. H. (2009). The WEKA Data Mining Software: An Update. *SIGKDD Explorations* 11(1):10–18.
- UCI Machine Learning Repository: Cardiotocography (dataset 193), CC BY 4.0. https://archive.ics.uci.edu/dataset/193/cardiotocography
- scikit-learn documentation: https://scikit-learn.org/stable/
