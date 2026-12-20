# Fatigue: evaluation report

5 folds; every one of 28 people is tested exactly once, by a model that never saw them (41,793 test images in total).

## Mean ± standard deviation across folds

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| Accuracy | 0.5745 | 0.1536 | 0.3581 | 0.7853 |
| Balanced accuracy | 0.5672 | 0.1635 | 0.3305 | 0.7896 |
| Macro-F1 | 0.5570 | 0.1680 | 0.3127 | 0.7838 |
| ROC-AUC (macro) | 0.5862 | 0.2262 | 0.2313 | 0.8380 |
| Cohen's kappa | 0.1320 | 0.3299 | -0.3507 | 0.5740 |
| Expected calibration error | 0.1667 | 0.1357 | 0.0043 | 0.3792 |
| Clip accuracy | 0.5246 | 0.1670 | 0.3000 | 0.7500 |
| Clip macro-F1 | 0.5027 | 0.1722 | 0.2929 | 0.7483 |

## Pooled over all folds (per class)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Not fatigued | 0.5791 | 0.5517 | 0.5651 | 19445 |
| Fatigued | 0.6253 | 0.6511 | 0.6379 | 22348 |

## Figures

![0_cv_per_fold](0_cv_per_fold.png)
![2_confusion_matrix](2_confusion_matrix.png)
![3_roc_curves](3_roc_curves.png)
![4_pr_curves](4_pr_curves.png)
![5_per_class_metrics](5_per_class_metrics.png)
![6_reliability](6_reliability.png)
