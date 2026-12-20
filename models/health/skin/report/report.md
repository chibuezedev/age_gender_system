# Skin Condition: evaluation report

5 folds; every one of 1457 people is tested exactly once, by a model that never saw them (1,457 test images in total).

## Mean ± standard deviation across folds

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| Accuracy | 0.7227 | 0.0076 | 0.7148 | 0.7320 |
| Balanced accuracy | 0.7188 | 0.0129 | 0.7061 | 0.7377 |
| Macro-F1 | 0.7120 | 0.0115 | 0.6992 | 0.7297 |
| ROC-AUC (macro) | 0.9085 | 0.0033 | 0.9040 | 0.9125 |
| Cohen's kappa | 0.5873 | 0.0111 | 0.5743 | 0.6015 |
| Quadratic weighted kappa | 0.8100 | 0.0086 | 0.7986 | 0.8188 |
| Expected calibration error | 0.0646 | 0.0282 | 0.0295 | 0.0979 |

## Pooled over all folds (per class)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Mild | 0.7879 | 0.7324 | 0.7591 | 497 |
| Moderate | 0.725 | 0.7284 | 0.7267 | 637 |
| Severe | 0.5413 | 0.6344 | 0.5842 | 186 |
| Very severe | 0.781 | 0.781 | 0.781 | 137 |

## Figures

![0_cv_per_fold](0_cv_per_fold.png)
![2_confusion_matrix](2_confusion_matrix.png)
![3_roc_curves](3_roc_curves.png)
![4_pr_curves](4_pr_curves.png)
![5_per_class_metrics](5_per_class_metrics.png)
![6_reliability](6_reliability.png)
