# Stress: evaluation report

5 folds; every one of 83 people is tested exactly once, by a model that never saw them (83 test images in total).

## Mean ± standard deviation across folds

| Metric | Mean | Std | Min | Max |
|---|---|---|---|---|
| Accuracy | 0.5419 | 0.0824 | 0.4375 | 0.6250 |
| Balanced accuracy | 0.5417 | 0.0983 | 0.4206 | 0.6349 |
| Macro-F1 | 0.5110 | 0.1019 | 0.3953 | 0.6250 |
| ROC-AUC (macro) | 0.6250 | 0.1993 | 0.3175 | 0.8056 |
| Cohen's kappa | 0.0782 | 0.1943 | -0.1613 | 0.2615 |
| Expected calibration error | 0.0981 | 0.0302 | 0.0573 | 0.1384 |

## Pooled over all folds (per class)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Not stressed | 0.5854 | 0.5333 | 0.5581 | 45 |
| Stressed | 0.5 | 0.5526 | 0.525 | 38 |

## Figures

![0_cv_per_fold](0_cv_per_fold.png)
![2_confusion_matrix](2_confusion_matrix.png)
![3_roc_curves](3_roc_curves.png)
![4_pr_curves](4_pr_curves.png)
![5_per_class_metrics](5_per_class_metrics.png)
![6_reliability](6_reliability.png)
