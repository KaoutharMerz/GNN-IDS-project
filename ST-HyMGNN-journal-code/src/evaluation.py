from __future__ import annotations

import math
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

BINARY_COLUMNS = ("macro_f1", "weighted_f1", "auc_roc", "mcc", "auprc", "bal_acc", "gmean", "far")
MULTICLASS_COLUMNS = ("macro_f1", "weighted_f1", "bal_acc", "mcc", "auc_roc", "auprc_macro", "far", "gmean")


def format_mean_std(values, digits=4):
    values = np.asarray(values,dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return "--"
    mean = float(values.mean())
    if values.size == 1:
        return f"{mean:.{digits}f}"
    std = float(values.std(ddof=1))
    return f"{mean:.{digits}f}\u00b1{std:.{digits}f}"


def compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=2, class_names=None):
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    scores = np.asarray(y_score)
    if not len(true) or len(true) != len(pred) or scores.ndim != 2 or scores.shape[0] != len(true):
        raise ValueError("Expected nonempty labels and an N x C score matrix")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    if true.min() < 0 or true.max() >= scores.shape[1] or pred.min() < 0 or pred.max() >= scores.shape[1]:
        raise ValueError("Score columns must correspond to integer class IDs 0..C-1")
    present = np.unique(true)
    auc, ap = [], []
    for cls in present:
        target = (true == cls).astype(np.int64)
        ap.append(average_precision_score(target, scores[:, cls]))
        if target.min() != target.max():
            auc.append(roc_auc_score(target, scores[:, cls]))
    yt = (true != benign_cls).astype(np.int64)
    yp = (pred != benign_cls).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if fp + tn else math.nan
    idr = float(tp / (tp + fn)) if tp + fn else math.nan
    specificity = float(tn / (tn + fp)) if tn + fp else math.nan
    labels = np.union1d(true, pred)
    precision, recall, f1, _ = precision_recall_fscore_support(true, pred, labels=present, zero_division=0)
    names = class_names or [str(i) for i in range(scores.shape[1])]
    if len(names) < scores.shape[1]:
        raise ValueError("Class names must cover every score column")
    per_class = {names[c]: dict(precision=float(precision[i]), recall=float(recall[i]),
                              f1=float(f1[i]), n=int((true == c).sum())) for i, c in enumerate(present)}
    pr = float(np.mean(ap))
    gm = float(np.sqrt(idr * specificity))
    return dict(accuracy=float(accuracy_score(true, pred)),
                macro_f1=float(f1_score(true, pred, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(true, pred, average="weighted", zero_division=0)),
                bal_acc=float(balanced_accuracy_score(true, pred)),
                mcc=float(matthews_corrcoef(true, pred)),
                auc_roc=float(np.mean(auc)) if auc else math.nan,
                auprc_macro=pr, auprc=pr, far=far, idr=idr,
                fdr=float(fp / (fp + tp)) if fp + tp else math.nan,
                gmean=gm, g_mean=gm,
                n_test=len(true), n_benign=int((true == benign_cls).sum()),
                n_attack=int((true != benign_cls).sum()), per_class=per_class,
                confusion_matrix=confusion_matrix(true, pred, labels=labels).tolist(),
                confusion_labels=[names[c] for c in labels], observed_classes=present.tolist(),
                metric_protocol="observed-class macro OvR; FAR/G-Mean benign-vs-attack")
