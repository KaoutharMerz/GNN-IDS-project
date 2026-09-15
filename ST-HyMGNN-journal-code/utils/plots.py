# -*- coding: utf-8 -*-
"""
plots.py — Fonctions de visualisation pour la comparaison GraphIDS vs Notre Modele.
Genere : ROC curve, PR curve, Confusion matrix, t-SNE embeddings.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import inspect


def plot_roc(y_true, y_score, out_path, title="ROC Curve"):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_pr(y_true, y_score, out_path, title="Precision-Recall Curve"):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"AP = {ap:.4f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_confusion_matrix(cm, labels, out_path, title="Confusion Matrix", normalize=True):
    import matplotlib.colors as mcolors
    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fmt = ".2f"
    else:
        cm_plot = cm.astype(int)
        fmt = "d"
    n = len(labels)
    figsize = max(5, n * 0.7)
    fig, ax = plt.subplots(figsize=(figsize + 1, figsize))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues", vmin=0, vmax=1 if normalize else None)
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="True", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=max(6, 10 - n // 3))
    thresh = cm_plot.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = f"{cm_plot[i,j]:{fmt}}"
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if cm_plot[i, j] > thresh else "black",
                    fontsize=max(5, 9 - n // 4))
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_tsne(embeddings, labels, out_path, title="t-SNE Embeddings", max_samples=5000):
    from sklearn.manifold import TSNE
    emb = np.asarray(embeddings)
    lbl = np.asarray(labels)
    if len(emb) > max_samples:
        idx = np.random.choice(len(emb), max_samples, replace=False)
        emb, lbl = emb[idx], lbl[idx]
    tsne_kwargs = dict(n_components=2, random_state=42, perplexity=min(30, len(emb) - 1))
    # scikit-learn renamed n_iter to max_iter in recent versions.
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = 500
    else:
        tsne_kwargs["n_iter"] = 500
    tsne = TSNE(**tsne_kwargs)
    proj = tsne.fit_transform(emb.astype(np.float32))
    classes = np.unique(lbl)
    cmap = plt.cm.get_cmap("tab10", len(classes))
    fig, ax = plt.subplots(figsize=(8, 6))
    patches = []
    for i, c in enumerate(classes):
        mask = (lbl == c)
        ax.scatter(proj[mask, 0], proj[mask, 1], s=3, alpha=0.5,
                   color=cmap(i), rasterized=True)
        patches.append(mpatches.Patch(color=cmap(i), label=f"Class {c}"))
    ax.legend(handles=patches, markerscale=3, fontsize=8, loc="best")
    ax.set_title(title); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def save_clf_report(y_true, y_pred, out_path, target_names=None):
    from sklearn.metrics import classification_report
    report = classification_report(y_true, y_pred,
                                   target_names=target_names, zero_division=0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)


def save_all_plots(out_dir, y_true, y_pred, y_proba, embeddings=None,
                   labels_cm=None, title_prefix="", do_tsne=False):
    """Helper: genere tous les plots dans out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    classes = np.unique(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    labs = [str(c) for c in classes] if labels_cm is None else labels_cm
    plot_confusion_matrix(cm, labs, os.path.join(out_dir, "confusion_matrix.png"),
                          title=f"{title_prefix} Confusion Matrix")

    # ROC + PR (binary ou score pos si binaire)
    if y_proba is not None:
        yp = np.asarray(y_proba)
        if yp.ndim == 2 and yp.shape[1] == 2:
            score = yp[:, 1]
        elif yp.ndim == 1:
            score = yp
        else:
            score = None
        if score is not None:
            plot_roc(y_true, score, os.path.join(out_dir, "roc_curve.png"),
                     title=f"{title_prefix} ROC Curve")
            plot_pr(y_true, score, os.path.join(out_dir, "pr_curve.png"),
                    title=f"{title_prefix} PR Curve")

    # t-SNE (optionnel, lent)
    if do_tsne and embeddings is not None and len(embeddings) > 10:
        plot_tsne(embeddings, y_true, os.path.join(out_dir, "tsne.png"),
                  title=f"{title_prefix} t-SNE")

    # Classification report
    save_clf_report(y_true, y_pred, os.path.join(out_dir, "clf_report.txt"))
