# eval_utils.py — fonctions communes d'évaluation et de sauvegarde
import os
import sys
import json
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, confusion_matrix, roc_curve,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize


# ── Binaire ───────────────────────────────────────────────────────────────────

def compute_full_metrics(y_true, y_pred, y_score):
    """Tous les métriques binaires : classification + IDS-spécifiques."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    tpr   = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr   = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    far   = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fdr   = fp / (fp + tp) if (fp + tp) > 0 else 0.0
    gmean = (tpr * tnr) ** 0.5

    try: auc_roc = float(roc_auc_score(y_true, y_score))
    except: auc_roc = float("nan")
    try: auprc = float(average_precision_score(y_true, y_score))
    except: auprc = float("nan")

    return {
        "accuracy":     float(accuracy_score(y_true, y_pred)),
        "precision":    float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":       float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":           float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1":     float(f1_score(y_true, y_pred, average="macro",    zero_division=0)),
        "weighted_f1":  float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "auc_roc":      auc_roc,
        "auprc":        auprc,
        "mcc":          float(matthews_corrcoef(y_true, y_pred)),
        "bal_acc":      float(balanced_accuracy_score(y_true, y_pred)),
        "g_mean":       float(gmean),
        "far":          float(far),
        "idr":          float(tpr),
        "fdr":          float(fdr),
        "n_benign":     int((y_true == 0).sum()),
        "n_attack":     int((y_true == 1).sum()),
        "n_total":      int(len(y_true)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "confusion_matrix": cm.tolist(),
    }


# ── Multiclasse ───────────────────────────────────────────────────────────────

def compute_mc_metrics_full(y_true, y_pred, y_score,
                             benign_cls: int = 2,
                             class_names: list = None):
    """
    Métriques multiclasse complètes :
      - macro/weighted F1, MCC, BAcc, AUC-ROC, AUPRC
      - FAR / G-mean (binarisé autour de benign_cls)
      - IDR / FDR (binarisé)
      - Par classe : precision, recall, F1
      - Confusion matrix complète
      - Comptages n_test, n_benign, n_attack
    """
    n_classes = y_score.shape[1] if y_score.ndim == 2 else len(np.unique(y_true))
    present   = sorted(np.unique(y_true).tolist())

    # ── Classification globale ────────────────────────────────────────────────
    macro_f1    = float(f1_score(y_true, y_pred, average='macro',    zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    acc         = float(accuracy_score(y_true, y_pred))
    mcc         = float(matthews_corrcoef(y_true, y_pred))
    bal_acc     = float(balanced_accuracy_score(y_true, y_pred))

    try:
        auc_roc = float(roc_auc_score(y_true, y_score, multi_class='ovr', average='macro'))
    except Exception:
        auc_roc = float('nan')

    try:
        y_bin  = label_binarize(y_true, classes=present)
        n_col  = min(y_bin.shape[1], y_score.shape[1])
        auprc_macro = float(average_precision_score(y_bin[:, :n_col],
                                                    y_score[:, :n_col],
                                                    average='macro'))
    except Exception:
        auprc_macro = float('nan')

    # ── Par classe ────────────────────────────────────────────────────────────
    prec_arr, rec_arr, f1_arr, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0)

    per_class = {}
    for i, cls_idx in enumerate(present):
        name = class_names[cls_idx] if class_names and cls_idx < len(class_names) else str(cls_idx)
        per_class[name] = {
            "precision": round(float(prec_arr[i]), 6),
            "recall":    round(float(rec_arr[i]),  6),
            "f1":        round(float(f1_arr[i]),   6),
            "n":         int((y_true == cls_idx).sum()),
        }

    # ── Binarisation pour FAR / IDR / FDR / G-mean ───────────────────────────
    yb_t = (y_true != benign_cls).astype(int)
    yb_p = (y_pred != benign_cls).astype(int)
    try:
        cm_bin = confusion_matrix(yb_t, yb_p, labels=[0, 1])
        tn, fp, fn, tp_ = cm_bin.ravel()
        far   = float(fp / (fp + tn))   if (fp + tn) > 0  else 0.0
        idr   = float(tp_ / (tp_ + fn)) if (tp_ + fn) > 0 else 0.0
        fdr   = float(fp / (fp + tp_))  if (fp + tp_) > 0 else 0.0
        spec  = float(tn / (tn + fp))   if (tn + fp) > 0  else 0.0
        gmean = float(np.sqrt(idr * spec))
    except Exception:
        far = idr = fdr = gmean = float('nan')
        tn = fp = fn = tp_ = 0

    # ── Confusion matrix multiclasse ──────────────────────────────────────────
    cm_mc = confusion_matrix(y_true, y_pred, labels=present).tolist()

    return {
        "macro_f1":    macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy":    acc,
        "mcc":         mcc,
        "bal_acc":     bal_acc,
        "auc_roc":     auc_roc,
        "auprc_macro": auprc_macro,
        "far":         far,
        "gmean":       gmean,
        "idr":         idr,
        "fdr":         fdr,
        "n_test":      int(len(y_true)),
        "n_benign":    int((y_true == benign_cls).sum()),
        "n_attack":    int((y_true != benign_cls).sum()),
        "per_class":   per_class,
        "confusion_matrix": cm_mc,
        "confusion_labels": [class_names[c] if class_names and c < len(class_names)
                             else str(c) for c in present],
    }


# ── Séparabilité des embeddings ───────────────────────────────────────────────

def compute_clustering_metrics(emb, labels, max_samples=8000, seed=0):
    """Silhouette / DBI / CHI + IDR-ratio / FDR-ratio sur les embeddings."""
    from sklearn.metrics import (
        silhouette_score, davies_bouldin_score, calinski_harabasz_score
    )
    emb    = np.array(emb, dtype=np.float32)
    labels = np.array(labels)

    n = len(labels)
    if n > max_samples:
        rng  = np.random.RandomState(seed)
        idx  = rng.choice(n, max_samples, replace=False)
        emb, labels = emb[idx], labels[idx]

    uniq = np.unique(labels)
    if len(uniq) < 2:
        return {"silhouette": float("nan"), "dbi": float("nan"),
                "chi": float("nan"), "idr": float("nan"), "fdr": float("nan")}

    try:    sil = float(silhouette_score(emb, labels, metric="euclidean"))
    except: sil = float("nan")
    try:    dbi = float(davies_bouldin_score(emb, labels))
    except: dbi = float("nan")
    try:    chi = float(calinski_harabasz_score(emb, labels))
    except: chi = float("nan")

    # IDR-ratio = intra-class distance / inter-class distance (lower = better separated)
    try:
        from sklearn.metrics import pairwise_distances
        intra, inter = [], []
        for c in uniq:
            mask = labels == c
            if mask.sum() < 2: continue
            d = pairwise_distances(emb[mask], metric="euclidean")
            np.fill_diagonal(d, np.nan)
            intra.append(float(np.nanmean(d)))
        for i, ci in enumerate(uniq):
            for cj in uniq[i+1:]:
                d = pairwise_distances(emb[labels==ci], emb[labels==cj], metric="euclidean")
                inter.append(float(d.mean()))
        idr_ratio = float(np.mean(intra) / np.mean(inter)) if inter else float("nan")
        fdr_ratio = 1.0 - idr_ratio if not np.isnan(idr_ratio) else float("nan")
    except Exception:
        idr_ratio = fdr_ratio = float("nan")

    return {"silhouette": sil, "dbi": dbi, "chi": chi,
            "idr": idr_ratio, "fdr": fdr_ratio}


# ── Visualisations ────────────────────────────────────────────────────────────

def save_tsne(emb, labels, path,
              class_names=None, title="t-SNE", max_samples=5000, seed=42,
              perplexity=30):
    """Génère et sauvegarde un plot t-SNE des embeddings."""
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    emb    = np.array(emb, dtype=np.float32)
    labels = np.array(labels)

    if len(emb) > max_samples:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(emb), max_samples, replace=False)
        emb, labels = emb[idx], labels[idx]

    emb_sc = StandardScaler().fit_transform(emb)
    tsne_kwargs = dict(n_components=2, perplexity=min(perplexity, len(emb)-1),
                       random_state=seed)
    import sklearn
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 2):
        tsne_kwargs["max_iter"] = 1000
    else:
        tsne_kwargs["n_iter"] = 1000
    tsne = TSNE(**tsne_kwargs)
    proj   = tsne.fit_transform(emb_sc)

    classes = sorted(np.unique(labels).tolist())
    cmap    = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, c in enumerate(classes):
        mask = labels == c
        name = (class_names[c] if class_names and c < len(class_names) else str(c))
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   c=[cmap(i % 20)], label=name,
                   s=6, alpha=0.6, linewidths=0)

    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=7, loc="best",
              ncol=max(1, len(classes)//8))
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc_curve(y_true, y_score, path, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    try: auc = roc_auc_score(y_true, y_score)
    except: auc = float("nan")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=1.5, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(title); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_loss_curve(history, path, loss_key="loss", val_key=None, title="Loss/Metric"):
    epochs = [h.get("epoch", i+1) for i, h in enumerate(history)]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if loss_key in history[0]:
        ax.plot(epochs, [h[loss_key] for h in history], lw=1.4, label="train loss")
    if val_key and val_key in history[0]:
        ax2 = ax.twinx()
        ax2.plot(epochs, [h[val_key] for h in history], lw=1.4,
                 linestyle="--", color="tab:orange", label=val_key)
        ax2.set_ylabel(val_key, color="tab:orange")
        ax2.legend(loc="center right")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(title); ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_confusion_heatmap(cm, labels, path, title="Confusion Matrix"):
    import matplotlib.ticker as ticker
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(max(5, len(labels)*0.8), max(4, len(labels)*0.7)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── I/O ───────────────────────────────────────────────────────────────────────

def save_checkpoint(state_dict, path):
    torch.save(state_dict, path)


def save_predictions(path, y_pred, y_true, y_score,
                     embeddings=None, logits=None):
    """Sauvegarde predictions + embeddings + logits (tout ce qui est fourni)."""
    kwargs = {
        "y_pred":  np.array(y_pred,  dtype=np.int32),
        "y_true":  np.array(y_true,  dtype=np.int32),
        "y_score": np.array(y_score, dtype=np.float32),
    }
    if embeddings is not None:
        kwargs["embeddings"] = np.array(embeddings, dtype=np.float32)
    if logits is not None:
        kwargs["logits"] = np.array(logits, dtype=np.float32)
    np.savez_compressed(path, **kwargs)


def save_all_artifacts(out_dir, seed, method, dataset,
                       y_pred, y_true, y_score, embeddings,
                       metrics_dict, extra_meta=None,
                       logits=None, history=None,
                       class_names=None, benign_cls=2,
                       tsne_max_samples=5000,
                       skip_tsne=False):
    """
    Sauvegarde TOUT en un appel :
      - metrics.json (métriques complètes + séparabilité)
      - predictions.npz (y_pred, y_true, y_score, embeddings, logits si fournis)
      - tsne.png
      - confusion_matrix.png
      - loss_curve.png (si history fourni)
    """
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Séparabilité (toujours calculée) ─────────────────────────────────────
    print(f"    [artifacts] Computing separability...", flush=True)
    sep = compute_clustering_metrics(embeddings, y_true)
    metrics_dict.update(sep)

    # ── JSON ─────────────────────────────────────────────────────────────────
    record = {
        "method":  method, "dataset": dataset, "seed": seed,
        "metrics": metrics_dict,
    }
    if extra_meta:
        record.update(extra_meta)
    if history:
        record["history"] = history
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=float)
    print(f"    [artifacts] metrics.json saved", flush=True)

    # ── predictions.npz (y_pred, y_true, y_score, embeddings, logits) ────────
    save_predictions(out_dir / "predictions.npz",
                     y_pred, y_true, y_score, embeddings, logits)
    print(f"    [artifacts] predictions.npz saved", flush=True)

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    if not skip_tsne:
        try:
            print(f"    [artifacts] Generating t-SNE...", flush=True)
            save_tsne(embeddings, y_true,
                      path=out_dir / "tsne.png",
                      class_names=class_names,
                      title=f"t-SNE — {method} seed={seed}",
                      max_samples=tsne_max_samples)
            print(f"    [artifacts] tsne.png saved", flush=True)
        except Exception as e:
            print(f"    [artifacts] WARN tsne: {e}", flush=True)

    # ── Confusion matrix heatmap ──────────────────────────────────────────────
    try:
        cm = metrics_dict.get("confusion_matrix")
        cm_labels = metrics_dict.get("confusion_labels")
        if cm is not None and cm_labels is not None:
            save_confusion_heatmap(cm, cm_labels,
                                   path=out_dir / "confusion_matrix.png",
                                   title=f"Confusion — {method} seed={seed}")
            print(f"    [artifacts] confusion_matrix.png saved", flush=True)
    except Exception as e:
        print(f"    [artifacts] WARN confusion heatmap: {e}", flush=True)

    # ── Loss/val curve ────────────────────────────────────────────────────────
    if history:
        try:
            loss_key = "loss" if "loss" in history[0] else None
            val_key  = next((k for k in ("val_macro_f1", "val_f1", "val_loss")
                             if k in history[0]), None)
            if loss_key or val_key:
                save_loss_curve(history,
                                path=out_dir / "loss_curve.png",
                                loss_key=loss_key or "",
                                val_key=val_key,
                                title=f"Training — {method} seed={seed}")
                print(f"    [artifacts] loss_curve.png saved", flush=True)
        except Exception as e:
            print(f"    [artifacts] WARN loss curve: {e}", flush=True)

    print(f"    [artifacts] ALL done -> {out_dir}", flush=True)
