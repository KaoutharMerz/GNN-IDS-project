"""
metrics.py — Toutes les métriques demandées par Hirad + Prof. Zakaria
=====================================================================
Métriques de classification :
  - Weighted F1, Macro F1, Accuracy, Balanced Accuracy
  - Per-class : F1, Precision, Recall, AUPRC
  - FAR / FPR sur le trafic bénin (classe 0)
  - MCC (Matthews Correlation Coefficient)
  - G-Mean
  - F-beta (beta=0.5 et beta=2)
  - AUPRC globale

Métriques de séparabilité des embeddings (valorisent notre SSL+HNM) :
  - FDR  : Fisher's Discriminant Ratio  (↑ = mieux séparé)
  - SIL  : Silhouette Score             (↑ = clusters compacts, [-1,1])
  - DBI  : Davies-Bouldin Index         (↓ = clusters bien séparés)
  - CHI  : Calinski-Harabasz Score      (↑ = clusters bien définis)
  - IDR  : Inter/Intra-class Distance Ratio (↑ = classes loin, intra proche)

  Ces métriques montrent que nos embeddings SSL sont mieux structurés
  que les représentations DIDS-MFL → avantage quantifiable de NT-Xent+HNM.

Autre :
  - Confusion matrix
  - Sauvegarde des prédictions brutes (logits, probs, preds, true)
"""
from __future__ import annotations
import numpy as np
import os
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    balanced_accuracy_score, matthews_corrcoef,
    classification_report, confusion_matrix,
    average_precision_score, precision_recall_curve,
)
from sklearn.preprocessing import label_binarize


# ── Metrics computation ────────────────────────────────────────────────────────

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    embeddings: np.ndarray | None = None,
    class_names: list[str] | None = None,
) -> dict:
    """
    Calcule toutes les métriques pour une expérience.

    Args:
        y_true    : vraies classes (int array)
        y_pred    : classes prédites (int array)
        y_proba   : probabilités softmax [N, C] (optionnel)
        embeddings: embeddings [N, D] pour FDR (optionnel)
        class_names: noms des classes (optionnel)

    Returns:
        dict avec toutes les métriques
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    n_classes = len(classes)

    if class_names is None:
        class_names = [str(c) for c in classes]

    res = {}

    # ── Métriques globales ────────────────────────────────────────────────────
    res["accuracy"]          = float(accuracy_score(y_true, y_pred))
    res["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    res["f1_weighted"]       = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    res["f1_macro"]          = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    res["precision_weighted"]= float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    res["recall_weighted"]   = float(recall_score(y_true, y_pred, average="weighted",    zero_division=0))
    res["mcc"]               = float(matthews_corrcoef(y_true, y_pred))

    # ── F-beta ────────────────────────────────────────────────────────────────
    res["f_beta_0.5"] = float(_fbeta_weighted(y_true, y_pred, beta=0.5))
    res["f_beta_2"]   = float(_fbeta_weighted(y_true, y_pred, beta=2))

    # ── G-Mean ────────────────────────────────────────────────────────────────
    recalls_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    res["g_mean"] = float(np.prod(recalls_per_class) ** (1.0 / max(len(recalls_per_class), 1)))

    # ── FAR / FPR sur le trafic bénin (classe 0) ─────────────────────────────
    if 0 in classes:
        benign_mask = (y_true == 0)
        fp = int(((y_pred != 0) & benign_mask).sum())
        tn = int(((y_pred == 0) & benign_mask).sum())
        res["FAR_benign"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        res["FPR_benign"] = res["FAR_benign"]
    else:
        res["FAR_benign"] = None
        res["FPR_benign"] = None

    # ── Per-class metrics ─────────────────────────────────────────────────────
    prec_per  = precision_score(y_true, y_pred, average=None, zero_division=0, labels=classes)
    rec_per   = recall_score(   y_true, y_pred, average=None, zero_division=0, labels=classes)
    f1_per    = f1_score(       y_true, y_pred, average=None, zero_division=0, labels=classes)
    support   = np.array([(y_true == c).sum() for c in classes])

    res["per_class"] = {}
    for i, c in enumerate(classes):
        name = class_names[i] if i < len(class_names) else str(c)
        res["per_class"][str(c)] = {
            "name":      name,
            "f1":        float(f1_per[i]),
            "precision": float(prec_per[i]),
            "recall":    float(rec_per[i]),
            "support":   int(support[i]),
        }

    # ── ROC-AUC (papier DIDS-MFL Table I : F1 + AUC) ──────────────────────────
    res["roc_auc"] = None
    if y_proba is not None:
        from sklearn.metrics import roc_auc_score
        yp = np.asarray(y_proba)
        try:
            if n_classes == 2:
                prob_pos = yp[:, 1] if yp.ndim > 1 else yp
                res["roc_auc"] = float(roc_auc_score(y_true, prob_pos))
            else:
                res["roc_auc"] = float(roc_auc_score(y_true, yp, multi_class="ovr",
                                                     average="weighted", labels=classes))
        except Exception:
            res["roc_auc"] = None

    # ── AUPRC (si proba disponible) ───────────────────────────────────────────
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        # Global AUPRC (macro sur toutes les classes)
        if n_classes == 2:
            prob_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            res["auprc_global"] = float(average_precision_score(y_true, prob_pos))
        else:
            y_bin = label_binarize(y_true, classes=classes)
            if y_bin.shape[1] == 1:
                y_bin = np.hstack([1 - y_bin, y_bin])
            try:
                auprc_scores = []
                auprc_per = {}
                for i, c in enumerate(classes):
                    if y_proba.shape[1] > i:
                        ap = float(average_precision_score(y_bin[:, i], y_proba[:, i]))
                        auprc_scores.append(ap)
                        auprc_per[str(c)] = ap
                res["auprc_global"]   = float(np.mean(auprc_scores)) if auprc_scores else None
                res["auprc_per_class"] = auprc_per
            except Exception:
                res["auprc_global"]    = None
                res["auprc_per_class"] = {}
    else:
        res["auprc_global"]    = None
        res["auprc_per_class"] = {}

    # ── Métriques de séparabilité des embeddings ──────────────────────────────
    if embeddings is not None and len(embeddings) > 0:
        emb_metrics = compute_embedding_metrics(embeddings, y_true)
        res.update(emb_metrics)   # fdr, silhouette, dbi, chi, idr
    else:
        res["fdr"]       = None
        res["silhouette"]= None
        res["dbi"]       = None
        res["chi"]       = None
        res["idr"]       = None

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    res["confusion_matrix"] = cm.tolist()
    res["confusion_matrix_labels"] = [str(c) for c in classes]

    return res


def compute_fdr(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Fisher's Discriminant Ratio :
    FDR = between-class scatter / within-class scatter
    Plus FDR est grand, plus les classes sont séparables.
    """
    embeddings = np.asarray(embeddings, dtype=float)
    labels     = np.asarray(labels)
    classes    = np.unique(labels)

    overall_mean = embeddings.mean(axis=0)
    S_B = np.zeros((embeddings.shape[1], embeddings.shape[1]))  # between-class
    S_W = np.zeros_like(S_B)                                     # within-class

    for c in classes:
        mask = (labels == c)
        n_c  = mask.sum()
        if n_c < 2:
            continue
        mu_c = embeddings[mask].mean(axis=0)
        diff = (mu_c - overall_mean).reshape(-1, 1)
        S_B += n_c * (diff @ diff.T)
        centered = embeddings[mask] - mu_c
        S_W += centered.T @ centered

    # Trace ratio (scalaire)
    tr_sb = float(np.trace(S_B))
    tr_sw = float(np.trace(S_W))
    if tr_sw < 1e-10:
        return float("inf")
    return tr_sb / tr_sw


def compute_embedding_metrics(embeddings: np.ndarray, labels: np.ndarray,
                              max_samples: int = 10000) -> dict:
    """
    Calcule toutes les métriques de séparabilité des embeddings.

    Utilisées pour valoriser notre SSL+HNM : montrer que nos représentations
    sont mieux structurées que celles de DIDS-MFL.

    Args:
        embeddings  : [N, D] — représentations vectorielles (float)
        labels      : [N]    — vraies classes
        max_samples : limite pour éviter OOM sur très gros datasets

    Returns dict avec :
        fdr        : Fisher's Discriminant Ratio  (↑ = mieux)
        silhouette : Silhouette Score             (↑ = mieux, [-1,1])
        dbi        : Davies-Bouldin Index         (↓ = mieux)
        chi        : Calinski-Harabasz Score      (↑ = mieux)
        idr        : Inter/Intra Distance Ratio   (↑ = mieux)
    """
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

    emb = np.asarray(embeddings, dtype=np.float32)
    lbl = np.asarray(labels)

    # Sous-échantillonner si trop grand (Silhouette est O(N²))
    if len(emb) > max_samples:
        idx = np.random.choice(len(emb), max_samples, replace=False)
        emb_s, lbl_s = emb[idx], lbl[idx]
    else:
        emb_s, lbl_s = emb, lbl

    n_classes = len(np.unique(lbl_s))
    res = {}

    # ── FDR ──────────────────────────────────────────────────────────────────
    res["fdr"] = compute_fdr(emb_s, lbl_s)

    # Besoin d'au moins 2 classes pour les métriques de clustering
    if n_classes < 2:
        res["silhouette"] = None
        res["dbi"]        = None
        res["chi"]        = None
        res["idr"]        = None
        return res

    # ── Silhouette Score ─────────────────────────────────────────────────────
    # Mesure pour chaque point : (b - a) / max(a, b)
    # a = dist intra-cluster, b = dist min inter-cluster → [-1, 1]
    try:
        res["silhouette"] = float(silhouette_score(emb_s, lbl_s, metric="cosine"))
    except Exception:
        res["silhouette"] = None

    # ── Davies-Bouldin Index ─────────────────────────────────────────────────
    # Ratio moyen (diamètre_cluster_i + diamètre_cluster_j) / dist(centroid_i, centroid_j)
    # Plus bas = clusters plus compacts et bien séparés
    try:
        res["dbi"] = float(davies_bouldin_score(emb_s, lbl_s))
    except Exception:
        res["dbi"] = None

    # ── Calinski-Harabasz Score ───────────────────────────────────────────────
    # Ratio : (scatter inter-classe / scatter intra-classe) × (N-k)/(k-1)
    # Plus haut = clusters mieux définis
    try:
        res["chi"] = float(calinski_harabasz_score(emb_s, lbl_s))
    except Exception:
        res["chi"] = None

    # ── IDR — Inter/Intra-class Distance Ratio ────────────────────────────────
    # IDR = mean_inter_dist / mean_intra_dist
    # Plus haut = classes éloignées + individus proches de leur centroïde → meilleure séparabilité
    try:
        classes = np.unique(lbl_s)
        centroids = np.array([emb_s[lbl_s == c].mean(axis=0) for c in classes])

        # Distance intra : moyenne des distances point→centroïde de sa classe
        intra_dists = []
        for i, c in enumerate(classes):
            mask = (lbl_s == c)
            if mask.sum() < 2:
                continue
            d = np.linalg.norm(emb_s[mask] - centroids[i], axis=1)
            intra_dists.append(d.mean())
        mean_intra = float(np.mean(intra_dists)) if intra_dists else 1e-9

        # Distance inter : moyenne des distances centroïde↔centroïde (toutes paires)
        inter_dists = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                inter_dists.append(np.linalg.norm(centroids[i] - centroids[j]))
        mean_inter = float(np.mean(inter_dists)) if inter_dists else 0.0

        res["idr"] = float(mean_inter / max(mean_intra, 1e-9))
    except Exception:
        res["idr"] = None

    return res


def _fbeta_weighted(y_true, y_pred, beta=2):
    """F-beta pondéré par support."""
    from sklearn.metrics import fbeta_score
    try:
        return fbeta_score(y_true, y_pred, beta=beta, average="weighted", zero_division=0)
    except Exception:
        return 0.0


# ── Sauvegarde des prédictions brutes ─────────────────────────────────────────

def save_predictions(
    out_dir: str | Path,
    prefix: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    logits: np.ndarray | None = None,
):
    """
    Sauvegarde les prédictions brutes en fichiers .txt séparés.
    Convention demandée par Hirad : logits / probs / preds / true — chacun dans un fichier.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savetxt(out_dir / f"{prefix}_true.txt",  np.asarray(y_true),  fmt="%d")
    np.savetxt(out_dir / f"{prefix}_preds.txt", np.asarray(y_pred),  fmt="%d")

    if y_proba is not None:
        np.savetxt(out_dir / f"{prefix}_probs.txt", np.asarray(y_proba), fmt="%.6f")

    if logits is not None:
        np.savetxt(out_dir / f"{prefix}_logits.txt", np.asarray(logits), fmt="%.6f")

    print(f"  Prédictions sauvegardées → {out_dir}/{prefix}_*.txt")


def save_metrics_json(metrics: dict, path: str | Path):
    """Sauvegarde le dict métriques en JSON."""
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _serial(obj):
        if isinstance(obj, (np.floating, float)): return float(obj)
        if isinstance(obj, (np.integer, int)):    return int(obj)
        if isinstance(obj, np.ndarray):           return obj.tolist()
        if isinstance(obj, dict):  return {str(k): _serial(v) for k, v in obj.items()
                                           if not str(k).startswith("_")}
        if isinstance(obj, list):  return [_serial(x) for x in obj]
        return obj

    with open(path, "w", encoding="utf-8") as f:
        json.dump(_serial(metrics), f, indent=2, ensure_ascii=False)
    print(f"  Métriques sauvegardées → {path}")


def print_metrics_summary(metrics: dict, method_name: str = ""):
    """Affiche un résumé lisible des métriques."""
    print(f"\n  ── {method_name} ─────────────────────────────────")
    print(f"  Accuracy          : {metrics.get('accuracy', 'N/A'):.4f}")
    print(f"  Balanced Accuracy : {metrics.get('balanced_accuracy', 'N/A'):.4f}")
    print(f"  F1 Weighted       : {metrics.get('f1_weighted', 'N/A'):.4f}")
    print(f"  F1 Macro          : {metrics.get('f1_macro', 'N/A'):.4f}")
    print(f"  MCC               : {metrics.get('mcc', 'N/A'):.4f}")
    print(f"  G-Mean            : {metrics.get('g_mean', 'N/A'):.4f}")
    print(f"  F-beta (β=2)      : {metrics.get('f_beta_2', 'N/A'):.4f}")
    if metrics.get("FAR_benign") is not None:
        print(f"  FAR/FPR bénin     : {metrics['FAR_benign']:.4f}")
    if metrics.get("auprc_global") is not None:
        print(f"  AUPRC global      : {metrics['auprc_global']:.4f}")
    # ── Métriques de séparabilité des embeddings (SSL advantage) ─────────────
    emb_keys = [
        ("fdr",        "FDR  (Fisher ↑)   "),
        ("silhouette", "Silhouette (↑)    "),
        ("dbi",        "Davies-Bouldin (↓)"),
        ("chi",        "Calinski-Hab. (↑) "),
        ("idr",        "IDR  inter/intra↑ "),
    ]
    has_emb = any(metrics.get(k) is not None for k, _ in emb_keys)
    if has_emb:
        print(f"  ── Séparabilité embeddings ───────────────────────")
        for key, label in emb_keys:
            v = metrics.get(key)
            if v is not None:
                print(f"  {label}: {v:.4f}")
    print(f"  ── Per-class F1 ──────────────────────────────────")
    for cls, v in metrics.get("per_class", {}).items():
        bar = "█" * int(v["f1"] * 20)
        print(f"    Class {cls:>3} | F1={v['f1']:.3f} | P={v['precision']:.3f} | R={v['recall']:.3f} | n={v['support']:>5}  {bar}")
