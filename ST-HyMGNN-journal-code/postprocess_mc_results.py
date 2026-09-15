# -*- coding: utf-8 -*-
"""
postprocess_mc_results.py
==========================
Post-traitement des résultats MC : génère pour chaque run terminé :
  - classification_report.csv   (per-class P/R/F1/support)
  - confusion_matrix.png        (heatmap normalisée)
  - per_class_f1.csv            (F1 par classe, toutes seeds)

Et en global (à la racine results/) :
  - mc_summary_all.csv          (une ligne par dataset/method/seed)
  - mc_ranking.csv              (agrégé sur les seeds, classé par macro_f1)

Usage:
    python postprocess_mc_results.py
    python postprocess_mc_results.py --results-dir /path/to/st-hymgnn/results
    python postprocess_mc_results.py --force          # re-génère même si déjà fait
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _load_json(p: Path):
    with open(p) as f:
        return json.load(f)


def _safe_cm(metrics: dict):
    cm  = np.array(metrics.get("confusion_matrix", []))
    lbl = metrics.get("confusion_labels", None)
    return cm, lbl


def _plot_cm(cm: np.ndarray, labels, out_png: Path, title: str = ""):
    if cm.size == 0:
        return
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 0.8 + 1),
                                    max(4, len(labels) * 0.7 + 1)))
    row_sum = cm.sum(axis=1, keepdims=True).clip(1)
    cm_norm = cm / row_sum

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if labels:
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center", fontsize=6,
                    color="white" if cm_norm[i, j] > thresh else "black")

    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    if title:
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _clf_report_csv(metrics: dict, out_csv: Path):
    pc = metrics.get("per_class", {})
    if not pc:
        return
    rows = []
    for cls_name, vals in pc.items():
        rows.append({
            "class": cls_name,
            "precision": vals.get("precision", float("nan")),
            "recall":    vals.get("recall",    float("nan")),
            "f1":        vals.get("f1",        float("nan")),
            "support":   vals.get("n",         0),
        })
    df = pd.DataFrame(rows)
    # Ajouter lignes macro/weighted depuis metrics
    df = pd.concat([df, pd.DataFrame([{
        "class": "macro avg",
        "precision": float("nan"), "recall": float("nan"),
        "f1": metrics.get("macro_f1", float("nan")), "support": metrics.get("n_test", 0),
    }, {
        "class": "weighted avg",
        "precision": float("nan"), "recall": float("nan"),
        "f1": metrics.get("weighted_f1", float("nan")), "support": metrics.get("n_test", 0),
    }])], ignore_index=True)
    df.to_csv(out_csv, index=False, float_format="%.6f")


def _summary_row(ds_key: str, method: str, seed: int, metrics: dict) -> dict:
    return {
        "dataset":      ds_key,
        "method":       method,
        "seed":         seed,
        "macro_f1":     metrics.get("macro_f1",    float("nan")),
        "weighted_f1":  metrics.get("weighted_f1", float("nan")),
        "accuracy":     metrics.get("accuracy",    float("nan")),
        "mcc":          metrics.get("mcc",         float("nan")),
        "bal_acc":      metrics.get("bal_acc",     float("nan")),
        "auc_roc":      metrics.get("auc_roc",     float("nan")),
        "auprc_macro":  metrics.get("auprc_macro", float("nan")),
        "far":          metrics.get("far",         float("nan")),
        "gmean":        metrics.get("gmean",       float("nan")),
        "idr":          metrics.get("idr",         float("nan")),
        "n_test":       metrics.get("n_test",      0),
        "n_benign":     metrics.get("n_benign",    0),
        "n_attack":     metrics.get("n_attack",    0),
    }


def _embedding_metrics(npz_path: Path, seed: int, out_csv: Path):
    """Silhouette / DBI / CHI si embeddings disponibles."""
    if not npz_path.exists():
        return
    data = np.load(str(npz_path), allow_pickle=True)
    if "embeddings" not in data:
        return
    emb    = data["embeddings"]
    labels = data.get("y_true", None)
    if labels is None or len(np.unique(labels)) < 2:
        return
    try:
        from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
        n = min(len(emb), 8000)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(emb), n, replace=False) if len(emb) > n else np.arange(len(emb))
        sil = float(silhouette_score(emb[idx], labels[idx], metric="cosine"))
        dbi = float(davies_bouldin_score(emb[idx], labels[idx]))
        chi = float(calinski_harabasz_score(emb[idx], labels[idx]))
        pd.DataFrame([{"seed": seed, "silhouette": sil, "dbi": dbi, "chi": chi}])\
          .to_csv(out_csv, index=False, float_format="%.6f")
    except Exception as e:
        print(f"    [emb] skip ({e})")


# ── Scan d'un répertoire de résultats MC ──────────────────────────────────────

MC_SUFFIXES = ("_mc", "_mc_cw", "_mc_rebalanced", "_multiclass", "_sup_mc")


def is_mc_dir(name: str) -> bool:
    return any(name.endswith(s) for s in MC_SUFFIXES)


def process_all(results_dir: Path, force: bool = False):
    results_dir = results_dir.resolve()
    all_rows = []
    n_done = 0

    for version_dir in sorted(results_dir.iterdir()):
        if not version_dir.is_dir() or version_dir.name.startswith("."):
            continue
        for ds_dir in sorted(version_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            ds_key = f"{ds_dir.name}_{version_dir.name}"  # e.g. bot_v3

            for method_dir in sorted(ds_dir.iterdir()):
                if not method_dir.is_dir() or not is_mc_dir(method_dir.name):
                    continue
                method = method_dir.name

                seed_rows_pc = []
                for seed_dir in sorted(method_dir.iterdir()):
                    if not seed_dir.is_dir() or not seed_dir.name.startswith("seed"):
                        continue
                    metrics_path = seed_dir / "metrics.json"
                    if not metrics_path.exists():
                        continue

                    try:
                        seed = int(seed_dir.name.replace("seed", ""))
                    except ValueError:
                        seed = -1

                    metrics = _load_json(metrics_path)

                    # ── Per-dir artifacts ──────────────────────────────────────

                    clf_csv = seed_dir / "classification_report.csv"
                    cm_png  = seed_dir / "confusion_matrix.png"
                    emb_csv = seed_dir / "embedding_metrics.csv"
                    npz_p   = seed_dir / "predictions.npz"

                    if force or not clf_csv.exists():
                        _clf_report_csv(metrics, clf_csv)

                    if force or not cm_png.exists():
                        cm, lbl = _safe_cm(metrics)
                        if cm.size > 0:
                            title = f"{ds_key} | {method} | seed{seed}"
                            _plot_cm(cm, lbl or [], cm_png, title)

                    if force or not emb_csv.exists():
                        _embedding_metrics(npz_p, seed, emb_csv)

                    all_rows.append(_summary_row(ds_key, method, seed, metrics))

                    # Collect per-class F1 for this seed
                    pc = metrics.get("per_class", {})
                    for cls_name, vals in pc.items():
                        seed_rows_pc.append({
                            "dataset": ds_key, "method": method,
                            "seed": seed, "class": cls_name,
                            "f1": vals.get("f1", float("nan")),
                            "recall": vals.get("recall", float("nan")),
                            "precision": vals.get("precision", float("nan")),
                            "support": vals.get("n", 0),
                        })
                    n_done += 1

                # ── per_class_f1.csv (toutes seeds agrégées) ──────────────────
                if seed_rows_pc:
                    pc_df = pd.DataFrame(seed_rows_pc)
                    pc_out = method_dir / "per_class_f1.csv"
                    if force or not pc_out.exists():
                        pc_df.to_csv(pc_out, index=False, float_format="%.6f")

    print(f"\nTraité {n_done} runs MC.")

    if not all_rows:
        print("Aucun résultat MC trouvé.")
        return

    summary_df = pd.DataFrame(all_rows)
    out_summary = results_dir / "mc_summary_all.csv"
    summary_df.to_csv(out_summary, index=False, float_format="%.6f")
    print(f"Écrit: {out_summary}  ({len(summary_df)} lignes)")

    # ── Ranking agrégé (mean ± std sur seeds) ────────────────────────────────
    key_metrics = ["macro_f1", "weighted_f1", "mcc", "bal_acc",
                   "auc_roc", "auprc_macro", "far", "gmean", "idr"]
    grp = summary_df.groupby(["dataset", "method"])

    rank_rows = []
    for (ds, mth), sub in grp:
        row = {"dataset": ds, "method": mth, "n_seeds": len(sub)}
        for m in key_metrics:
            vals = sub[m].dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{m}_std"]  = float(vals.std())  if len(vals) > 1 else 0.0
        rank_rows.append(row)

    rank_df = pd.DataFrame(rank_rows)
    rank_df = rank_df.sort_values(["dataset", "macro_f1_mean"], ascending=[True, False])
    out_rank = results_dir / "mc_ranking.csv"
    rank_df.to_csv(out_rank, index=False, float_format="%.6f")
    print(f"Écrit: {out_rank}  ({len(rank_df)} lignes)")

    # Affichage console du top-3 par dataset
    print("\n── Top-3 par dataset (macro_f1 mean) ──────────────────────────────")
    for ds, sub in rank_df.groupby("dataset"):
        top = sub.nlargest(3, "macro_f1_mean")[["method", "macro_f1_mean", "macro_f1_std",
                                                 "mcc_mean", "gmean_mean"]]
        print(f"\n  {ds}:")
        print(top.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--results-dir", default=None,
                    help="Chemin vers results/. Défaut: ./results")
    pa.add_argument("--force", action="store_true",
                    help="Re-génère même si les fichiers existent déjà")
    args = pa.parse_args()

    base = Path(__file__).parent
    results_dir = Path(args.results_dir) if args.results_dir else base / "results"

    if not results_dir.exists():
        print(f"[ERR] results_dir introuvable: {results_dir}")
        return

    print(f"Scan: {results_dir}")
    process_all(results_dir, force=args.force)


if __name__ == "__main__":
    main()
