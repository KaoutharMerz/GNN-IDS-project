# -*- coding: utf-8 -*-
"""
run_separability.py
====================
Calcule les métriques de séparabilité des embeddings pour tous les modèles :
  - Silhouette ↑
  - DBI (Davies-Bouldin Index) ↓
  - CHI (Calinski-Harabasz Index) ↑
  - IDR (Inter/Intra-class Distance Ratio) ↑
  - FDR (Fisher's Discriminant Ratio) ↑

Ces métriques correspondent à la TABLE III du papier DIDS.

Embeddings attendus :
  - ST-HyMGNN    : results/v2/{key}/our_supcon/seed{seed}/predictions.npz
                   + X_te.npy (si sauvegardé séparément)
  - DIDS-MFL     : on extrait Z depuis le modèle sauvegardé
  - GraphIDS     : extract_graphids_embeddings.py
  - DLGNN        : on extrait les logits comme proxy d'embeddings

Usage :
    python run_separability.py --method our_supcon --group B
    python run_separability.py --method all --datasets bot_v2 bot_v3
    python run_separability.py --method our_supcon dids_binary --group C
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

sys.path.insert(0, os.path.dirname(__file__))
from dids_setup import (
    DIDS_COMPAT, ADDITIONAL_V2, V3_DATASETS, RESULTS_DIR, WORKSPACE
)

METHODS = ["our_supcon", "dids_binary", "dids_multiclass", "graphids", "dlgnn"]


# ── Métriques de séparabilité ─────────────────────────────────────────────────

def fisher_discriminant_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """
    FDR = variance_inter / variance_intra
    (adapté au cas multiclasse : moyenne des FDR binaires classe vs reste)
    """
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    mu  = X.mean(axis=0)
    sb  = np.zeros((X.shape[1], X.shape[1]))
    sw  = np.zeros_like(sb)
    for c in classes:
        Xc   = X[y == c]
        muc  = Xc.mean(axis=0)
        nc   = len(Xc)
        diff = (muc - mu).reshape(-1, 1)
        sb  += nc * diff @ diff.T
        sw  += np.cov(Xc.T, ddof=1) * (nc - 1) if nc > 1 else 0
    trace_sw = np.trace(sw)
    trace_sb = np.trace(sb)
    if trace_sw < 1e-10:
        return float("nan")
    return float(trace_sb / trace_sw)


def inter_intra_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """
    IDR = dist_inter_class / dist_intra_class
    """
    classes = np.unique(y)
    centroids = {c: X[y == c].mean(axis=0) for c in classes}
    # Intra
    intra = []
    for c in classes:
        Xc = X[y == c]
        mu = centroids[c]
        intra.append(np.sqrt(((Xc - mu) ** 2).sum(axis=1)).mean())
    intra_mean = float(np.mean(intra))
    # Inter
    inter = []
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            if j > i:
                d = float(np.linalg.norm(centroids[ci] - centroids[cj]))
                inter.append(d)
    inter_mean = float(np.mean(inter)) if inter else 0.0
    if intra_mean < 1e-10:
        return float("nan")
    return inter_mean / intra_mean


def compute_separability(X: np.ndarray, y: np.ndarray, max_samples: int = 50_000) -> dict:
    """Calcule les 5 métriques de séparabilité."""
    if len(X) > max_samples:
        idx = np.random.choice(len(X), max_samples, replace=False)
        X, y = X[idx], y[idx]
    if len(np.unique(y)) < 2:
        return dict(silhouette=float("nan"), dbi=float("nan"),
                    chi=float("nan"), idr=float("nan"), fdr=float("nan"))
    try:    sil = float(silhouette_score(X, y, sample_size=min(len(X), 10000)))
    except: sil = float("nan")
    try:    dbi = float(davies_bouldin_score(X, y))
    except: dbi = float("nan")
    try:    chi = float(calinski_harabasz_score(X, y))
    except: chi = float("nan")
    try:    idr = inter_intra_ratio(X, y)
    except: idr = float("nan")
    try:    fdr = fisher_discriminant_ratio(X, y)
    except: fdr = float("nan")
    return dict(silhouette=sil, dbi=dbi, chi=chi, idr=idr, fdr=fdr)


# ── Loaders d'embeddings ─────────────────────────────────────────────────────

def load_our_supcon_embs(key: str, seed: int, grp: str) -> Optional[tuple]:
    """Charge embeddings ST-HyMGNN (plusieurs formats possibles)."""
    base   = RESULTS_DIR / grp / key / "our_supcon" / f"seed{seed}"
    x_path = base / "X_te.npy"
    p_path = base / "predictions.npz"
    if not p_path.exists():
        return None
    d = np.load(str(p_path), allow_pickle=False)
    y = d.get("y_true", d.get("y_np", None))
    # Priorité 1 : X_te.npy explicite (v2, dids_compat)
    if x_path.exists() and y is not None:
        return np.load(str(x_path)), y
    # Priorité 2 : 'embeddings' dans predictions.npz (v3)
    if "embeddings" in d and y is not None:
        return d["embeddings"], y
    # Fallback : proba softmax comme proxy
    if "y_score" in d and y is not None:
        sc = d["y_score"]
        if sc.ndim == 1: sc = sc.reshape(-1, 1)
        return sc, y
    return None


def load_dlgnn_embs(key: str, seed: int, grp: str) -> Optional[tuple]:
    """Charge les logits DLGNN comme proxy d'embeddings."""
    base = RESULTS_DIR / grp / key / "dlgnn" / f"seed{seed}"
    p_path = base / "predictions.npz"
    if p_path.exists():
        d = np.load(str(p_path))
        return d.get("logits", d.get("y_score", None)), d.get("y_true", None)
    return None


def run_one(key: str, cfg: dict, seed: int, method: str):
    """Calcule et sauvegarde les métriques de séparabilité pour un (dataset, seed, method)."""
    grp = "v3" if "v3" in key else "v2"
    print(f"  [{key}] {method} seed{seed}", flush=True)

    if method == "our_supcon":
        result = load_our_supcon_embs(key, seed, grp)
    elif method == "dlgnn":
        result = load_dlgnn_embs(key, seed, grp)
    else:
        # Pour DIDS / GraphIDS : attente de leur propre extraction d'embeddings
        base = RESULTS_DIR / grp / key / method / f"seed{seed}"
        p_path = base / "embeddings.npz"
        if p_path.exists():
            d = np.load(str(p_path))
            result = (d.get("embeddings"), d.get("y_true"))
        else:
            print(f"  SKIP: pas d'embeddings pour {method} {key} seed{seed}")
            return None

    if result is None or result[0] is None or result[1] is None:
        print(f"  SKIP: embeddings manquants pour {method} {key} seed{seed}")
        return None

    X, y = result
    if isinstance(X, np.ndarray) and isinstance(y, np.ndarray):
        pass
    else:
        print(f"  SKIP: type inattendu X={type(X)} y={type(y)}")
        return None

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if len(X) < 10:
        print(f"  SKIP: pas assez de samples ({len(X)})")
        return None

    sep = compute_separability(X.astype(np.float32), y.astype(int))
    metrics = dict(dataset=cfg["nice"], seed=seed, method=method, **sep)

    out_dir = RESULTS_DIR / grp / key / method / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "separability.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"    SIL={sep['silhouette']:.4f}  DBI={sep['dbi']:.4f}  "
          f"CHI={sep['chi']:.1f}  IDR={sep['idr']:.4f}  FDR={sep['fdr']:.4f}")
    return metrics


# ── Agrégation des résultats ──────────────────────────────────────────────────

def aggregate_results(keys: List[str], methods: List[str]):
    """Affiche un tableau récapitulatif des métriques moyennes par dataset/méthode."""
    print("\n" + "="*80)
    print(f"  SÉPARABILITÉ — RÉSUMÉ (moyenne sur seeds)")
    print("="*80)
    header = f"{'Dataset':<22} {'Method':<16} {'SIL↑':>6} {'DBI↓':>6} {'CHI↑':>10} {'IDR↑':>6} {'FDR↑':>6}"
    print(header)
    print("-"*80)

    for key in keys:
        cfg  = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS}.get(key, {})
        grp  = "v3" if "v3" in key else "v2"
        nice = cfg.get("nice", key)
        for method in methods:
            sils, dbis, chis, idrs, fdrs = [], [], [], [], []
            for seed in cfg.get("seeds", [42]):
                p = RESULTS_DIR / grp / key / method / f"seed{seed}" / "separability.json"
                if not p.exists(): continue
                with open(p) as f:
                    m = json.load(f)
                if not np.isnan(m.get("silhouette", float("nan"))): sils.append(m["silhouette"])
                if not np.isnan(m.get("dbi",        float("nan"))): dbis.append(m["dbi"])
                if not np.isnan(m.get("chi",        float("nan"))): chis.append(m["chi"])
                if not np.isnan(m.get("idr",        float("nan"))): idrs.append(m["idr"])
                if not np.isnan(m.get("fdr",        float("nan"))): fdrs.append(m["fdr"])
            if not sils: continue
            print(f"{nice:<22} {method:<16} "
                  f"{np.mean(sils):>6.4f} {np.mean(dbis):>6.4f} "
                  f"{np.mean(chis):>10.1f} {np.mean(idrs):>6.4f} {np.mean(fdrs):>6.4f}")
    print("="*80)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method",   nargs="*", default=["our_supcon"],
                   help=f"Méthode(s) parmi {METHODS} ou 'all'")
    p.add_argument("--group",    choices=["A","B","C","all"], default="all")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--seeds",    nargs="*", type=int)
    p.add_argument("--summary",  action="store_true", help="Affiche tableau récap")
    args = p.parse_args()

    methods = METHODS if "all" in args.method else args.method
    groups  = {"A": DIDS_COMPAT, "B": ADDITIONAL_V2, "C": V3_DATASETS}
    pool    = ({**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS}
               if args.group == "all" else groups[args.group])
    if args.datasets:
        pool = {k: v for k, v in pool.items() if k in args.datasets}

    print(f"[run_separability] datasets={list(pool)} methods={methods}")

    for key, cfg in pool.items():
        seeds = args.seeds or cfg["seeds"]
        for seed in seeds:
            for method in methods:
                try:
                    run_one(key, cfg, seed, method)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    print(f"  ERROR {key} {method} seed{seed}: {e}")

    if args.summary:
        aggregate_results(list(pool.keys()), methods)


if __name__ == "__main__":
    main()
