#!/usr/bin/env python3
"""Recompute complete paper-table metrics from predictions.npz.

This avoids trusting stale metrics.json files when a run had missing fields,
old schemas, or suspicious rounded values such as AUPRC=1.0000.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


DEFAULT_SEEDS = ["42", "43", "47", "45", "46"]

BINARY_METHODS = [
    "our_supcon",
    "dids",
    "dlgnn",
    "dlgnn_sup",
    "graphids",
    "euler_sup",
    "dmgi_sup",
    "ssdcm_sup",
    "egraphsage",
    "eresgat",
]

MULTICLASS_METHODS = [
    "our_supcon_mc",
    "dids_multiclass",
    "dlgnn_mc",
    "dlgnn_sup_mc",
    "graphids_mc",
    "euler_mc",
    "dmgi_mc",
    "ssdcm_mc",
    "egraphsage_mc",
    "eresgat_mc",
]

DISPLAY = {
    "our_supcon": "ST-HyMGNN",
    "our_supcon_mc": "ST-HyMGNN",
    "dids": "DIDS",
    "dids_multiclass": "DIDS",
    "dlgnn": "DLGNN",
    "dlgnn_sup": "DLGNN-Sup",
    "dlgnn_mc": "DLGNN",
    "dlgnn_sup_mc": "DLGNN-Sup",
    "graphids": "GraphIDS",
    "graphids_mc": "GraphIDS",
    "euler_sup": "EULER",
    "euler_mc": "EULER",
    "dmgi_sup": "DMGI",
    "dmgi_mc": "DMGI",
    "ssdcm_sup": "SSDCM",
    "ssdcm_mc": "SSDCM",
    "egraphsage": "E-GraphSAGE",
    "egraphsage_mc": "E-GraphSAGE",
    "eresgat": "E-ResGAT",
    "eresgat_mc": "E-ResGAT",
}


def finite(values):
    return np.array([v for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))], dtype=float)


def fmt_mean_std(values, digits=4):
    arr = finite(values)
    if arr.size == 0:
        return "--"
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return f"{mu:.{digits}f}±{sd:.{digits}f}"


def get_score_for_binary(y_score):
    y_score = np.asarray(y_score)
    if y_score.ndim == 2:
        if y_score.shape[1] == 1:
            return y_score[:, 0]
        return y_score[:, 1]
    return y_score.reshape(-1)


def safe_auc(y_true, score):
    try:
        return float(roc_auc_score(y_true, score))
    except Exception:
        return float("nan")


def safe_ap(y_true, score):
    try:
        return float(average_precision_score(y_true, score))
    except Exception:
        return float("nan")


def binary_metrics(y_true, y_pred, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    score = get_score_for_binary(y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": safe_auc(y_true, score),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auprc": safe_ap(y_true, score),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "gmean": float(np.sqrt(tpr * tnr)),
        "far": float(far),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def multiclass_metrics(y_true, y_pred, y_score, benign_cls=0):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score)
    present = sorted(np.unique(y_true).tolist())
    n_score = y_score.shape[1] if y_score.ndim == 2 else len(present)

    try:
        auc = float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    try:
        classes = list(range(n_score))
        y_bin = label_binarize(y_true, classes=classes)
        auprc = float(average_precision_score(y_bin, y_score, average="macro"))
    except Exception:
        auprc = float("nan")

    yb_t = (y_true != benign_cls).astype(int)
    yb_p = (y_pred != benign_cls).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb_t, yb_p, labels=[0, 1]).ravel()
    idr = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": auc,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auprc": auprc,
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "gmean": float(np.sqrt(idr * spec)),
        "far": float(far),
    }


def load_run(pred_path):
    data = np.load(pred_path)
    y_true = data["y_true"]
    y_pred = data["y_pred"]
    files = set(data.files)
    for key in ("y_score", "y_proba", "y_prob", "proba", "probs", "probabilities", "scores", "score"):
        if key in files:
            y_score = data[key]
            break
    else:
        if "logits" in files:
            logits = np.asarray(data["logits"], dtype=np.float64)
            if logits.ndim == 1:
                y_score = 1.0 / (1.0 + np.exp(-logits))
            else:
                logits = logits - logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                y_score = exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)
        else:
            # Last-resort fallback: enough for threshold-free table completion,
            # but AUPRC/ROC-AUC will be operating-point based, not probability based.
            classes = sorted(np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()])).tolist())
            if len(classes) <= 2:
                y_score = np.asarray(y_pred, dtype=float)
            else:
                cls_to_col = {c: i for i, c in enumerate(classes)}
                y_score = np.zeros((len(y_pred), len(classes)), dtype=float)
                for i, pred in enumerate(y_pred):
                    y_score[i, cls_to_col[int(pred)]] = 1.0
    return y_true, y_pred, y_score


def collect(results_dir: Path, dataset: str, methods: list[str], seeds: list[str], multiclass: bool):
    root = results_dir / dataset
    rows = []
    per_seed = []
    for method in methods:
        vals = {k: [] for k in ["macro_f1", "weighted_f1", "roc_auc", "mcc", "auprc", "bal_acc", "gmean", "far"]}
        found = []
        for seed in seeds:
            pred_path = root / method / f"seed{seed}" / "predictions.npz"
            if not pred_path.exists():
                continue
            y_true, y_pred, y_score = load_run(pred_path)
            m = multiclass_metrics(y_true, y_pred, y_score) if multiclass else binary_metrics(y_true, y_pred, y_score)
            found.append(seed)
            for key in vals:
                vals[key].append(m[key])
            per_seed.append({"method": method, "seed": seed, **m})
        if found:
            rows.append({
                "method": method,
                "label": DISPLAY.get(method, method),
                "runs": len(found),
                "found": found,
                **{key: fmt_mean_std(vals[key]) for key in vals},
            })
    return rows, per_seed


def print_table(title, rows):
    print(f"\n## {title}")
    print("| Dataset | Method | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | AUPRC | Bal. Acc. | G-Mean | FAR | Runs |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {title.split()[0]} | {r['label']} | {r['macro_f1']} | {r['weighted_f1']} | "
            f"{r['roc_auc']} | {r['mcc']} | {r['auprc']} | {r['bal_acc']} | "
            f"{r['gmean']} | {r['far']} | {r['runs']} |"
        )


def audit_our_auprc(results_dir: Path, dataset: str, seeds: list[str]):
    print("\n## AUPRC audit for ST-HyMGNN binary")
    print("| Seed | AUPRC exact | ROC-AUC exact | max benign score | min attack score | AP=1 plausible? | FP | FN |")
    print("|---:|---:|---:|---:|---:|---|---:|---:|")
    for seed in seeds:
        pred_path = results_dir / dataset / "our_supcon" / f"seed{seed}" / "predictions.npz"
        if not pred_path.exists():
            continue
        y_true, y_pred, y_score = load_run(pred_path)
        score = get_score_for_binary(y_score)
        m = binary_metrics(y_true, y_pred, score)
        benign_scores = score[np.asarray(y_true) == 0]
        attack_scores = score[np.asarray(y_true) == 1]
        max_b = float(np.max(benign_scores)) if benign_scores.size else float("nan")
        min_a = float(np.min(attack_scores)) if attack_scores.size else float("nan")
        plausible = "yes" if math.isfinite(max_b) and math.isfinite(min_a) and min_a > max_b else "rounded/partial"
        print(
            f"| {seed} | {m['auprc']:.10f} | {m['roc_auc']:.10f} | {max_b:.10f} | "
            f"{min_a:.10f} | {plausible} | {m['fp']} | {m['fn']} |"
        )


def write_markdown(path: Path, dataset: str, bin_rows, mc_rows):
    lines = []
    lines.append(f"# Complete Metrics From Predictions: {dataset}\n")
    for title, rows in [(f"{dataset} binary", bin_rows), (f"{dataset} multiclass", mc_rows)]:
        lines.append(f"## {title}\n")
        lines.append("| Dataset | Method | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | AUPRC | Bal. Acc. | G-Mean | FAR | Runs |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {dataset} | {r['label']} | {r['macro_f1']} | {r['weighted_f1']} | "
                f"{r['roc_auc']} | {r['mcc']} | {r['auprc']} | {r['bal_acc']} | "
                f"{r['gmean']} | {r['far']} | {r['runs']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results", type=Path)
    parser.add_argument("--dataset", default="v2/bot")
    parser.add_argument("--seeds", nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--out", default=None, type=Path)
    args = parser.parse_args()

    bin_rows, _ = collect(args.results_dir, args.dataset, BINARY_METHODS, args.seeds, multiclass=False)
    mc_rows, _ = collect(args.results_dir, args.dataset, MULTICLASS_METHODS, args.seeds, multiclass=True)
    audit_our_auprc(args.results_dir, args.dataset, args.seeds)
    print_table(f"{args.dataset} binary", bin_rows)
    print_table(f"{args.dataset} multiclass", mc_rows)
    out = args.out or (args.results_dir / args.dataset / "complete_table_from_predictions.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(out, args.dataset, bin_rows, mc_rows)
    print(f"\nwrote: {out}")


if __name__ == "__main__":
    main()
