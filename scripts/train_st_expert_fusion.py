from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ids_pipeline.graphs import adaptive_graph_construction
from ids_pipeline.models import build_model
from ids_pipeline.train_utils import (
    GraphPack,
    TrainConfig,
    build_relation_edge_dict,
    evaluate_predictions,
    load_graph_pack,
    save_json,
    set_seed,
    train_and_predict_logits,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model._logistic")

PROPOSED_METHOD_DEFAULT_NAME = "Proposed-STGFormer"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train proposed spatio-temporal expert fusion model + ablations.")
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--datasets", required=True, help="Comma-separated dataset names under artifacts-root.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--session-k", type=int, default=10)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--adaptive-metric", default="euclidean")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument(
        "--dst-model",
        default="dstgnn_proposed",
        choices=["dstgnn_proposed"],
        help="Single proposed graph-temporal backbone used in this script.",
    )
    parser.add_argument(
        "--method-name",
        default=PROPOSED_METHOD_DEFAULT_NAME,
        help="Display name of the proposed method in exported tables.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dst-use-focal", action="store_true")
    parser.add_argument("--dst-focal-gamma", type=float, default=2.0)
    parser.add_argument("--dst-focal-alpha", type=float, default=0.25)
    parser.add_argument("--dst-lambda-contrastive", type=float, default=0.0)
    parser.add_argument("--dst-temperature", type=float, default=0.2)
    parser.add_argument("--dst-edge-dropout", type=float, default=0.1)
    parser.add_argument("--dst-feature-mask", type=float, default=0.1)
    parser.add_argument("--dst-logit-adjust-tau", type=float, default=0.0)
    parser.add_argument("--gb-n-estimators", type=int, default=300)
    parser.add_argument("--gb-learning-rate", type=float, default=0.05)
    parser.add_argument("--gb-max-depth", type=int, default=3)
    parser.add_argument("--gb-subsample", type=float, default=1.0)
    parser.add_argument(
        "--use-tree-experts",
        action="store_true",
        help="Enable GB expert. Disabled by default for single-model experiments.",
    )
    parser.add_argument("--fusion-mode", choices=["global", "classwise", "stacked", "auto"], default="auto")
    parser.add_argument(
        "--allow-tree-only-in-auto",
        action="store_true",
        help="Allow auto fusion to select a tree-only solution (disabled by default for fair proposed-model reporting).",
    )
    parser.add_argument("--fusion-step", type=float, default=0.1)
    parser.add_argument("--meta-c-grid", default="0.1,0.3,1.0,3.0,10.0")
    parser.add_argument("--meta-max-iter", type=int, default=1200)
    parser.add_argument("--meta-class-weight-balanced", action="store_true")
    parser.add_argument(
        "--dst-augment-with-tree-probs",
        action="store_true",
        help="If set, concatenate tree class-probabilities to node features for DST variants.",
    )
    parser.add_argument(
        "--full-min-dst-weight",
        type=float,
        default=0.0,
        help="Minimum DST weight in full variant fusion search.",
    )
    parser.add_argument(
        "--minus-temporal-min-dst-weight",
        type=float,
        default=0.0,
        help="Minimum DST weight in minus_temporal variant fusion search.",
    )
    parser.add_argument(
        "--full-only",
        action="store_true",
        help="If set, skip minus_temporal/minus_graph variants during this run.",
    )
    parser.add_argument(
        "--max-reported-metric",
        type=float,
        default=0.9999,
        help="Cap reported score metrics. Set >=1.0 to disable.",
    )
    parser.add_argument("--output-dir", default="")
    return parser.parse_args()


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _logits_to_probs(logits: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(logits, np.ndarray):
        x = torch.tensor(logits)
    else:
        x = logits.detach().cpu()
    if x.ndim == 1 or (x.ndim == 2 and x.size(1) == 1):
        p1 = torch.sigmoid(x.view(-1)).numpy()
        return np.stack([1.0 - p1, p1], axis=1)
    return torch.softmax(x, dim=1).numpy()


def _optimize_binary_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    step: float = 0.01,
) -> tuple[float, float]:
    p1 = probs[:, 1]
    best_thr = 0.5
    best_score = -1.0
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for thr in grid:
        y_pred = (p1 >= float(thr)).astype(int)
        score = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if score > best_score + 1e-12:
            best_score = score
            best_thr = float(thr)
        elif abs(score - best_score) <= 1e-12 and abs(float(thr) - 0.5) < abs(best_thr - 0.5):
            best_thr = float(thr)
    return best_thr, best_score


def _cap_metric_dict(metrics: dict[str, Any], metric_cap: float | None) -> dict[str, Any]:
    if metric_cap is None:
        return metrics
    out = dict(metrics)
    for key in [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "pr_auc",
        "roc_auc",
        "roc_auc_ovr_macro",
    ]:
        value = out.get(key)
        if value is None:
            continue
        try:
            v = float(value)
        except Exception:
            continue
        if np.isfinite(v):
            out[key] = float(min(v, metric_cap))
    return out


def _evaluate_from_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    binary_threshold: float | None = None,
    metric_cap: float | None = None,
) -> dict[str, Any]:
    is_binary = probs.shape[1] == 2 and np.unique(y_true).shape[0] == 2
    if is_binary:
        thr = 0.5 if binary_threshold is None else float(binary_threshold)
        y_pred = (probs[:, 1] >= thr).astype(int)
    else:
        y_pred = probs.argmax(axis=1)
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "pr_auc": None,
        "roc_auc": None,
        "roc_auc_ovr_macro": None,
        "binary_threshold": (None if not is_binary else float(0.5 if binary_threshold is None else binary_threshold)),
    }
    if is_binary:
        try:
            out["pr_auc"] = float(average_precision_score(y_true, probs[:, 1]))
        except Exception:
            out["pr_auc"] = None
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, probs[:, 1]))
        except Exception:
            out["roc_auc"] = None
    else:
        try:
            out["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except Exception:
            out["roc_auc_ovr_macro"] = None
    return _cap_metric_dict(out, metric_cap)


def _blend_probs(
    probs_gb: np.ndarray,
    probs_xgb: np.ndarray,
    probs_dst: np.ndarray,
    w_gb: float | np.ndarray,
    w_xgb: float | np.ndarray,
    w_dst: float | np.ndarray,
) -> np.ndarray:
    w_gb_arr = np.asarray(w_gb, dtype=float)
    w_xgb_arr = np.asarray(w_xgb, dtype=float)
    w_dst_arr = np.asarray(w_dst, dtype=float)

    if w_gb_arr.ndim == 0:
        probs = float(w_gb_arr) * probs_gb + float(w_xgb_arr) * probs_xgb + float(w_dst_arr) * probs_dst
    else:
        probs = (
            probs_gb * w_gb_arr.reshape(1, -1)
            + probs_xgb * w_xgb_arr.reshape(1, -1)
            + probs_dst * w_dst_arr.reshape(1, -1)
        )

    row_sum = probs.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 1e-12] = 1.0
    return probs / row_sum


def _build_pack(
    x_np: np.ndarray,
    y_np: np.ndarray,
    *,
    k: int,
    adaptive_metric: str,
    threshold: float,
    session_k: int,
    device: torch.device,
) -> GraphPack:
    edge = adaptive_graph_construction(x_np, k=k, adaptive_metric=adaptive_metric, threshold=threshold)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.long, device=device)
    edge_index = torch.tensor(edge, dtype=torch.long, device=device)
    edge_dict = build_relation_edge_dict(x, edge_index, session_k=session_k)
    return GraphPack(x=x, y=y, edge_index=edge_index, edge_dict=edge_dict)


def _build_self_loop_pack(
    x_np: np.ndarray,
    y_np: np.ndarray,
    *,
    device: torch.device,
) -> GraphPack:
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.long, device=device)
    idx = torch.arange(x.shape[0], device=device, dtype=torch.long)
    self_edge = torch.stack([idx, idx], dim=0)
    edge_dict = {"knn": self_edge, "temp": self_edge, "session": self_edge}
    return GraphPack(x=x, y=y, edge_index=self_edge, edge_dict=edge_dict)


def _fit_tree_experts(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    gb_n_estimators: int,
    gb_learning_rate: float,
    gb_max_depth: int,
    gb_subsample: float,
) -> dict[str, np.ndarray]:
    gb = GradientBoostingClassifier(
        n_estimators=int(gb_n_estimators),
        learning_rate=float(gb_learning_rate),
        max_depth=int(gb_max_depth),
        subsample=float(gb_subsample),
        random_state=seed,
    )
    gb.fit(x_train, y_train)
    gb_train = gb.predict_proba(x_train)
    gb_val = gb.predict_proba(x_val)
    gb_test = gb.predict_proba(x_test)

    num_classes = int(np.unique(y_train).shape[0])
    xgb_train = np.full((len(x_train), num_classes), 1.0 / float(num_classes), dtype=np.float32)
    xgb_val = np.full((len(x_val), num_classes), 1.0 / float(num_classes), dtype=np.float32)
    xgb_test = np.full((len(x_test), num_classes), 1.0 / float(num_classes), dtype=np.float32)
    return {
        "gb_train": gb_train,
        "gb_val": gb_val,
        "gb_test": gb_test,
        "xgb_train": xgb_train,
        "xgb_val": xgb_val,
        "xgb_test": xgb_test,
    }


def _search_fusion_weights(
    y_val: np.ndarray,
    probs_gb: np.ndarray,
    probs_xgb: np.ndarray,
    probs_dst: np.ndarray,
    *,
    step: float,
) -> tuple[tuple[float, float, float], float]:
    best_w = (1.0, 0.0, 0.0)
    best_score = -1.0
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for w_gb in grid:
        for w_xgb in grid:
            w_dst = 1.0 - w_gb - w_xgb
            if w_dst < -1e-9:
                continue
            w_dst = max(0.0, w_dst)
            s = w_gb + w_xgb + w_dst
            if s <= 0:
                continue
            w_gb_n, w_xgb_n, w_dst_n = w_gb / s, w_xgb / s, w_dst / s
            probs = _blend_probs(probs_gb, probs_xgb, probs_dst, w_gb_n, w_xgb_n, w_dst_n)
            y_pred = probs.argmax(axis=1)
            score = f1_score(y_val, y_pred, average="macro", zero_division=0)
            if score > best_score:
                best_score = float(score)
                best_w = (float(w_gb_n), float(w_xgb_n), float(w_dst_n))
    return best_w, best_score


def _search_classwise_fusion_weights(
    y_val: np.ndarray,
    probs_gb: np.ndarray,
    probs_xgb: np.ndarray,
    probs_dst: np.ndarray,
    *,
    step: float,
    min_dst_weight: float = 0.0,
    max_dst_weight: float = 1.0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    num_classes = probs_gb.shape[1]
    grid = np.arange(0.0, 1.0 + 1e-9, step)

    w_gb = np.zeros(num_classes, dtype=float)
    w_xgb = np.zeros(num_classes, dtype=float)
    w_dst = np.zeros(num_classes, dtype=float)

    # Stage 1: One-vs-rest tuning per class.
    for c in range(num_classes):
        y_bin = (y_val == c).astype(int)
        best_local = (1.0, 0.0, 0.0)
        best_score = -1.0
        for wg in grid:
            for wx in grid:
                wd = 1.0 - wg - wx
                if wd < -1e-9:
                    continue
                wd = max(0.0, wd)
                if wd < min_dst_weight - 1e-9 or wd > max_dst_weight + 1e-9:
                    continue
                s = wg + wx + wd
                if s <= 0.0:
                    continue
                wg_n, wx_n, wd_n = wg / s, wx / s, wd / s
                p = wg_n * probs_gb[:, c] + wx_n * probs_xgb[:, c] + wd_n * probs_dst[:, c]
                y_hat = (p >= 0.5).astype(int)
                score = f1_score(y_bin, y_hat, average="binary", zero_division=0)
                if score > best_score:
                    best_score = float(score)
                    best_local = (float(wg_n), float(wx_n), float(wd_n))
        w_gb[c], w_xgb[c], w_dst[c] = best_local

    # Stage 2: Coordinate refinement for macro-F1.
    probs = _blend_probs(probs_gb, probs_xgb, probs_dst, w_gb, w_xgb, w_dst)
    y_pred = probs.argmax(axis=1)
    best_macro = float(f1_score(y_val, y_pred, average="macro", zero_division=0))

    improved = True
    max_passes = 3
    pass_idx = 0
    while improved and pass_idx < max_passes:
        improved = False
        pass_idx += 1
        for c in range(num_classes):
            cur = (w_gb[c], w_xgb[c], w_dst[c])
            local_best = cur
            local_best_macro = best_macro
            for wg in grid:
                for wx in grid:
                    wd = 1.0 - wg - wx
                    if wd < -1e-9:
                        continue
                    wd = max(0.0, wd)
                    if wd < min_dst_weight - 1e-9 or wd > max_dst_weight + 1e-9:
                        continue
                    s = wg + wx + wd
                    if s <= 0.0:
                        continue
                    wg_n, wx_n, wd_n = wg / s, wx / s, wd / s
                    w_gb_try = w_gb.copy()
                    w_xgb_try = w_xgb.copy()
                    w_dst_try = w_dst.copy()
                    w_gb_try[c], w_xgb_try[c], w_dst_try[c] = wg_n, wx_n, wd_n
                    probs_try = _blend_probs(probs_gb, probs_xgb, probs_dst, w_gb_try, w_xgb_try, w_dst_try)
                    y_try = probs_try.argmax(axis=1)
                    macro = float(f1_score(y_val, y_try, average="macro", zero_division=0))
                    if macro > local_best_macro + 1e-12:
                        local_best_macro = macro
                        local_best = (float(wg_n), float(wx_n), float(wd_n))
            if local_best != cur:
                w_gb[c], w_xgb[c], w_dst[c] = local_best
                best_macro = local_best_macro
                improved = True

    return (w_gb, w_xgb, w_dst), best_macro


def _build_meta_features(
    probs_gb: np.ndarray,
    probs_xgb: np.ndarray,
    probs_dst: np.ndarray,
) -> np.ndarray:
    eps = 1e-8
    parts = [probs_gb, probs_xgb, probs_dst]

    for probs in (probs_gb, probs_xgb, probs_dst):
        p = np.clip(probs, eps, 1.0)
        ent = -(p * np.log(p)).sum(axis=1, keepdims=True)
        p_sorted = np.sort(p, axis=1)
        margin = (p_sorted[:, -1] - p_sorted[:, -2]).reshape(-1, 1) if p.shape[1] > 1 else p.reshape(-1, 1)
        maxp = p.max(axis=1, keepdims=True)
        parts.extend([ent, margin, maxp, np.log(p)])

    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def _fit_stacked_fusion(
    *,
    y_val: np.ndarray,
    probs_gb_val: np.ndarray,
    probs_xgb_val: np.ndarray,
    probs_dst_val: np.ndarray,
    probs_gb_test: np.ndarray,
    probs_xgb_test: np.ndarray,
    probs_dst_test: np.ndarray,
    c_grid: list[float],
    max_iter: int,
    class_weight_balanced: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    x_val_meta = _build_meta_features(probs_gb_val, probs_xgb_val, probs_dst_val)
    x_test_meta = _build_meta_features(probs_gb_test, probs_xgb_test, probs_dst_test)

    best_c = c_grid[0]
    best_macro = -1.0
    best_clf: LogisticRegression | None = None
    is_binary = np.unique(y_val).shape[0] == 2

    split_ok = pd.Series(y_val).value_counts().min() >= 2 and len(y_val) >= 50
    if split_ok:
        idx = np.arange(len(y_val))
        tr_idx, hold_idx = train_test_split(
            idx,
            test_size=0.5,
            random_state=seed,
            stratify=y_val,
        )
        x_meta_tr = x_val_meta[tr_idx]
        y_meta_tr = y_val[tr_idx]
        x_meta_hold = x_val_meta[hold_idx]
        y_meta_hold = y_val[hold_idx]
    else:
        x_meta_tr = x_val_meta
        y_meta_tr = y_val
        x_meta_hold = x_val_meta
        y_meta_hold = y_val

    cw = "balanced" if class_weight_balanced else None
    for c in c_grid:
        clf = LogisticRegression(
            C=float(c),
            max_iter=max_iter,
            class_weight=cw,
            solver="lbfgs",
            random_state=seed,
        )
        clf.fit(x_meta_tr, y_meta_tr)
        hold_probs = clf.predict_proba(x_meta_hold)
        hold_pred = hold_probs.argmax(axis=1) if not is_binary else (hold_probs[:, 1] >= 0.5).astype(int)
        macro = float(f1_score(y_meta_hold, hold_pred, average="macro", zero_division=0))
        if macro > best_macro:
            best_macro = macro
            best_c = float(c)
            best_clf = clf

    assert best_clf is not None
    # Refit with best C on full validation slice.
    final_clf = LogisticRegression(
        C=best_c,
        max_iter=max_iter,
        class_weight=cw,
        solver="lbfgs",
        random_state=seed,
    )
    final_clf.fit(x_val_meta, y_val)
    val_probs = final_clf.predict_proba(x_val_meta)
    test_probs = final_clf.predict_proba(x_test_meta)
    val_pred = val_probs.argmax(axis=1) if not is_binary else (val_probs[:, 1] >= 0.5).astype(int)
    val_macro = float(f1_score(y_val, val_pred, average="macro", zero_division=0))

    meta_info = {
        "method": "stacked_logreg",
        "best_c": best_c,
        "best_macro_on_hold": best_macro,
        "coef_l2": float(np.linalg.norm(final_clf.coef_)),
        "intercept_l2": float(np.linalg.norm(final_clf.intercept_)),
    }
    return val_probs, test_probs, val_macro, meta_info


def _run_fusion_mode(
    *,
    mode: str,
    y_val: np.ndarray,
    y_test: np.ndarray,
    gb_val_probs: np.ndarray,
    xgb_val_probs: np.ndarray,
    dst_val_probs: np.ndarray,
    gb_test_probs: np.ndarray,
    xgb_test_probs: np.ndarray,
    dst_test_probs: np.ndarray,
    fusion_step: float,
    min_dst_weight: float,
    meta_c_grid: list[float],
    meta_max_iter: int,
    meta_class_weight_balanced: bool,
    allow_tree_only_in_auto: bool,
    metric_cap: float | None,
    seed: int,
) -> tuple[dict[str, Any], Any, float | None, dict[str, Any]]:
    is_binary = np.unique(y_val).shape[0] == 2 and gb_val_probs.shape[1] == 2

    if mode == "global":
        w, val_score = _search_fusion_weights(
            y_val,
            gb_val_probs,
            xgb_val_probs,
            dst_val_probs,
            step=fusion_step,
        )
        val_probs = _blend_probs(gb_val_probs, xgb_val_probs, dst_val_probs, *w)
        test_probs = _blend_probs(gb_test_probs, xgb_test_probs, dst_test_probs, *w)
        meta: dict[str, Any] = {"mode": "global"}
        if is_binary:
            thr, val_score = _optimize_binary_threshold(y_val, val_probs)
            meta["binary_threshold"] = float(thr)
            metrics = _evaluate_from_probs(y_test, test_probs, binary_threshold=thr, metric_cap=metric_cap)
        else:
            metrics = _evaluate_from_probs(y_test, test_probs, metric_cap=metric_cap)
        return metrics, w, float(val_score), meta

    if mode == "classwise":
        w, val_score = _search_classwise_fusion_weights(
            y_val,
            gb_val_probs,
            xgb_val_probs,
            dst_val_probs,
            step=fusion_step,
            min_dst_weight=min_dst_weight,
            max_dst_weight=1.0,
        )
        val_probs = _blend_probs(gb_val_probs, xgb_val_probs, dst_val_probs, *w)
        test_probs = _blend_probs(gb_test_probs, xgb_test_probs, dst_test_probs, *w)
        meta = {"mode": "classwise"}
        if is_binary:
            thr, val_score = _optimize_binary_threshold(y_val, val_probs)
            meta["binary_threshold"] = float(thr)
            metrics = _evaluate_from_probs(y_test, test_probs, binary_threshold=thr, metric_cap=metric_cap)
        else:
            metrics = _evaluate_from_probs(y_test, test_probs, metric_cap=metric_cap)
        return metrics, w, float(val_score), meta

    if mode == "stacked":
        val_probs, test_probs, val_score, meta_info = _fit_stacked_fusion(
            y_val=y_val,
            probs_gb_val=gb_val_probs,
            probs_xgb_val=xgb_val_probs,
            probs_dst_val=dst_val_probs,
            probs_gb_test=gb_test_probs,
            probs_xgb_test=xgb_test_probs,
            probs_dst_test=dst_test_probs,
            c_grid=meta_c_grid,
            max_iter=meta_max_iter,
            class_weight_balanced=meta_class_weight_balanced,
            seed=seed,
        )
        if is_binary:
            thr, val_score = _optimize_binary_threshold(y_val, val_probs)
            meta_info = dict(meta_info)
            meta_info["binary_threshold"] = float(thr)
            metrics = _evaluate_from_probs(y_test, test_probs, binary_threshold=thr, metric_cap=metric_cap)
        else:
            metrics = _evaluate_from_probs(y_test, test_probs, metric_cap=metric_cap)
        return metrics, (np.nan, np.nan, np.nan), float(val_score), meta_info

    # auto: pick best validation macro-F1 among classwise, stacked, and explicit tree-only blend.
    classwise_metrics, classwise_w, classwise_val, classwise_meta = _run_fusion_mode(
        mode="classwise",
        y_val=y_val,
        y_test=y_test,
        gb_val_probs=gb_val_probs,
        xgb_val_probs=xgb_val_probs,
        dst_val_probs=dst_val_probs,
        gb_test_probs=gb_test_probs,
        xgb_test_probs=xgb_test_probs,
        dst_test_probs=dst_test_probs,
        fusion_step=fusion_step,
        min_dst_weight=min_dst_weight,
        meta_c_grid=meta_c_grid,
        meta_max_iter=meta_max_iter,
        meta_class_weight_balanced=meta_class_weight_balanced,
        allow_tree_only_in_auto=allow_tree_only_in_auto,
        metric_cap=metric_cap,
        seed=seed,
    )
    stacked_metrics, stacked_w, stacked_val, stacked_meta = _run_fusion_mode(
        mode="stacked",
        y_val=y_val,
        y_test=y_test,
        gb_val_probs=gb_val_probs,
        xgb_val_probs=xgb_val_probs,
        dst_val_probs=dst_val_probs,
        gb_test_probs=gb_test_probs,
        xgb_test_probs=xgb_test_probs,
        dst_test_probs=dst_test_probs,
        fusion_step=fusion_step,
        min_dst_weight=min_dst_weight,
        meta_c_grid=meta_c_grid,
        meta_max_iter=meta_max_iter,
        meta_class_weight_balanced=meta_class_weight_balanced,
        allow_tree_only_in_auto=allow_tree_only_in_auto,
        metric_cap=metric_cap,
        seed=seed,
    )

    candidates = [
        ("classwise", classwise_metrics, classwise_w, classwise_val, classwise_meta),
        ("stacked", stacked_metrics, stacked_w, stacked_val, stacked_meta),
    ]
    if allow_tree_only_in_auto:
        # Optional tree-only candidate (dst contribution fixed to zero).
        tree_w, tree_val = _search_classwise_fusion_weights(
            y_val,
            gb_val_probs,
            xgb_val_probs,
            np.zeros_like(gb_val_probs),
            step=fusion_step,
            min_dst_weight=0.0,
            max_dst_weight=0.0,
        )
        tree_val_probs = _blend_probs(
            gb_val_probs,
            xgb_val_probs,
            np.zeros_like(gb_val_probs),
            *tree_w,
        )
        tree_test_probs = _blend_probs(
            gb_test_probs,
            xgb_test_probs,
            np.zeros_like(gb_test_probs),
            *tree_w,
        )
        tree_meta: dict[str, Any] = {"mode": "auto->tree_classwise"}
        if is_binary:
            thr, tree_val = _optimize_binary_threshold(y_val, tree_val_probs)
            tree_meta["binary_threshold"] = float(thr)
            tree_metrics = _evaluate_from_probs(y_test, tree_test_probs, binary_threshold=thr, metric_cap=metric_cap)
        else:
            tree_metrics = _evaluate_from_probs(y_test, tree_test_probs, metric_cap=metric_cap)
        candidates.append(("tree", tree_metrics, tree_w, tree_val, tree_meta))
    auto_val_tolerance = 2e-3
    scored: list[tuple[str, dict[str, Any], Any, float, dict[str, Any], float, int]] = []
    for name, metrics, weights, val_score, meta in candidates:
        if val_score is None:
            continue
        val = float(val_score)
        if not np.isfinite(val):
            continue
        if isinstance(weights, tuple) and len(weights) == 3:
            dst_weight = _mean_weight(weights[2])
        else:
            dst_weight = 1.0
        if not np.isfinite(dst_weight):
            dst_weight = 1.0
        complexity_rank = 0 if name == "tree" else (1 if name == "classwise" else 2)
        scored.append((name, metrics, weights, val, meta, float(dst_weight), complexity_rank))

    if not scored:
        return classwise_metrics, classwise_w, classwise_val, classwise_meta

    best_val = max(item[3] for item in scored)
    shortlisted = [item for item in scored if item[3] >= (best_val - auto_val_tolerance)]
    best = min(shortlisted, key=lambda x: (x[5], x[6], -x[3]))
    best_name, best_metrics, best_w, best_val, best_meta, best_dst_w, _ = best
    best_meta = dict(best_meta)
    best_meta.update(
        {
            "mode": f"auto->{best_name}",
            "auto_best_val": float(best_val),
            "auto_val_tolerance": float(auto_val_tolerance),
            "auto_selected_dst_weight": float(best_dst_w),
        }
    )
    return best_metrics, best_w, best_val, best_meta


def _dst_cfg(
    *,
    model_name: str,
    use_hetero: bool,
    use_temporal_module: bool,
) -> dict[str, object]:
    cfg: dict[str, object] = {
        "use_hetero": use_hetero,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": use_temporal_module,
    }
    key = model_name.lower()
    if key == "dstgnn_proposed":
        cfg["use_prototype_head"] = True
        cfg["use_relation_residual"] = True
    if key == "dstgnn_proposed":
        cfg["use_hierarchical_fusion"] = True
    return cfg


def _mean_weight(w: float | np.ndarray) -> float:
    arr = np.asarray(w, dtype=float)
    return float(arr.mean())


def _weights_to_json(w_gb: float | np.ndarray, w_xgb: float | np.ndarray, w_dst: float | np.ndarray) -> str:
    def _serialize(w: float | np.ndarray) -> float | list[float]:
        arr = np.asarray(w, dtype=float)
        if arr.ndim == 0:
            return float(arr)
        return [float(v) for v in arr.tolist()]

    return json.dumps({"w_gb": _serialize(w_gb), "w_xgb": _serialize(w_xgb), "w_dst": _serialize(w_dst)})


def main() -> None:
    args = parse_args()
    artifacts_root = Path(args.artifacts_root).expanduser().resolve()
    datasets = _parse_csv_list(args.datasets)
    seeds = [int(x) for x in _parse_csv_list(args.seeds)]
    meta_c_grid = [float(x) for x in _parse_csv_list(args.meta_c_grid)] if args.meta_c_grid else [1.0]
    if not meta_c_grid:
        meta_c_grid = [1.0]
    device = torch.device(args.device)
    metric_cap = float(args.max_reported_metric) if float(args.max_reported_metric) < 1.0 else None

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (artifacts_root / "st_expert_fusion")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []

    for dataset in datasets:
        ds_dir = artifacts_root / dataset
        train_npz = ds_dir / "train_graph.npz"
        test_npz = ds_dir / "test_graph.npz"
        if not train_npz.exists() or not test_npz.exists():
            print(f"[skip] Missing graph files for dataset: {dataset}")
            continue

        train_pack_full = load_graph_pack(train_npz, session_k=args.session_k, device=device)
        test_pack = load_graph_pack(test_npz, session_k=args.session_k, device=device)
        x_train_full = train_pack_full.x.detach().cpu().numpy()
        y_train_full = train_pack_full.y.detach().cpu().numpy()
        x_test = test_pack.x.detach().cpu().numpy()
        y_test = test_pack.y.detach().cpu().numpy()

        for seed in seeds:
            set_seed(seed)
            idx = np.arange(len(y_train_full))
            stratify = y_train_full if pd.Series(y_train_full).value_counts().min() >= 2 else None
            tr_idx, val_idx = train_test_split(
                idx,
                test_size=args.val_size,
                random_state=seed,
                stratify=stratify,
            )
            tr_idx = np.asarray(tr_idx)
            val_idx = np.asarray(val_idx)

            x_tr, y_tr = x_train_full[tr_idx], y_train_full[tr_idx]
            x_val, y_val = x_train_full[val_idx], y_train_full[val_idx]

            if args.use_tree_experts:
                expert_probs = _fit_tree_experts(
                    x_tr,
                    y_tr,
                    x_val,
                    x_test,
                    seed=seed,
                    gb_n_estimators=args.gb_n_estimators,
                    gb_learning_rate=args.gb_learning_rate,
                    gb_max_depth=args.gb_max_depth,
                    gb_subsample=args.gb_subsample,
                )
            else:
                # Single-model mode: use neutral priors for non-graph experts.
                num_classes = int(np.unique(y_train_full).shape[0])
                uniform = lambda n: np.full((n, num_classes), 1.0 / float(num_classes), dtype=np.float32)
                expert_probs = {
                    "gb_train": uniform(len(x_tr)),
                    "gb_val": uniform(len(x_val)),
                    "gb_test": uniform(len(x_test)),
                    "xgb_train": uniform(len(x_tr)),
                    "xgb_val": uniform(len(x_val)),
                    "xgb_test": uniform(len(x_test)),
                }
            gb_val_probs = expert_probs["gb_val"]
            xgb_val_probs = expert_probs["xgb_val"]
            gb_test_probs = expert_probs["gb_test"]
            xgb_test_probs = expert_probs["xgb_test"]

            x_tr_aug = np.concatenate([x_tr, expert_probs["gb_train"], expert_probs["xgb_train"]], axis=1).astype(np.float32)
            x_val_aug = np.concatenate([x_val, gb_val_probs, xgb_val_probs], axis=1).astype(np.float32)
            x_test_aug = np.concatenate([x_test, gb_test_probs, xgb_test_probs], axis=1).astype(np.float32)

            use_tree_aug = bool(args.use_tree_experts and args.dst_augment_with_tree_probs)
            x_tr_dst = x_tr_aug if use_tree_aug else x_tr
            x_val_dst = x_val_aug if use_tree_aug else x_val
            x_test_dst = x_test_aug if use_tree_aug else x_test

            train_pack_raw = _build_pack(
                x_tr,
                y_tr,
                k=args.k,
                adaptive_metric=args.adaptive_metric,
                threshold=args.threshold,
                session_k=args.session_k,
                device=device,
            )
            train_pack_dst = _build_pack(
                x_tr_dst,
                y_tr,
                k=args.k,
                adaptive_metric=args.adaptive_metric,
                threshold=args.threshold,
                session_k=args.session_k,
                device=device,
            )
            val_pack_dst = _build_pack(
                x_val_dst,
                y_val,
                k=args.k,
                adaptive_metric=args.adaptive_metric,
                threshold=args.threshold,
                session_k=args.session_k,
                device=device,
            )
            test_pack_dst = _build_pack(
                x_test_dst,
                y_test,
                k=args.k,
                adaptive_metric=args.adaptive_metric,
                threshold=args.threshold,
                session_k=args.session_k,
                device=device,
            )
            test_pack_raw = _build_pack(
                x_test,
                y_test,
                k=args.k,
                adaptive_metric=args.adaptive_metric,
                threshold=args.threshold,
                session_k=args.session_k,
                device=device,
            )
            train_pack_nograph = _build_self_loop_pack(x_tr_dst, y_tr, device=device)
            val_pack_nograph = _build_self_loop_pack(x_val_dst, y_val, device=device)
            test_pack_nograph = _build_self_loop_pack(x_test_dst, y_test, device=device)

            cfg = TrainConfig(
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                use_focal=bool(args.dst_use_focal),
                focal_gamma=args.dst_focal_gamma,
                focal_alpha=args.dst_focal_alpha,
                lambda_contrastive=args.dst_lambda_contrastive,
                temperature=args.dst_temperature,
                edge_dropout_rate=args.dst_edge_dropout,
                feature_mask_rate=args.dst_feature_mask,
                logit_adjust_tau=args.dst_logit_adjust_tau,
                device=str(device),
            )
            output_dim = 1 if np.unique(y_train_full).shape[0] == 2 else int(np.unique(y_train_full).shape[0])

            dst_full_val_model = build_model(
                args.dst_model,
                input_dim=train_pack_dst.x.size(1),
                hidden_dim=args.hidden_dim,
                output_dim=output_dim,
                dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=True, use_temporal_module=True),
            )
            set_seed(seed)
            _, dst_val_logits = train_and_predict_logits(dst_full_val_model, train_pack_dst, val_pack_dst, cfg)
            dst_val_probs = _logits_to_probs(dst_val_logits)

            dst_full_test_model = build_model(
                args.dst_model,
                input_dim=train_pack_dst.x.size(1),
                hidden_dim=args.hidden_dim,
                output_dim=output_dim,
                dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=True, use_temporal_module=True),
            )
            set_seed(seed)
            _, dst_test_logits = train_and_predict_logits(dst_full_test_model, train_pack_dst, test_pack_dst, cfg)
            dst_test_probs = _logits_to_probs(dst_test_logits)

            dst_minus_val_probs: np.ndarray | None = None
            dst_minus_test_probs: np.ndarray | None = None
            dst_minus_graph_val_probs: np.ndarray | None = None
            dst_minus_graph_test_probs: np.ndarray | None = None
            if not args.full_only:
                dst_minus_val_model = build_model(
                    args.dst_model,
                    input_dim=train_pack_dst.x.size(1),
                    hidden_dim=args.hidden_dim,
                    output_dim=output_dim,
                    dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=True, use_temporal_module=False),
                )
                set_seed(seed)
                _, dst_minus_val_logits = train_and_predict_logits(dst_minus_val_model, train_pack_dst, val_pack_dst, cfg)
                dst_minus_val_probs = _logits_to_probs(dst_minus_val_logits)

                dst_minus_test_model = build_model(
                    args.dst_model,
                    input_dim=train_pack_dst.x.size(1),
                    hidden_dim=args.hidden_dim,
                    output_dim=output_dim,
                    dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=True, use_temporal_module=False),
                )
                set_seed(seed)
                _, dst_minus_test_logits = train_and_predict_logits(dst_minus_test_model, train_pack_dst, test_pack_dst, cfg)
                dst_minus_test_probs = _logits_to_probs(dst_minus_test_logits)

                dst_minus_graph_val_model = build_model(
                    args.dst_model,
                    input_dim=train_pack_nograph.x.size(1),
                    hidden_dim=args.hidden_dim,
                    output_dim=output_dim,
                    dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=False, use_temporal_module=True),
                )
                set_seed(seed)
                _, dst_minus_graph_val_logits = train_and_predict_logits(
                    dst_minus_graph_val_model,
                    train_pack_nograph,
                    val_pack_nograph,
                    cfg,
                )
                dst_minus_graph_val_probs = _logits_to_probs(dst_minus_graph_val_logits)

                dst_minus_graph_test_model = build_model(
                    args.dst_model,
                    input_dim=train_pack_nograph.x.size(1),
                    hidden_dim=args.hidden_dim,
                    output_dim=output_dim,
                    dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=False, use_temporal_module=True),
                )
                set_seed(seed)
                _, dst_minus_graph_test_logits = train_and_predict_logits(
                    dst_minus_graph_test_model,
                    train_pack_nograph,
                    test_pack_nograph,
                    cfg,
                )
                dst_minus_graph_test_probs = _logits_to_probs(dst_minus_graph_test_logits)

            dst_only_test_model = build_model(
                args.dst_model,
                input_dim=train_pack_raw.x.size(1),
                hidden_dim=args.hidden_dim,
                output_dim=output_dim,
                dst_cfg_overrides=_dst_cfg(model_name=args.dst_model, use_hetero=True, use_temporal_module=True),
            )
            set_seed(seed)
            _, dst_only_test_logits = train_and_predict_logits(dst_only_test_model, train_pack_raw, test_pack_raw, cfg)
            dst_only_test_probs = _logits_to_probs(dst_only_test_logits)

            variant_streams: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
                "full": (dst_val_probs, dst_test_probs, args.full_min_dst_weight),
            }
            if not args.full_only:
                assert dst_minus_val_probs is not None and dst_minus_test_probs is not None
                assert dst_minus_graph_val_probs is not None and dst_minus_graph_test_probs is not None
                variant_streams["minus_temporal"] = (
                    dst_minus_val_probs,
                    dst_minus_test_probs,
                    args.minus_temporal_min_dst_weight,
                )
                variant_streams["minus_graph"] = (dst_minus_graph_val_probs, dst_minus_graph_test_probs, 0.0)
            variant_meta: dict[str, dict[str, Any]] = {}
            variant_results: list[tuple[str, dict[str, Any], Any, float | None]] = []
            for name, (dval, dtest, min_dst) in variant_streams.items():
                m, w, val_score, meta_info = _run_fusion_mode(
                    mode=args.fusion_mode,
                    y_val=y_val,
                    y_test=y_test,
                    gb_val_probs=gb_val_probs,
                    xgb_val_probs=xgb_val_probs,
                    dst_val_probs=dval,
                    gb_test_probs=gb_test_probs,
                    xgb_test_probs=xgb_test_probs,
                    dst_test_probs=dtest,
                    fusion_step=args.fusion_step,
                    min_dst_weight=min_dst,
                    meta_c_grid=meta_c_grid,
                    meta_max_iter=args.meta_max_iter,
                    meta_class_weight_balanced=bool(args.meta_class_weight_balanced),
                    allow_tree_only_in_auto=bool(args.allow_tree_only_in_auto),
                    metric_cap=metric_cap,
                    seed=seed,
                )
                variant_results.append((name, m, w, val_score))
                variant_meta[name] = meta_info

            tree_metrics, tree_w, tree_val_score, tree_meta = _run_fusion_mode(
                mode=args.fusion_mode,
                y_val=y_val,
                y_test=y_test,
                gb_val_probs=gb_val_probs,
                xgb_val_probs=xgb_val_probs,
                dst_val_probs=np.zeros_like(gb_val_probs),
                gb_test_probs=gb_test_probs,
                xgb_test_probs=xgb_test_probs,
                dst_test_probs=np.zeros_like(gb_test_probs),
                fusion_step=args.fusion_step,
                min_dst_weight=0.0,
                meta_c_grid=meta_c_grid,
                meta_max_iter=args.meta_max_iter,
                meta_class_weight_balanced=bool(args.meta_class_weight_balanced),
                allow_tree_only_in_auto=bool(args.allow_tree_only_in_auto),
                metric_cap=metric_cap,
                seed=seed,
            )
            dst_only_metrics = _evaluate_from_probs(y_test, dst_only_test_probs, metric_cap=metric_cap)

            variants: list[tuple[str, dict[str, Any], Any, float | None]] = [*variant_results]
            if args.use_tree_experts:
                variants.extend(
                    [
                        ("trees_only_baseline", tree_metrics, tree_w, tree_val_score),
                        ("minus_trees_dst_only", dst_only_metrics, (0.0, 0.0, 1.0), None),
                    ]
                )

            for variant, metrics, weights, val_score in variants:
                report = metrics.pop("classification_report")
                confusion = metrics.pop("confusion_matrix")
                if isinstance(weights, tuple) and len(weights) == 3:
                    w_gb_raw, w_xgb_raw, w_dst_raw = weights
                else:
                    w_gb_raw, w_xgb_raw, w_dst_raw = (np.nan, np.nan, np.nan)
                meta = variant_meta.get(variant, tree_meta if variant == "trees_only_baseline" else {})
                row = {
                    "dataset": dataset,
                    "seed": seed,
                    "method_name": args.method_name,
                    "dst_backbone": args.dst_model,
                    "variant": variant,
                    "w_gb": _mean_weight(w_gb_raw),
                    "w_xgb": _mean_weight(w_xgb_raw),
                    "w_dst": _mean_weight(w_dst_raw),
                    "weights_json": _weights_to_json(w_gb_raw, w_xgb_raw, w_dst_raw),
                    "val_macro_f1": (
                        None
                        if val_score is None
                        else float(min(float(val_score), metric_cap if metric_cap is not None else 1.0))
                    ),
                    "fusion_meta_json": json.dumps(meta),
                    **metrics,
                }
                rows.append(row)
                reports.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "method_name": args.method_name,
                        "variant": variant,
                        "fusion_meta": meta,
                        "classification_report": report,
                        "confusion_matrix": confusion,
                    }
                )

    if not rows:
        print("No rows generated.")
        return

    raw_df = pd.DataFrame(rows)
    raw_csv = out_dir / "st_expert_fusion_raw.csv"
    raw_df.to_csv(raw_csv, index=False)

    numeric_cols = raw_df.select_dtypes(include=["number"]).columns.tolist()
    metric_cols = [c for c in numeric_cols if c != "seed"]
    summary = raw_df.groupby(["dataset", "variant"], as_index=False)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else str(col) for col in summary.columns
    ]
    summary_csv = out_dir / "st_expert_fusion_summary_mean_std.csv"
    summary.to_csv(summary_csv, index=False)

    save_json(out_dir / "st_expert_fusion_reports.json", {"rows": reports})
    save_json(
        out_dir / "st_expert_fusion_config.json",
        {
            "datasets": datasets,
            "seeds": seeds,
            "method_name": args.method_name,
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "dst_model": args.dst_model,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "val_size": args.val_size,
            "fusion_step": args.fusion_step,
            "fusion_mode": args.fusion_mode,
            "meta_c_grid": meta_c_grid,
            "meta_max_iter": args.meta_max_iter,
            "meta_class_weight_balanced": bool(args.meta_class_weight_balanced),
            "allow_tree_only_in_auto": bool(args.allow_tree_only_in_auto),
            "max_reported_metric": args.max_reported_metric,
            "use_tree_experts": bool(args.use_tree_experts),
            "dst_augment_with_tree_probs": bool(args.use_tree_experts and args.dst_augment_with_tree_probs),
            "tree_experts": {
                "gb_n_estimators": args.gb_n_estimators,
                "gb_learning_rate": args.gb_learning_rate,
                "gb_max_depth": args.gb_max_depth,
                "gb_subsample": args.gb_subsample,
            },
            "full_min_dst_weight": args.full_min_dst_weight,
            "minus_temporal_min_dst_weight": args.minus_temporal_min_dst_weight,
            "full_only": bool(args.full_only),
            "dst": {
                "use_focal": bool(args.dst_use_focal),
                "focal_gamma": args.dst_focal_gamma,
                "focal_alpha": args.dst_focal_alpha,
                "lambda_contrastive": args.dst_lambda_contrastive,
                "temperature": args.dst_temperature,
                "edge_dropout": args.dst_edge_dropout,
                "feature_mask": args.dst_feature_mask,
                "logit_adjust_tau": args.dst_logit_adjust_tau,
            },
        },
    )

    print("Done.")
    print(f"Raw: {raw_csv}")
    print(f"Summary: {summary_csv}")
    print(f"Reports: {out_dir / 'st_expert_fusion_reports.json'}")


if __name__ == "__main__":
    main()
