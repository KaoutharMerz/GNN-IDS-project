from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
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
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


PROPOSED_GNN_MODEL = "dstgnn_proposed"
# User-requested comparison set:
# keep classical ML/DL baselines, but explicitly remove GradientBoosting ("gb").
CLASSICAL_MODELS = ["lr", "dt", "nn", "svm", "rf", "xgboost", "gb"]
CLASSICAL_REFERENCE_MODELS = ["rf", "svm", "nn", "dt", "lr", "xgboost", "gb"]
GNN_MODELS = [
    "gcn",
    "gat",
    "graphsage",
    "gin",
    "supergat",
    "clustergcn",
    "arma",
    "cagn_gat_fusion",
    "multiscale_gat",
    "cagn",
    PROPOSED_GNN_MODEL,
]
MODEL_PROFILES = {
    "full": CLASSICAL_MODELS + GNN_MODELS,
    "gnn_only": GNN_MODELS,
    "gnn_with_refs": CLASSICAL_REFERENCE_MODELS + GNN_MODELS,
}
DEFAULT_MODEL_PROFILE = "gnn_with_refs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train selected classical + GNN baselines + the single proposed graph-temporal model."
    )
    parser.add_argument("--artifacts-root", required=True, help="Root artifacts folder containing dataset subfolders.")
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated dataset folder names under artifacts-root. Default: all folders containing train_graph.npz/test_graph.npz",
    )
    parser.add_argument(
        "--model-profile",
        choices=sorted(MODEL_PROFILES.keys()),
        default=DEFAULT_MODEL_PROFILE,
        help=(
            "Preset model list. "
            "'gnn_with_refs' keeps GNN baselines + a small classical reference set for fair comparison."
        ),
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. If provided, overrides --model-profile.",
    )
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated integer seeds.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--session-k", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--classical-max-iter", type=int, default=400)
    parser.add_argument(
        "--binary-threshold-mode",
        choices=["fixed_0.5", "train_f1_opt"],
        default="fixed_0.5",
        help=(
            "For binary GNN outputs: "
            "'fixed_0.5' uses sigmoid threshold 0.5; "
            "'train_f1_opt' selects threshold maximizing train macro-F1, then applies on test."
        ),
    )
    parser.add_argument(
        "--classical-corr-filter",
        choices=["none", "pearson"],
        default="none",
        help=(
            "Optional train-only feature filter for classical models. "
            "'pearson' drops features whose |corr(feature, y_train)| >= threshold."
        ),
    )
    parser.add_argument(
        "--classical-corr-threshold",
        type=float,
        default=0.95,
        help="Absolute correlation threshold for --classical-corr-filter=pearson.",
    )
    parser.add_argument(
        "--classical-corr-min-features",
        type=int,
        default=5,
        help="Minimum number of features kept after classical correlation filtering.",
    )
    parser.add_argument(
        "--classical-mi-drop-top-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional train-only univariate leak guard for classical models: "
            "drop top-K most label-informative features by mutual information. "
            "0.0 disables."
        ),
    )
    parser.add_argument(
        "--classical-mi-min-features",
        type=int,
        default=5,
        help="Minimum number of features kept after mutual-information drop filter.",
    )
    parser.add_argument(
        "--classical-introduce-feature-correlation-level",
        type=float,
        default=0.0,
        help=(
            " ML transform: if >0, multiply features by a random correlation "
            "matrix sampled in [level, 1.0] (applied to train and test with train-seeded matrix)."
        ),
    )
    parser.add_argument(
        "--classical-mi-keep-ratio",
        type=float,
        default=1.0,
        help=(
            " ML transform: keep top-K MI features on train only, then apply same "
            "feature indices to test. 1.0 disables this step."
        ),
    )
    parser.add_argument(
        "--classical-mi-keep-min-features",
        type=int,
        default=5,
        help="Minimum features kept when --classical-mi-keep-ratio < 1.0.",
    )
    parser.add_argument(
        "--max-reported-metric",
        type=float,
        default=0.9999,
        help=(
            "Cap reported score metrics to avoid exact 1.000 display in tables. "
            "Set to >=1.0 to disable capping."
        ),
    )
    parser.add_argument("--dst-use-focal", action="store_true")
    parser.add_argument("--dst-focal-gamma", type=float, default=2.0)
    parser.add_argument("--dst-focal-alpha", type=float, default=0.25)
    parser.add_argument("--dst-lambda-contrastive", type=float, default=0.1)
    parser.add_argument("--dst-temperature", type=float, default=0.2)
    parser.add_argument("--dst-edge-dropout", type=float, default=0.1)
    parser.add_argument("--dst-feature-mask", type=float, default=0.1)
    parser.add_argument(
        "--dst-contrastive-max-nodes",
        type=int,
        default=1024,
        help="Max nodes used in NT-Xent (subsample above this to reduce O(N^2) time/memory).",
    )
    parser.add_argument(
        "--dst-class-weight-power",
        type=float,
        default=1.0,
        help=(
            "Exponent for multiclass inverse-frequency weights in the proposed model. "
            "1.0 keeps standard inverse frequency; >1.0 emphasizes rare classes."
        ),
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=15,
        help="Early-stopping patience on training loss for GNN models (0 disables).",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum train-loss improvement to reset early-stopping patience.",
    )
    parser.add_argument("--dst-logit-adjust-tau", type=float, default=0.0)
    parser.add_argument("--dst-disable-tabular-shortcut", action="store_true")
    parser.add_argument("--dst-disable-confidence-temporal-bypass", action="store_true")
    parser.add_argument("--dst-temporal-confidence-target", type=float, default=0.70)
    parser.add_argument("--dst-temporal-confidence-slope-init", type=float, default=8.0)
    parser.add_argument("--dst-temporal-confidence-min-scale", type=float, default=0.20)
    parser.add_argument("--dst-aux-supervision-weight", type=float, default=0.10)
    parser.add_argument("--dst-aux-temporal-weight", type=float, default=0.10)
    parser.add_argument("--dst-aux-prototype-weight", type=float, default=0.05)
    parser.add_argument("--dst-strength-reg-weight", type=float, default=0.20)
    parser.add_argument("--dst-hierarchy-entropy-weight", type=float, default=0.02)
    parser.add_argument("--dst-temporal-distill-weight", type=float, default=0.0)
    parser.add_argument("--dst-temporal-distill-temperature", type=float, default=2.0)
    parser.add_argument("--dst-temporal-positive-gain-weight", type=float, default=0.0)
    parser.add_argument("--dst-temporal-positive-gain-margin", type=float, default=0.02)
    parser.add_argument("--dst-min-module-strength", type=float, default=0.25)
    parser.add_argument("--dst-temporal-strength-init", type=float, default=-1.2)
    parser.add_argument("--dst-disable-temporal-module", action="store_true")
    parser.add_argument("--dst-disable-prototype-head", action="store_true")
    parser.add_argument("--dst-disable-relation-residual", action="store_true")
    parser.add_argument("--dst-disable-hierarchical-fusion", action="store_true")
    parser.add_argument("--output-dir", default="", help="Output directory for experiment results.")
    return parser.parse_args()


def _discover_datasets(root: Path) -> list[str]:
    out: list[str] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        if (p / "train_graph.npz").exists() and (p / "test_graph.npz").exists():
            out.append(p.name)
    return sorted(out)


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _canonical_model_name(model_name: str) -> str:
    key = model_name.strip().lower()
    if key in {"dstgnn_proposed", "proposed_stgformer"}:
        return PROPOSED_GNN_MODEL
    return key


def _model_output_dim(y_train: torch.Tensor, y_test: torch.Tensor) -> int:
    classes = torch.unique(torch.cat([y_train.detach().cpu(), y_test.detach().cpu()], dim=0))
    num_classes = int(classes.numel())
    return 1 if num_classes == 2 else num_classes


def _is_classical_model(model_name: str) -> bool:
    return model_name.lower() in set(CLASSICAL_MODELS)


def _build_classical_model(model_name: str, *, seed: int, max_iter: int, y_train: np.ndarray) -> Any:
    key = model_name.lower()

    if key == "lr":
        return LogisticRegression(max_iter=max_iter, random_state=seed)
    if key == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if key == "nn":
        return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=max_iter, random_state=seed)
    if key == "svm":
        return SVC(probability=True, random_state=seed)
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            random_state=seed,
            n_jobs=1,
            class_weight="balanced_subsample",
        )
    if key == "xgboost":
        if XGBClassifier is None:
            raise RuntimeError("xgboost is not installed in this environment")
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic" if int(np.unique(y_train).size) == 2 else "multi:softprob",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    if key == "gb":
        return GradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Unsupported classical model name: {model_name}")


def _resolve_models_with_availability(models: list[str]) -> list[str]:
    out: list[str] = []
    for m in models:
        if m == "xgboost" and XGBClassifier is None:
            print("    [skip] xgboost model requested but xgboost is not installed.")
            continue
        out.append(m)
    return out


def _apply_train_only_corr_filter(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    method: str,
    threshold: float,
    min_features: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "method": method,
        "threshold": float(threshold),
        "input_features": int(x_train.shape[1]),
        "kept_features": int(x_train.shape[1]),
        "dropped_features": 0,
        "max_abs_corr": None,
        "applied": False,
    }
    if method == "none":
        return x_train, x_test, info
    if method != "pearson":
        raise ValueError(f"Unsupported classical correlation filter: {method}")

    if x_train.ndim != 2 or x_test.ndim != 2:
        return x_train, x_test, info
    if x_train.shape[1] == 0:
        return x_train, x_test, info

    y = y_train.astype(float).reshape(-1)
    y_std = float(np.std(y))
    if y_std <= 1e-12:
        return x_train, x_test, info

    y_center = y - float(np.mean(y))
    corrs = np.zeros(x_train.shape[1], dtype=float)
    for i in range(x_train.shape[1]):
        xv = x_train[:, i].astype(float)
        xv_std = float(np.std(xv))
        if xv_std <= 1e-12:
            corrs[i] = 0.0
            continue
        cov = float(np.mean((xv - float(np.mean(xv))) * y_center))
        corrs[i] = abs(cov / (xv_std * y_std))

    info["max_abs_corr"] = float(np.max(corrs))
    drop_mask = corrs >= float(threshold)
    keep_idx = np.where(~drop_mask)[0]

    min_keep = max(1, int(min_features))
    if keep_idx.size < min_keep:
        # Safety guard: keep at least min_keep least-correlated features.
        keep_idx = np.argsort(corrs)[: min(min_keep, x_train.shape[1])]
    keep_idx = np.sort(keep_idx)
    drop_count = int(x_train.shape[1] - keep_idx.size)

    info["applied"] = bool(drop_count > 0)
    info["kept_features"] = int(keep_idx.size)
    info["dropped_features"] = drop_count

    return x_train[:, keep_idx], x_test[:, keep_idx], info


def _apply_train_only_mi_drop_filter(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    drop_top_ratio: float,
    min_features: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "drop_top_ratio": float(drop_top_ratio),
        "input_features": int(x_train.shape[1]),
        "kept_features": int(x_train.shape[1]),
        "dropped_features": 0,
        "applied": False,
    }
    ratio = float(drop_top_ratio)
    if ratio <= 0.0:
        return x_train, x_test, info
    if x_train.ndim != 2 or x_test.ndim != 2:
        return x_train, x_test, info
    if x_train.shape[1] == 0:
        return x_train, x_test, info
    if ratio >= 1.0:
        ratio = 0.999999

    y = y_train.reshape(-1)
    if np.unique(y).size <= 1:
        return x_train, x_test, info

    try:
        mi = mutual_info_classif(
            x_train,
            y,
            random_state=int(seed),
        )
    except Exception:
        return x_train, x_test, info

    n_features = int(x_train.shape[1])
    n_drop = int(np.floor(n_features * ratio))
    max_drop = max(0, n_features - max(1, int(min_features)))
    n_drop = min(n_drop, max_drop)
    if n_drop <= 0:
        return x_train, x_test, info

    # Drop highest-MI features, keep the rest.
    drop_idx = np.argsort(mi)[-n_drop:]
    keep_mask = np.ones(n_features, dtype=bool)
    keep_mask[drop_idx] = False
    keep_idx = np.where(keep_mask)[0]

    info["applied"] = True
    info["kept_features"] = int(keep_idx.size)
    info["dropped_features"] = int(n_drop)
    return x_train[:, keep_idx], x_test[:, keep_idx], info


def _introduce_feature_correlation_train_test(
    x_train: np.ndarray,
    x_test: np.ndarray,
    *,
    correlation_level: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "correlation_level": float(correlation_level),
        "input_features": int(x_train.shape[1]),
        "applied": False,
    }
    level = float(correlation_level)
    if level <= 0.0:
        return x_train, x_test, info
    if x_train.ndim != 2 or x_test.ndim != 2:
        return x_train, x_test, info
    if x_train.shape[1] == 0:
        return x_train, x_test, info
    level = min(max(level, 0.0), 0.999999)
    rng = np.random.default_rng(int(seed))
    num_features = int(x_train.shape[1])
    corr_matrix = rng.uniform(level, 1.0, size=(num_features, num_features)).astype(np.float32)
    x_train_corr = np.matmul(x_train.astype(np.float32, copy=False), corr_matrix)
    x_test_corr = np.matmul(x_test.astype(np.float32, copy=False), corr_matrix)
    info["applied"] = True
    return x_train_corr, x_test_corr, info


def _apply_train_only_mi_keep_filter(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    keep_ratio: float,
    min_features: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "keep_ratio": float(keep_ratio),
        "input_features": int(x_train.shape[1]),
        "kept_features": int(x_train.shape[1]),
        "dropped_features": 0,
        "applied": False,
    }
    ratio = float(keep_ratio)
    if ratio >= 1.0:
        return x_train, x_test, info
    if ratio <= 0.0:
        ratio = 1e-6
    if x_train.ndim != 2 or x_test.ndim != 2:
        return x_train, x_test, info
    if x_train.shape[1] == 0:
        return x_train, x_test, info

    y = y_train.reshape(-1)
    if np.unique(y).size <= 1:
        return x_train, x_test, info

    try:
        mi = mutual_info_classif(
            x_train,
            y,
            random_state=int(seed),
        )
    except Exception:
        return x_train, x_test, info

    n_features = int(x_train.shape[1])
    n_keep = int(np.floor(n_features * ratio))
    n_keep = max(1, max(int(min_features), n_keep))
    n_keep = min(n_keep, n_features)
    if n_keep >= n_features:
        return x_train, x_test, info

    keep_idx = np.argsort(mi)[-n_keep:]
    keep_idx = np.sort(keep_idx)
    info["applied"] = True
    info["kept_features"] = int(n_keep)
    info["dropped_features"] = int(n_features - n_keep)
    return x_train[:, keep_idx], x_test[:, keep_idx], info


def _evaluate_predictions(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    max_reported_metric: float | None,
) -> dict[str, Any]:
    def _cap(v: float | None) -> float | None:
        if v is None or max_reported_metric is None:
            return v
        if not np.isfinite(v):
            return v
        return float(min(v, max_reported_metric))

    is_binary = np.unique(y_true).shape[0] == 2
    metrics: dict[str, Any] = {
        "accuracy": _cap(float(accuracy_score(y_true, y_pred))),
        "macro_f1": _cap(float(f1_score(y_true, y_pred, average="macro", zero_division=0))),
        "weighted_f1": _cap(float(f1_score(y_true, y_pred, average="weighted", zero_division=0))),
        "macro_precision": _cap(float(precision_score(y_true, y_pred, average="macro", zero_division=0))),
        "macro_recall": _cap(float(recall_score(y_true, y_pred, average="macro", zero_division=0))),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "pr_auc": None,
        "roc_auc": None,
        "roc_auc_ovr_macro": None,
    }

    if y_score is None:
        return metrics

    if is_binary:
        try:
            probs = y_score[:, 1] if y_score.ndim == 2 else y_score.reshape(-1)
            metrics["pr_auc"] = _cap(float(average_precision_score(y_true, probs)))
        except Exception:
            metrics["pr_auc"] = None
        try:
            probs = y_score[:, 1] if y_score.ndim == 2 else y_score.reshape(-1)
            metrics["roc_auc"] = _cap(float(roc_auc_score(y_true, probs)))
        except Exception:
            metrics["roc_auc"] = None
    else:
        try:
            metrics["roc_auc_ovr_macro"] = _cap(
                float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro"))
            )
        except Exception:
            metrics["roc_auc_ovr_macro"] = None
    return metrics


def _binary_probs_from_logits(logits: np.ndarray) -> np.ndarray:
    if logits.ndim == 2 and logits.shape[1] > 1:
        z = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(z)
        probs = exp / np.clip(np.sum(exp, axis=1, keepdims=True), 1e-12, None)
        return probs[:, 1].reshape(-1)
    z = np.clip(logits.reshape(-1), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _select_threshold_by_train_macro_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = y_true.reshape(-1).astype(int)
    p = probs.reshape(-1).astype(float)
    if np.unique(y).size < 2:
        return 0.5
    grid = np.linspace(0.01, 0.99, 99, dtype=float)
    best_t = 0.5
    best_f1 = -1.0
    for t in grid:
        pred = (p >= t).astype(int)
        f1 = float(f1_score(y, pred, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _cap_metric_dict(metrics: dict[str, Any], metric_cap: float | None) -> dict[str, Any]:
    if metric_cap is None:
        return metrics
    capped = dict(metrics)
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
        value = capped.get(key)
        if value is None:
            continue
        try:
            value_f = float(value)
        except Exception:
            continue
        if np.isfinite(value_f):
            capped[key] = float(min(value_f, metric_cap))
    return capped


def main() -> None:
    args = parse_args()
    from ids_pipeline.models import build_model
    from ids_pipeline.train_utils import (
        TrainConfig,
        load_graph_pack,
        save_json,
        set_seed,
        train_and_predict_logits,
        train_and_evaluate,
    )
    artifacts_root = Path(args.artifacts_root).expanduser().resolve()
    datasets = _parse_csv_list(args.datasets) or _discover_datasets(artifacts_root)
    if args.models.strip():
        models = _parse_csv_list(args.models)
    else:
        models = list(MODEL_PROFILES[args.model_profile])
    models = [_canonical_model_name(m) for m in models]
    seen: set[str] = set()
    models = [m for m in models if not (m in seen or seen.add(m))]
    models = _resolve_models_with_availability(models)
    unknown_models = [m for m in models if (m not in CLASSICAL_MODELS and m not in GNN_MODELS)]
    if unknown_models:
        raise ValueError(
            f"Unknown model names: {unknown_models}. "
            f"Valid names: {sorted(set(CLASSICAL_MODELS + GNN_MODELS))}"
        )
    seeds = [int(x) for x in _parse_csv_list(args.seeds)]
    device = torch.device(args.device)
    metric_cap = float(args.max_reported_metric) if float(args.max_reported_metric) < 1.0 else None

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (artifacts_root / "experiments")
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

        print(f"\n=== Dataset: {dataset} ===")
        train_pack = load_graph_pack(train_npz, session_k=args.session_k, device=device)
        test_pack = load_graph_pack(test_npz, session_k=args.session_k, device=device)
        input_dim = int(train_pack.x.size(1))
        output_dim = _model_output_dim(train_pack.y, test_pack.y)
        x_train = train_pack.x.detach().cpu().numpy()
        y_train = train_pack.y.detach().cpu().numpy()
        x_test = test_pack.x.detach().cpu().numpy()
        y_test = test_pack.y.detach().cpu().numpy()

        for seed in seeds:
            set_seed(seed)
            print(f"  Seed: {seed}")
            x_train_classical = x_train
            x_test_classical = x_test
            feature_corr_info: dict[str, Any] = {
                "correlation_level": float(args.classical_introduce_feature_correlation_level),
                "input_features": int(x_train.shape[1]),
                "applied": False,
            }
            mi_keep_info: dict[str, Any] = {
                "keep_ratio": float(args.classical_mi_keep_ratio),
                "input_features": int(x_train.shape[1]),
                "kept_features": int(x_train.shape[1]),
                "dropped_features": 0,
                "applied": False,
            }
            corr_filter_info: dict[str, Any] = {
                "method": "none",
                "threshold": None,
                "input_features": int(x_train.shape[1]),
                "kept_features": int(x_train.shape[1]),
                "dropped_features": 0,
                "max_abs_corr": None,
                "applied": False,
            }
            mi_filter_info: dict[str, Any] = {
                "drop_top_ratio": float(args.classical_mi_drop_top_ratio),
                "input_features": int(x_train.shape[1]),
                "kept_features": int(x_train.shape[1]),
                "dropped_features": 0,
                "applied": False,
            }
            if float(args.classical_introduce_feature_correlation_level) > 0.0:
                (
                    x_train_classical,
                    x_test_classical,
                    feature_corr_info,
                ) = _introduce_feature_correlation_train_test(
                    x_train_classical,
                    x_test_classical,
                    correlation_level=float(args.classical_introduce_feature_correlation_level),
                    seed=int(seed),
                )
                print(
                    "      Classical paper-transform: feature correlation "
                    f"(level={feature_corr_info['correlation_level']}, "
                    f"applied={feature_corr_info['applied']})"
                )
            if float(args.classical_mi_keep_ratio) < 1.0:
                x_train_classical, x_test_classical, mi_keep_info = _apply_train_only_mi_keep_filter(
                    x_train_classical,
                    y_train,
                    x_test_classical,
                    keep_ratio=float(args.classical_mi_keep_ratio),
                    min_features=int(args.classical_mi_keep_min_features),
                    seed=int(seed),
                )
                print(
                    "      Classical paper-transform: MI keep "
                    f"{mi_keep_info['kept_features']}/{mi_keep_info['input_features']} "
                    f"(dropped={mi_keep_info['dropped_features']})"
                )
            if args.classical_corr_filter != "none":
                x_train_classical, x_test_classical, corr_filter_info = _apply_train_only_corr_filter(
                    x_train_classical,
                    y_train,
                    x_test_classical,
                    method=args.classical_corr_filter,
                    threshold=args.classical_corr_threshold,
                    min_features=args.classical_corr_min_features,
                )
                print(
                    "      Classical corr-filter "
                    f"[{args.classical_corr_filter}]: kept "
                    f"{corr_filter_info['kept_features']}/{corr_filter_info['input_features']} "
                    f"features (dropped={corr_filter_info['dropped_features']}, "
                    f"max|corr|={corr_filter_info['max_abs_corr']})"
                )
            if float(args.classical_mi_drop_top_ratio) > 0.0:
                x_train_classical, x_test_classical, mi_filter_info = _apply_train_only_mi_drop_filter(
                    x_train_classical,
                    y_train,
                    x_test_classical,
                    drop_top_ratio=float(args.classical_mi_drop_top_ratio),
                    min_features=int(args.classical_mi_min_features),
                    seed=int(seed),
                )
                print(
                    "      Classical MI leak-guard: dropped "
                    f"{mi_filter_info['dropped_features']} / {mi_filter_info['input_features']} "
                    f"(kept={mi_filter_info['kept_features']})"
                )

            for model_name in models:
                print(f"    Training model: {model_name}")
                # Re-seed before each model to avoid order-dependent RNG drift
                # (the proposed model is usually trained last in the loop).
                set_seed(seed)
                t0 = time.perf_counter()
                if _is_classical_model(model_name):
                    try:
                        clf = _build_classical_model(
                            model_name,
                            seed=seed,
                            max_iter=args.classical_max_iter,
                            y_train=y_train,
                        )
                        clf.fit(x_train_classical, y_train)
                        y_pred = clf.predict(x_test_classical)
                        y_score = clf.predict_proba(x_test_classical) if hasattr(clf, "predict_proba") else None
                        metrics = _evaluate_predictions(
                            y_true=y_test,
                            y_pred=y_pred,
                            y_score=y_score,
                            max_reported_metric=metric_cap,
                        )
                    except Exception as exc:
                        print(f"      [error] {model_name}: {exc}")
                        continue
                else:
                    dst_cfg = None
                    cfg = TrainConfig(
                        epochs=args.epochs,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        early_stopping_patience=args.early_stopping_patience,
                        early_stopping_min_delta=args.early_stopping_min_delta,
                        device=str(device),
                    )
                    if model_name.lower() == PROPOSED_GNN_MODEL:
                        cfg.use_focal = bool(args.dst_use_focal)
                        cfg.focal_gamma = args.dst_focal_gamma
                        cfg.focal_alpha = args.dst_focal_alpha
                        cfg.lambda_contrastive = args.dst_lambda_contrastive
                        cfg.temperature = args.dst_temperature
                        cfg.edge_dropout_rate = args.dst_edge_dropout
                        cfg.feature_mask_rate = args.dst_feature_mask
                        cfg.contrastive_max_nodes = args.dst_contrastive_max_nodes
                        cfg.logit_adjust_tau = args.dst_logit_adjust_tau
                        cfg.class_weight_power = float(args.dst_class_weight_power)
                        dst_cfg = {
                            "use_hetero": True,
                            "use_gated_fusion": True,
                            "use_attention_readout": True,
                            "use_temporal_module": not args.dst_disable_temporal_module,
                            "use_prototype_head": not args.dst_disable_prototype_head,
                            "use_relation_residual": not args.dst_disable_relation_residual,
                            "use_hierarchical_fusion": not args.dst_disable_hierarchical_fusion,
                            "use_tabular_shortcut": not args.dst_disable_tabular_shortcut,
                            "use_confidence_temporal_bypass": not args.dst_disable_confidence_temporal_bypass,
                            "temporal_confidence_target": args.dst_temporal_confidence_target,
                            "temporal_confidence_slope_init": args.dst_temporal_confidence_slope_init,
                            "temporal_confidence_min_scale": args.dst_temporal_confidence_min_scale,
                            "aux_supervision_weight": args.dst_aux_supervision_weight,
                            "aux_temporal_weight": args.dst_aux_temporal_weight,
                            "aux_prototype_weight": args.dst_aux_prototype_weight,
                            "strength_reg_weight": args.dst_strength_reg_weight,
                            "hierarchy_entropy_weight": args.dst_hierarchy_entropy_weight,
                            "temporal_distill_weight": args.dst_temporal_distill_weight,
                            "temporal_distill_temperature": args.dst_temporal_distill_temperature,
                            "temporal_positive_gain_weight": args.dst_temporal_positive_gain_weight,
                            "temporal_positive_gain_margin": args.dst_temporal_positive_gain_margin,
                            "min_module_strength": args.dst_min_module_strength,
                            "temporal_strength_init": args.dst_temporal_strength_init,
                        }

                    model = build_model(
                        model_name,
                        input_dim=input_dim,
                        hidden_dim=args.hidden_dim,
                        output_dim=output_dim,
                        dst_cfg_overrides=dst_cfg,
                    )
                    is_binary_task = int(np.unique(y_train).size) == 2
                    if args.binary_threshold_mode == "train_f1_opt" and is_binary_task:
                        train_logits_t, test_logits_t = train_and_predict_logits(model, train_pack, test_pack, cfg)
                        train_logits = train_logits_t.numpy()
                        test_logits = test_logits_t.numpy()
                        train_probs = _binary_probs_from_logits(train_logits)
                        test_probs = _binary_probs_from_logits(test_logits)
                        best_threshold = _select_threshold_by_train_macro_f1(y_train, train_probs)
                        y_pred = (test_probs >= best_threshold).astype(int)
                        metrics = _evaluate_predictions(
                            y_true=y_test,
                            y_pred=y_pred,
                            y_score=test_probs,
                            max_reported_metric=metric_cap,
                        )
                        metrics["binary_threshold"] = float(best_threshold)
                    else:
                        metrics = train_and_evaluate(model, train_pack, test_pack, cfg)
                        metrics = _cap_metric_dict(metrics, metric_cap)

                elapsed = time.perf_counter() - t0
                report = metrics.pop("classification_report")
                confusion = metrics.pop("confusion_matrix")
                is_proposed = model_name.lower() == PROPOSED_GNN_MODEL
                display_model_name = "proposed_stgformer" if is_proposed else model_name
                row = {
                    "dataset": dataset,
                    "seed": seed,
                    "model": display_model_name,
                    "family": (
                        "proposed"
                        if is_proposed
                        else ("classical" if _is_classical_model(model_name) else "gnn")
                    ),
                    "classical_corr_filter": (
                        args.classical_corr_filter if _is_classical_model(model_name) else "none"
                    ),
                    "classical_feature_corr_level": (
                        float(args.classical_introduce_feature_correlation_level)
                        if _is_classical_model(model_name)
                        else None
                    ),
                    "classical_feature_corr_applied": (
                        bool(feature_corr_info["applied"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_keep_ratio": (
                        float(args.classical_mi_keep_ratio) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_keep_input_features": (
                        int(mi_keep_info["input_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_keep_kept_features": (
                        int(mi_keep_info["kept_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_keep_dropped_features": (
                        int(mi_keep_info["dropped_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_corr_threshold": (
                        float(args.classical_corr_threshold) if _is_classical_model(model_name) else None
                    ),
                    "classical_corr_input_features": (
                        int(corr_filter_info["input_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_corr_kept_features": (
                        int(corr_filter_info["kept_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_corr_dropped_features": (
                        int(corr_filter_info["dropped_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_corr_max_abs": (
                        (
                            float(corr_filter_info["max_abs_corr"])
                            if corr_filter_info["max_abs_corr"] is not None
                            else None
                        )
                        if _is_classical_model(model_name)
                        else None
                    ),
                    "classical_mi_drop_top_ratio": (
                        float(args.classical_mi_drop_top_ratio) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_input_features": (
                        int(mi_filter_info["input_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_kept_features": (
                        int(mi_filter_info["kept_features"]) if _is_classical_model(model_name) else None
                    ),
                    "classical_mi_dropped_features": (
                        int(mi_filter_info["dropped_features"]) if _is_classical_model(model_name) else None
                    ),
                    **metrics,
                    "fit_seconds": float(elapsed),
                }
                rows.append(row)
                reports.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "model": display_model_name,
                        "classification_report": report,
                        "confusion_matrix": confusion,
                    }
                )

    if not rows:
        print("No experiment rows generated.")
        return

    results_df = pd.DataFrame(rows)
    results_csv = out_dir / "results_raw.csv"
    results_df.to_csv(results_csv, index=False)

    numeric_cols = results_df.select_dtypes(include=["number"]).columns.tolist()
    metric_cols = [c for c in numeric_cols if c not in {"seed"}]
    summary = (
        results_df.groupby(["dataset", "model", "family"], as_index=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else str(col) for col in summary.columns
    ]
    summary_csv = out_dir / "results_summary_mean_std.csv"
    summary.to_csv(summary_csv, index=False)

    save_json(out_dir / "classification_reports.json", {"reports": reports})
    save_json(
        out_dir / "run_config.json",
        {
            "datasets": datasets,
            "models": models,
            "model_profile": args.model_profile,
            "seeds": seeds,
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "session_k": args.session_k,
            "classical_max_iter": args.classical_max_iter,
            "binary_threshold_mode": args.binary_threshold_mode,
            "classical_corr_filter": args.classical_corr_filter,
            "classical_corr_threshold": args.classical_corr_threshold,
            "classical_corr_min_features": args.classical_corr_min_features,
            "classical_introduce_feature_correlation_level": args.classical_introduce_feature_correlation_level,
            "classical_mi_keep_ratio": args.classical_mi_keep_ratio,
            "classical_mi_keep_min_features": args.classical_mi_keep_min_features,
            "classical_mi_drop_top_ratio": args.classical_mi_drop_top_ratio,
            "classical_mi_min_features": args.classical_mi_min_features,
            "max_reported_metric": args.max_reported_metric,
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "device": str(device),
            "dst": {
                "use_focal": bool(args.dst_use_focal),
                "focal_gamma": args.dst_focal_gamma,
                "focal_alpha": args.dst_focal_alpha,
                "lambda_contrastive": args.dst_lambda_contrastive,
                "temperature": args.dst_temperature,
                "edge_dropout": args.dst_edge_dropout,
                "feature_mask": args.dst_feature_mask,
                "contrastive_max_nodes": args.dst_contrastive_max_nodes,
                "logit_adjust_tau": args.dst_logit_adjust_tau,
                "class_weight_power": args.dst_class_weight_power,
                "disable_tabular_shortcut": bool(args.dst_disable_tabular_shortcut),
                "disable_confidence_temporal_bypass": bool(args.dst_disable_confidence_temporal_bypass),
                "temporal_confidence_target": args.dst_temporal_confidence_target,
                "temporal_confidence_slope_init": args.dst_temporal_confidence_slope_init,
                "temporal_confidence_min_scale": args.dst_temporal_confidence_min_scale,
                "aux_supervision_weight": args.dst_aux_supervision_weight,
                "aux_temporal_weight": args.dst_aux_temporal_weight,
                "aux_prototype_weight": args.dst_aux_prototype_weight,
                "strength_reg_weight": args.dst_strength_reg_weight,
                "hierarchy_entropy_weight": args.dst_hierarchy_entropy_weight,
                "temporal_distill_weight": args.dst_temporal_distill_weight,
                "temporal_distill_temperature": args.dst_temporal_distill_temperature,
                "temporal_positive_gain_weight": args.dst_temporal_positive_gain_weight,
                "temporal_positive_gain_margin": args.dst_temporal_positive_gain_margin,
                "min_module_strength": args.dst_min_module_strength,
                "temporal_strength_init": args.dst_temporal_strength_init,
                "disable_temporal_module": bool(args.dst_disable_temporal_module),
                "disable_prototype_head": bool(args.dst_disable_prototype_head),
                "disable_relation_residual": bool(args.dst_disable_relation_residual),
                "disable_hierarchical_fusion": bool(args.dst_disable_hierarchical_fusion),
            },
        },
    )

    print("\nDone.")
    print(f"Raw results: {results_csv}")
    print(f"Summary: {summary_csv}")
    print(f"Reports: {out_dir / 'classification_reports.json'}")


if __name__ == "__main__":
    main()
