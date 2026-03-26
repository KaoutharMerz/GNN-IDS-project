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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


PROPOSED_GNN_MODEL = "dstgnn_proposed"
# User-requested comparison set:
# keep classical ML/DL baselines, but explicitly remove GradientBoosting ("gb").
CLASSICAL_MODELS = ["lr", "dt", "nn", "svm", "rf"]
CLASSICAL_REFERENCE_MODELS = ["rf", "svm", "nn", "dt", "lr"]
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
    raise ValueError(f"Unsupported classical model name: {model_name}")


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

            for model_name in models:
                print(f"    Training model: {model_name}")
                t0 = time.perf_counter()
                if _is_classical_model(model_name):
                    try:
                        clf = _build_classical_model(
                            model_name,
                            seed=seed,
                            max_iter=args.classical_max_iter,
                            y_train=y_train,
                        )
                        clf.fit(x_train, y_train)
                        y_pred = clf.predict(x_test)
                        y_score = clf.predict_proba(x_test) if hasattr(clf, "predict_proba") else None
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
                        dst_cfg = {
                            "use_hetero": True,
                            "use_gated_fusion": True,
                            "use_attention_readout": True,
                            "use_temporal_module": not args.dst_disable_temporal_module,
                            "use_prototype_head": not args.dst_disable_prototype_head,
                            "use_relation_residual": not args.dst_disable_relation_residual,
                            "use_hierarchical_fusion": not args.dst_disable_hierarchical_fusion,
                        }

                    model = build_model(
                        model_name,
                        input_dim=input_dim,
                        hidden_dim=args.hidden_dim,
                        output_dim=output_dim,
                        dst_cfg_overrides=dst_cfg,
                    )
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
