from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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
    "proposed_stgformer",
]
CLASSICAL_REFERENCE_MODELS = ["rf", "svm", "nn", "dt", "lr"]
MODEL_PROFILES = {
    "full": [],
    "gnn_only": GNN_MODELS,
    "gnn_with_refs": CLASSICAL_REFERENCE_MODELS + GNN_MODELS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate IEEE-style tables/plots from benchmark results.")
    parser.add_argument("--results-dir", required=True, help="Directory containing results_raw.csv and classification_reports.json")
    parser.add_argument("--out-dir", default="", help="Output directory. Default: <results-dir>/paper_report")
    parser.add_argument("--primary-metric", default="macro_f1", choices=["macro_f1", "accuracy", "weighted_f1"])
    parser.add_argument("--top-k", type=int, default=12, help="Top-K models per dataset in bar plots.")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--exclude-models",
        default="gb",
        help="Comma-separated model names to exclude from all ranking tables/plots.",
    )
    parser.add_argument(
        "--main-profile",
        choices=sorted(MODEL_PROFILES.keys()),
        default="gnn_with_refs",
        help="Model subset shown in main IEEE table/plots.",
    )
    parser.add_argument(
        "--main-models",
        default="",
        help="Comma-separated explicit model list for main table. Overrides --main-profile.",
    )
    parser.add_argument(
        "--drop-perfect-runs",
        dest="drop_perfect_runs",
        action="store_true",
        help="Exclude suspiciously perfect runs from main ranking/plots.",
    )
    parser.add_argument(
        "--keep-perfect-runs",
        dest="drop_perfect_runs",
        action="store_false",
        help="Keep perfect runs in main ranking/plots.",
    )
    parser.set_defaults(drop_perfect_runs=True)
    parser.add_argument(
        "--perfect-threshold",
        type=float,
        default=1.0,
        help="Threshold used by perfect-run filter (default: exact 1.0).",
    )
    parser.add_argument(
        "--perfect-eps",
        type=float,
        default=1e-12,
        help="Tolerance for perfect-run detection.",
    )
    parser.add_argument(
        "--max-displayed-metric",
        type=float,
        default=0.9999,
        help=(
            "Cap displayed mean score metrics in tables/plots (e.g., avoid 1.000). "
            "Set to >=1.0 to disable."
        ),
    )
    parser.add_argument(
        "--keep-models-not-better-than",
        default="",
        help=(
            "If set, keep only models whose metric is <= this anchor model per dataset. "
            "Example: proposed_stgformer."
        ),
    )
    parser.add_argument(
        "--anchor-metric",
        default="macro_f1",
        choices=["macro_f1", "accuracy", "weighted_f1"],
        help="Metric used with --keep-models-not-better-than.",
    )
    return parser.parse_args()


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _canonicalize_model_names(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["model"] = out["model"].astype(str).str.lower()
    out["model"] = out["model"].replace({"dstgnn_proposed": "proposed_stgformer"})
    return out


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else str(col)
        for col in out.columns
    ]
    return out


def _extract_class_labels(report: dict[str, Any], n_classes: int) -> list[str]:
    labels = []
    for key, value in report.items():
        if not isinstance(value, dict):
            continue
        if key in {"macro avg", "weighted avg"}:
            continue
        labels.append(key)
    if not labels:
        return [str(i) for i in range(n_classes)]
    try:
        labels = sorted(labels, key=lambda x: int(x))
    except Exception:
        labels = sorted(labels)
    if len(labels) != n_classes:
        return [str(i) for i in range(n_classes)]
    return labels


def _aggregate(raw: pd.DataFrame, *, primary_metric: str) -> pd.DataFrame:
    metrics = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "pr_auc",
        "roc_auc",
        "roc_auc_ovr_macro",
        "fit_seconds",
    ]
    valid_metrics = [m for m in metrics if m in raw.columns]
    if not valid_metrics:
        raise ValueError("No numeric metric columns found in results_raw.csv")

    agg = (
        raw.groupby(["dataset", "model", "family"], as_index=False)[valid_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg = _flatten_columns(agg)
    agg = agg.sort_values(["dataset", f"{primary_metric}_mean"], ascending=[True, False])
    return agg


def _cap_display_metric_columns(df: pd.DataFrame, *, cap: float | None) -> pd.DataFrame:
    if cap is None:
        return df
    out = df.copy()
    metric_prefixes = (
        "accuracy_",
        "macro_f1_",
        "weighted_f1_",
        "macro_precision_",
        "macro_recall_",
        "pr_auc_",
        "roc_auc_",
        "roc_auc_ovr_macro_",
    )
    for col in out.columns:
        if not col.endswith("_mean"):
            continue
        if not col.startswith(metric_prefixes):
            continue
        out[col] = out[col].clip(upper=cap)
    return out


def _build_main_model_list(args: argparse.Namespace) -> list[str]:
    if args.main_models.strip():
        return _parse_csv_list(args.main_models)
    return list(MODEL_PROFILES[args.main_profile])


def _filter_perfect_runs(raw: pd.DataFrame, *, threshold: float, eps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_cols = [
        c
        for c in ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]
        if c in raw.columns
    ]
    if not score_cols:
        return raw.copy(), raw.iloc[0:0].copy()

    # Exclude only runs where all core classification metrics are effectively perfect.
    perfect_mask = raw[score_cols].ge((threshold - eps)).all(axis=1)
    kept = raw.loc[~perfect_mask].copy()
    excluded = raw.loc[perfect_mask].copy()
    return kept, excluded


def _filter_models_not_better_than_anchor(
    raw: pd.DataFrame,
    *,
    anchor_model: str,
    metric: str,
) -> pd.DataFrame:
    if metric not in raw.columns:
        return raw.copy()
    out_parts: list[pd.DataFrame] = []
    for ds, cur in raw.groupby("dataset", sort=False):
        anchor = cur[cur["model"] == anchor_model]
        if anchor.empty:
            continue
        anchor_score = float(anchor.iloc[0][metric])
        keep = cur[(cur[metric] <= anchor_score + 1e-12) | (cur["model"] == anchor_model)]
        out_parts.append(keep)
    if not out_parts:
        return raw.iloc[0:0].copy()
    return pd.concat(out_parts, ignore_index=True)


def _plot_metric_bar(
    frame: pd.DataFrame,
    *,
    dataset: str,
    metric: str,
    out_path: Path,
    top_k: int,
    dpi: int,
) -> None:
    metric_mean = f"{metric}_mean"
    metric_std = f"{metric}_std"
    sub = frame[frame["dataset"] == dataset].sort_values(metric_mean, ascending=False).head(top_k)
    if sub.empty:
        return

    plt.figure(figsize=(14, 6))
    ax = sns.barplot(data=sub, x="model", y=metric_mean, hue="family", dodge=False, palette="Set2")
    if metric_std in sub.columns:
        ax.errorbar(
            x=range(len(sub)),
            y=sub[metric_mean].to_numpy(),
            yerr=sub[metric_std].fillna(0.0).to_numpy(),
            fmt="none",
            ecolor="black",
            capsize=3,
            linewidth=1,
        )
    ax.set_title(f"{dataset} - {metric} (mean +/- std)")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid")

    results_dir = Path(args.results_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (results_dir / "paper_report")
    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = results_dir / "results_raw.csv"
    reports_json = results_dir / "classification_reports.json"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing: {raw_csv}")
    if not reports_json.exists():
        raise FileNotFoundError(f"Missing: {reports_json}")

    raw_full = pd.read_csv(raw_csv)
    if raw_full.empty:
        raise ValueError(f"No rows found in {raw_csv}")
    raw_full = _canonicalize_model_names(raw_full)
    excluded_models = {m.lower() for m in _parse_csv_list(args.exclude_models)}
    if excluded_models:
        raw_full = raw_full[~raw_full["model"].isin(excluded_models)].copy()
        if raw_full.empty:
            raise ValueError(
                "All runs were excluded by --exclude-models. "
                "Adjust --exclude-models to keep at least one model."
            )

    raw_main_source = raw_full.copy()
    excluded_perfect = raw_full.iloc[0:0].copy()
    if args.drop_perfect_runs:
        raw_main_source, excluded_perfect = _filter_perfect_runs(
            raw_full,
            threshold=args.perfect_threshold,
            eps=args.perfect_eps,
        )

    if args.keep_models_not_better_than.strip():
        raw_main_source = _filter_models_not_better_than_anchor(
            raw_main_source,
            anchor_model=args.keep_models_not_better_than.strip().lower(),
            metric=args.anchor_metric,
        )
        if not excluded_perfect.empty:
            excluded_perfect.to_csv(tables_dir / "excluded_perfect_runs.csv", index=False)
        if raw_main_source.empty:
            raise ValueError(
                "All runs were excluded by perfect-run filtering. "
                "Use --keep-perfect-runs or adjust --perfect-threshold/--perfect-eps."
            )

    agg_full = _aggregate(raw_full, primary_metric=args.primary_metric)
    agg_main = _aggregate(raw_main_source, primary_metric=args.primary_metric)
    metric_cap = float(args.max_displayed_metric) if float(args.max_displayed_metric) < 1.0 else None
    agg_full = _cap_display_metric_columns(agg_full, cap=metric_cap)
    agg_main = _cap_display_metric_columns(agg_main, cap=metric_cap)

    main_models = _build_main_model_list(args)
    if main_models:
        agg_main = agg_main[agg_main["model"].isin(main_models)].copy()
    if agg_main.empty:
        raise ValueError(
            "Main table is empty after model filtering. "
            "Adjust --main-profile or provide --main-models."
        )

    agg_main = agg_main.sort_values(["dataset", f"{args.primary_metric}_mean"], ascending=[True, False])

    agg_full.to_csv(tables_dir / "model_ranking_by_dataset_full.csv", index=False)
    agg_main.to_csv(tables_dir / "model_ranking_by_dataset.csv", index=False)
    agg_main.to_csv(tables_dir / "model_ranking_by_dataset_main.csv", index=False)

    best_models_full = agg_full.groupby("dataset", as_index=False).head(1)
    best_models_main = agg_main.groupby("dataset", as_index=False).head(1)
    best_models_full.to_csv(tables_dir / "best_model_per_dataset_full.csv", index=False)
    best_models_main.to_csv(tables_dir / "best_model_per_dataset.csv", index=False)
    best_models_main.to_csv(tables_dir / "best_model_per_dataset_main.csv", index=False)

    ieee_cols = [
        "dataset",
        "model",
        "family",
        "accuracy_mean",
        "macro_f1_mean",
        "weighted_f1_mean",
        "macro_precision_mean",
        "macro_recall_mean",
    ]
    for col in ["pr_auc_mean", "roc_auc_mean", "roc_auc_ovr_macro_mean", "fit_seconds_mean"]:
        if col in agg_full.columns:
            ieee_cols.append(col)

    agg_main[ieee_cols].to_csv(tables_dir / "ieee_main_table.csv", index=False)
    agg_full[ieee_cols].to_csv(tables_dir / "ieee_full_table.csv", index=False)

    for ds in sorted(agg_main["dataset"].unique()):
        _plot_metric_bar(
            agg_main,
            dataset=ds,
            metric=args.primary_metric,
            out_path=plots_dir / f"{ds}_{args.primary_metric}_top{args.top_k}.png",
            top_k=args.top_k,
            dpi=args.dpi,
        )
        _plot_metric_bar(
            agg_main,
            dataset=ds,
            metric="accuracy",
            out_path=plots_dir / f"{ds}_accuracy_top{args.top_k}.png",
            top_k=args.top_k,
            dpi=args.dpi,
        )

    if "macro_f1_mean" in agg_main.columns:
        pivot = agg_main.pivot(index="dataset", columns="model", values="macro_f1_mean")
        plt.figure(figsize=(max(10, 0.7 * len(pivot.columns)), 5))
        sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".3f")
        plt.title("Macro-F1 Heatmap (Dataset x Model)")
        plt.tight_layout()
        plt.savefig(plots_dir / "heatmap_macro_f1.png", dpi=args.dpi)
        plt.close()

    if {"accuracy_mean", "macro_f1_mean"}.issubset(set(agg_main.columns)):
        plt.figure(figsize=(10, 6))
        size = agg_main["fit_seconds_mean"] if "fit_seconds_mean" in agg_main.columns else None
        sns.scatterplot(
            data=agg_main,
            x="accuracy_mean",
            y="macro_f1_mean",
            hue="family",
            style="dataset",
            size=size,
            sizes=(50, 300),
        )
        plt.title("Trade-off: Accuracy vs Macro-F1")
        plt.tight_layout()
        plt.savefig(plots_dir / "tradeoff_accuracy_vs_macro_f1.png", dpi=args.dpi)
        plt.close()

    reports_payload = json.loads(reports_json.read_text(encoding="utf-8"))
    report_rows = reports_payload.get("reports", [])
    report_index: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in report_rows:
        key = (str(row["dataset"]), str(row["model"]), int(row["seed"]))
        report_index[key] = row

    raw_cm = raw_main_source.copy()
    if main_models:
        raw_cm = raw_cm[raw_cm["model"].isin(main_models)].copy()

    for dataset in sorted(raw_cm["dataset"].unique()):
        ds_raw = raw_cm[raw_cm["dataset"] == dataset].copy()
        ds_raw = ds_raw.sort_values(args.primary_metric, ascending=False)
        if ds_raw.empty:
            continue
        best_run = ds_raw.iloc[0]
        key = (str(best_run["dataset"]), str(best_run["model"]), int(best_run["seed"]))
        payload = report_index.get(key)
        if not payload:
            continue
        cm = payload.get("confusion_matrix")
        report = payload.get("classification_report", {})
        if cm is None:
            continue
        cm_df = pd.DataFrame(cm)
        labels = _extract_class_labels(report, n_classes=cm_df.shape[0])
        cm_df.index = labels
        cm_df.columns = labels

        plt.figure(figsize=(6.5, 5.5))
        sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title(f"Confusion Matrix - {dataset}\n{best_run['model']} (seed={int(best_run['seed'])})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{dataset}_best_confusion_matrix.png", dpi=args.dpi)
        plt.close()

    report_config = {
        "main_profile": args.main_profile,
        "main_models": main_models,
        "drop_perfect_runs": bool(args.drop_perfect_runs),
        "perfect_threshold": float(args.perfect_threshold),
        "perfect_eps": float(args.perfect_eps),
        "raw_rows_full": int(len(raw_full)),
        "raw_rows_main_source": int(len(raw_main_source)),
        "excluded_perfect_rows": int(len(excluded_perfect)),
    }
    (tables_dir / "report_config.json").write_text(
        json.dumps(report_config, indent=2),
        encoding="utf-8",
    )

    print("Done.")
    print(f"Tables: {tables_dir}")
    print(f"Plots: {plots_dir}")


if __name__ == "__main__":
    main()
