#!/usr/bin/env python3
"""Aggregate binary and multiclass experiment metrics.

The runners in this project do not all write metrics with the same schema:
some write metrics at the top level, others under a nested ``metrics`` key.
This script normalizes both cases and produces readable CSV/Markdown summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METRIC_ALIASES = {
    "accuracy": ("accuracy", "acc"),
    "macro_f1": ("macro_f1", "f1_macro"),
    "weighted_f1": ("weighted_f1", "f1_weighted", "f1"),
    "mcc": ("mcc",),
    "bal_acc": ("bal_acc", "balanced_accuracy"),
    "auprc": ("auprc_macro", "auprc_global", "auprc"),
    "roc_auc": ("auc_roc", "roc_auc"),
    "far": ("far", "FAR_benign", "FPR_benign"),
    "gmean": ("gmean", "g_mean"),
    # Embedding separability metrics. Some older runners did not put these
    # values in metrics.json, so we compute them from predictions.npz below
    # whenever embeddings are available.
    "silhouette": ("silhouette",),
    "dbi": ("dbi", "davies_bouldin"),
    "chi": ("chi", "calinski_harabasz"),
    "sep_idr": ("sep_idr", "idr_ratio"),
    "sep_fdr": ("sep_fdr", "fdr_ratio"),
    "fisher_ratio": ("fisher_ratio", "fisher_discriminant_ratio"),
}


def finite(values):
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def mean(values):
    values = finite(values)
    return sum(values) / len(values) if values else float("nan")


def std(values):
    values = finite(values)
    if not values:
        return float("nan")
    if len(values) == 1:
        return 0.0
    mu = sum(values) / len(values)
    return (sum((v - mu) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def get_metric(top_level: dict, nested_metrics: dict, aliases: tuple[str, ...]):
    for source in (nested_metrics, top_level):
        if not isinstance(source, dict):
            continue
        for key in aliases:
            if key in source and source[key] is not None:
                try:
                    return float(source[key])
                except (TypeError, ValueError):
                    return float("nan")
    return float("nan")


def load_prediction_embeddings(metrics_path: Path, max_samples: int = 20000, seed: int = 0):
    pred_path = metrics_path.with_name("predictions.npz")
    if not pred_path.exists():
        return None, None
    try:
        data = np.load(pred_path)
        if "embeddings" not in data or "y_true" not in data:
            return None, None
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        labels = np.asarray(data["y_true"])
        if emb.ndim != 2 or labels.ndim != 1 or len(emb) != len(labels):
            return None, None
        if len(labels) > max_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(labels), size=max_samples, replace=False)
            emb, labels = emb[idx], labels[idx]
        return emb, labels
    except Exception:
        return None, None


def compute_embedding_separability(metrics_path: Path, max_samples: int = 2000, seed: int = 0):
    """Compute clustering/separability metrics from saved embeddings.

    Returns:
      silhouette: higher is better.
      dbi: lower is better.
      chi: higher is better.
      sep_idr: intra-class / inter-class distance, lower is better.
      sep_fdr: 1 - sep_idr, higher is better.
    """
    emb, labels = load_prediction_embeddings(metrics_path, max_samples=max_samples, seed=seed)
    if emb is None:
        return {
            "silhouette": float("nan"),
            "dbi": float("nan"),
            "chi": float("nan"),
            "sep_idr": float("nan"),
            "sep_fdr": float("nan"),
        }
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return {
            "silhouette": float("nan"),
            "dbi": float("nan"),
            "chi": float("nan"),
            "sep_idr": float("nan"),
            "sep_fdr": float("nan"),
        }
    try:
        from sklearn.metrics import (
            calinski_harabasz_score,
            davies_bouldin_score,
            pairwise_distances,
            silhouette_score,
        )
    except Exception:
        return {
            "silhouette": float("nan"),
            "dbi": float("nan"),
            "chi": float("nan"),
            "sep_idr": float("nan"),
            "sep_fdr": float("nan"),
        }

    try:
        silhouette = float(silhouette_score(emb, labels, metric="euclidean"))
    except Exception:
        silhouette = float("nan")
    try:
        dbi = float(davies_bouldin_score(emb, labels))
    except Exception:
        dbi = float("nan")
    try:
        chi = float(calinski_harabasz_score(emb, labels))
    except Exception:
        chi = float("nan")

    try:
        intra, inter = [], []
        for cls in uniq:
            cls_emb = emb[labels == cls]
            if len(cls_emb) < 2:
                continue
            distances = pairwise_distances(cls_emb, metric="euclidean")
            np.fill_diagonal(distances, np.nan)
            intra.append(float(np.nanmean(distances)))
        for i, cls_i in enumerate(uniq):
            for cls_j in uniq[i + 1 :]:
                distances = pairwise_distances(emb[labels == cls_i], emb[labels == cls_j], metric="euclidean")
                inter.append(float(distances.mean()))
        sep_idr = float(np.mean(intra) / np.mean(inter)) if inter else float("nan")
        sep_fdr = 1.0 - sep_idr if math.isfinite(sep_idr) else float("nan")
    except Exception:
        sep_idr = float("nan")
        sep_fdr = float("nan")

    return {
        "silhouette": silhouette,
        "dbi": dbi,
        "chi": chi,
        "sep_idr": sep_idr,
        "sep_fdr": sep_fdr,
    }


def compute_fisher_ratio_from_predictions(metrics_path: Path, max_samples: int = 20000, seed: int = 0):
    """Compute between-class / within-class scatter from saved embeddings.

    This is the classical Fisher-style separability criterion: larger values
    indicate class centroids are farther apart relative to within-class spread.
    It is cheap (linear in samples) and avoids pairwise distance matrices.
    """
    emb, labels = load_prediction_embeddings(metrics_path, max_samples=max_samples, seed=seed)
    if emb is None:
        return float("nan")
    try:
        classes = np.unique(labels)
        if len(classes) < 2:
            return float("nan")

        global_mean = emb.mean(axis=0)
        between = 0.0
        within = 0.0
        for cls in classes:
            cls_emb = emb[labels == cls]
            if len(cls_emb) == 0:
                continue
            cls_mean = cls_emb.mean(axis=0)
            between += len(cls_emb) * float(np.sum((cls_mean - global_mean) ** 2))
            within += float(np.sum((cls_emb - cls_mean) ** 2))
        return between / (within + 1e-12)
    except Exception:
        return float("nan")


def normalize_dataset_key(version: str, dataset: str) -> tuple[str, str]:
    """Normalize legacy dataset folders into the table convention.

    Some early DIDS runs wrote paths such as results/v2/bot_v2/... or
    results/dids_binary/bot_v2/..., while the paper tables use v2/bot.
    Keeping this normalization here avoids silently dropping valid runs.
    """
    legacy = {
        "bot_v2": ("v2", "bot"),
        "ton_v2": ("v2", "ton"),
        "cse": ("v2", "cse"),
        "unsw": ("v2", "unsw"),
        "bot_v3": ("v3", "bot"),
        "cic_v3": ("v3", "cic"),
        "ton_v3": ("v3", "ton"),
        "unsw_v3": ("v3", "unsw"),
    }
    return legacy.get(dataset, (version, dataset))


def parse_result_path(results_dir: Path, metrics_path: Path):
    rel = metrics_path.relative_to(results_dir)
    parts = rel.parts
    if len(parts) < 4:
        return None
    if parts[0] == "dids_binary" and len(parts) >= 3:
        version, dataset = normalize_dataset_key("v2", parts[1])
        seed = parts[2].replace("seed", "")
        return version, dataset, "dids", seed
    version, dataset, method, seed_dir = parts[:4]
    version, dataset = normalize_dataset_key(version, dataset)
    seed = seed_dir.replace("seed", "")
    return version, dataset, method, seed


def load_rows(results_dir: Path, exclude_seeds: set[str] | None = None):
    exclude_seeds = exclude_seeds or set()
    rows = []
    for path in sorted(results_dir.rglob("metrics.json")):
        parsed = parse_result_path(results_dir, path)
        if parsed is None:
            continue
        version, dataset, method, seed = parsed
        if seed in exclude_seeds:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            rows.append(
                {
                    "version": version,
                    "dataset": dataset,
                    "method": method,
                    "seed": seed,
                    "error": f"read_error: {exc}",
                    "path": str(path),
                }
            )
            continue

        nested = data.get("metrics") if isinstance(data.get("metrics"), dict) else data
        row = {
            "version": version,
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "path": str(path),
        }
        for metric, aliases in METRIC_ALIASES.items():
            row[metric] = get_metric(data, nested, aliases)

        sep = compute_embedding_separability(path)
        for metric in ("silhouette", "dbi", "chi", "sep_idr", "sep_fdr"):
            if not math.isfinite(row[metric]) and math.isfinite(sep[metric]):
                row[metric] = sep[metric]

        # Backward compatibility: in runs written through save_all_artifacts,
        # eval_utils overwrote idr/fdr with the separability ratios and also
        # wrote silhouette/dbi/chi. Only infer this when the clustering keys are
        # present; otherwise idr/fdr mean detection IDR/FDR, not separability.
        has_clustering_keys = any(math.isfinite(row[m]) for m in ("silhouette", "dbi", "chi"))
        if has_clustering_keys:
            if not math.isfinite(row["sep_idr"]):
                row["sep_idr"] = get_metric(data, nested, ("idr",))
            if not math.isfinite(row["sep_fdr"]):
                row["sep_fdr"] = get_metric(data, nested, ("fdr",))

        if not math.isfinite(row["fisher_ratio"]):
            row["fisher_ratio"] = compute_fisher_ratio_from_predictions(path)
        rows.append(row)
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["version"], row["dataset"], row["method"])].append(row)

    aggregated = []
    for (version, dataset, method), items in sorted(groups.items()):
        out = {
            "version": version,
            "dataset": dataset,
            "method": method,
            "n": len(items),
            "seeds": ",".join(sorted({item["seed"] for item in items})),
        }
        for metric in METRIC_ALIASES:
            values = [item.get(metric, float("nan")) for item in items]
            out[f"{metric}_mean"] = mean(values)
            out[f"{metric}_std"] = std(values)
        aggregated.append(out)
    return aggregated


def fmt(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "nan"
    return f"{value:.4f}"


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict]):
    lines = [
        "# Completed Results Summary",
        "",
        (
            "| Dataset | Method | Seeds | Accuracy | Macro-F1 | Weighted-F1 | MCC | "
            "Balanced Acc | AUPRC | FAR | Silhouette | DBI | CHI | Sep-FDR | Fisher |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(
        rows,
        key=lambda r: (
            r["version"],
            r["dataset"],
            -(r.get("macro_f1_mean", float("nan")) if math.isfinite(r.get("macro_f1_mean", float("nan"))) else -1),
            r["method"],
        ),
    ):
        dataset = f"{row['version']}/{row['dataset']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    dataset,
                    row["method"],
                    str(row["n"]),
                    fmt(row["accuracy_mean"]),
                    fmt(row["macro_f1_mean"]),
                    fmt(row["weighted_f1_mean"]),
                    fmt(row["mcc_mean"]),
                    fmt(row["bal_acc_mean"]),
                    fmt(row["auprc_mean"]),
                    fmt(row["far_mean"]),
                    fmt(row["silhouette_mean"]),
                    fmt(row["dbi_mean"]),
                    fmt(row["chi_mean"]),
                    fmt(row["sep_fdr_mean"]),
                    fmt(row["fisher_ratio_mean"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        (
            "Separability note: higher Silhouette, CHI, Sep-FDR, and Fisher are better; "
            "lower DBI and Sep-IDR are better. Fisher is computed from saved `predictions.npz` embeddings when available."
        ),
    ]

    suspicious = []
    for row in rows:
        reasons = []
        if row["n"] < 3:
            reasons.append("few seeds")
        if not math.isfinite(row["macro_f1_mean"]):
            reasons.append("missing standard metrics")
        if math.isfinite(row["macro_f1_mean"]) and row["macro_f1_mean"] < 0.05:
            reasons.append("macro-F1 near zero")
        if (
            math.isfinite(row["mcc_mean"])
            and abs(row["mcc_mean"]) < 0.01
            and math.isfinite(row["accuracy_mean"])
            and row["accuracy_mean"] > 0.70
        ):
            reasons.append("high accuracy but MCC near zero")
        if reasons:
            suspicious.append((row, reasons))

    lines += ["", "## Suspicious / Check Before Reporting", ""]
    if not suspicious:
        lines.append("No obvious suspicious aggregate found.")
    else:
        for row, reasons in suspicious:
            lines.append(
                f"- `{row['version']}/{row['dataset']}/{row['method']}`: "
                f"n={row['n']}, acc={fmt(row['accuracy_mean'])}, "
                f"macro-F1={fmt(row['macro_f1_mean'])}, MCC={fmt(row['mcc_mean'])} "
                f"-> {', '.join(reasons)}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--exclude-seeds",
        nargs="*",
        default=["999"],
        help="Seeds to ignore in summaries; default excludes smoke-test seed 999.",
    )
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    out_dir = (args.out_dir or results_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(results_dir, exclude_seeds={str(s) for s in args.exclude_seeds})
    aggregated = aggregate(rows)

    write_csv(out_dir / "all_results_per_seed.csv", rows)
    write_csv(out_dir / "all_results_summary.csv", aggregated)
    write_markdown(out_dir / "all_results_summary.md", aggregated)

    print(f"metrics files: {len(rows)}")
    print(f"groups: {len(aggregated)}")
    print(f"wrote: {out_dir / 'all_results_per_seed.csv'}")
    print(f"wrote: {out_dir / 'all_results_summary.csv'}")
    print(f"wrote: {out_dir / 'all_results_summary.md'}")


if __name__ == "__main__":
    main()
