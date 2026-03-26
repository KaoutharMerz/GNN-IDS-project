from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search loop for the proposed spatio-temporal graph model.")
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--baseline-summary", required=True, help="CSV from train_ids_models.py (results_summary_mean_std.csv).")
    parser.add_argument("--datasets", required=True)
    parser.add_argument("--search-seeds", default="42")
    parser.add_argument("--final-seeds", default="42,43,44")
    parser.add_argument("--epochs-search", type=int, default=80)
    parser.add_argument("--epochs-final", type=int, default=120)
    parser.add_argument("--method-name", default="Proposed-STGFormer")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _run(cmd: list[str], cwd: Path) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _targets_from_baseline(summary_df: pd.DataFrame, datasets: list[str]) -> dict[str, float]:
    targets: dict[str, float] = {}
    for ds in datasets:
        cur = summary_df[summary_df["dataset"] == ds]
        if cur.empty:
            continue
        targets[ds] = float(cur["macro_f1_mean"].max())
    return targets


def _read_full_variant(path: Path) -> pd.DataFrame:
    csv_path = path / "st_expert_fusion_summary_mean_std.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing summary file: {csv_path}")
    df = pd.read_csv(csv_path)
    return df[df["variant"] == "full"].copy()


def _score_trial(full_df: pd.DataFrame, targets: dict[str, float], datasets: list[str]) -> tuple[float, dict[str, float]]:
    delta: dict[str, float] = {}
    for ds in datasets:
        cur = full_df[full_df["dataset"] == ds]
        if cur.empty:
            delta[ds] = -999.0
            continue
        macro = float(cur.iloc[0]["macro_f1_mean"])
        delta[ds] = macro - targets.get(ds, macro)
    score = float(sum(delta.values()) / max(1, len(delta)))
    return score, delta


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    artifacts_root = Path(args.artifacts_root).expanduser().resolve()
    out_root = Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = _parse_csv_list(args.datasets)
    baseline = pd.read_csv(Path(args.baseline_summary).expanduser().resolve())
    targets = _targets_from_baseline(baseline, datasets)

    trials: list[dict[str, Any]] = [
        {
            "hidden_dim": 64,
            "dst_use_focal": True,
            "dst_focal_alpha": 0.25,
            "dst_lambda_contrastive": 0.00,
            "dst_logit_adjust_tau": 0.0,
            "dst_edge_dropout": 0.10,
            "dst_feature_mask": 0.10,
            "dst_augment_with_tree_probs": False,
            "use_tree_experts": False,
            "fusion_mode": "auto",
            "meta_class_weight_balanced": True,
            "full_min_dst_weight": 0.0,
        },
        {
            "hidden_dim": 96,
            "dst_use_focal": True,
            "dst_focal_alpha": 0.35,
            "dst_lambda_contrastive": 0.00,
            "dst_logit_adjust_tau": 0.5,
            "dst_edge_dropout": 0.05,
            "dst_feature_mask": 0.05,
            "dst_augment_with_tree_probs": False,
            "use_tree_experts": False,
            "fusion_mode": "auto",
            "meta_class_weight_balanced": True,
            "full_min_dst_weight": 0.0,
        },
        {
            "hidden_dim": 96,
            "dst_use_focal": True,
            "dst_focal_alpha": 0.50,
            "dst_lambda_contrastive": 0.05,
            "dst_logit_adjust_tau": 0.5,
            "dst_edge_dropout": 0.05,
            "dst_feature_mask": 0.05,
            "dst_augment_with_tree_probs": False,
            "use_tree_experts": False,
            "fusion_mode": "auto",
            "meta_class_weight_balanced": True,
            "full_min_dst_weight": 0.05,
        },
        {
            "hidden_dim": 128,
            "dst_use_focal": True,
            "dst_focal_alpha": 0.50,
            "dst_lambda_contrastive": 0.05,
            "dst_logit_adjust_tau": 1.0,
            "dst_edge_dropout": 0.05,
            "dst_feature_mask": 0.05,
            "dst_augment_with_tree_probs": False,
            "use_tree_experts": False,
            "fusion_mode": "stacked",
            "meta_class_weight_balanced": True,
            "full_min_dst_weight": 0.0,
        },
        {
            "hidden_dim": 128,
            "dst_use_focal": True,
            "dst_focal_alpha": 0.50,
            "dst_lambda_contrastive": 0.00,
            "dst_logit_adjust_tau": 0.0,
            "dst_edge_dropout": 0.10,
            "dst_feature_mask": 0.10,
            "dst_augment_with_tree_probs": False,
            "use_tree_experts": False,
            "fusion_mode": "classwise",
            "meta_class_weight_balanced": False,
            "full_min_dst_weight": 0.10,
        },
    ]

    best_idx = -1
    best_score = -1e9
    trial_rows: list[dict[str, Any]] = []

    for i, cfg in enumerate(trials, start=1):
        trial_dir = out_root / f"trial_{i:02d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "python",
            ".\\scripts\\train_st_expert_fusion.py",
            "--artifacts-root",
            str(artifacts_root),
            "--datasets",
            ",".join(datasets),
            "--seeds",
            args.search_seeds,
            "--epochs",
            str(args.epochs_search),
            "--hidden-dim",
            str(cfg["hidden_dim"]),
            "--dst-model",
            "dstgnn_proposed",
            "--method-name",
            str(args.method_name),
            "--dst-focal-alpha",
            str(cfg["dst_focal_alpha"]),
            "--dst-lambda-contrastive",
            str(cfg["dst_lambda_contrastive"]),
            "--dst-logit-adjust-tau",
            str(cfg["dst_logit_adjust_tau"]),
            "--dst-edge-dropout",
            str(cfg["dst_edge_dropout"]),
            "--dst-feature-mask",
            str(cfg["dst_feature_mask"]),
            "--fusion-mode",
            str(cfg["fusion_mode"]),
            "--full-min-dst-weight",
            str(cfg["full_min_dst_weight"]),
            "--output-dir",
            str(trial_dir),
        ]
        if cfg["dst_use_focal"]:
            cmd.append("--dst-use-focal")
        if cfg.get("use_tree_experts", False):
            cmd.append("--use-tree-experts")
        if cfg["dst_augment_with_tree_probs"]:
            cmd.append("--dst-augment-with-tree-probs")
        if cfg["meta_class_weight_balanced"]:
            cmd.append("--meta-class-weight-balanced")
        _run(cmd, cwd=project_root)

        full_df = _read_full_variant(trial_dir)
        score, delta = _score_trial(full_df, targets, datasets)
        row: dict[str, Any] = {
            "trial_id": i,
            "score_vs_baseline_macro_f1_mean": score,
            **cfg,
        }
        for ds in datasets:
            row[f"delta_{ds}"] = delta.get(ds)
        trial_rows.append(row)

        if score > best_score:
            best_score = score
            best_idx = i

        if all(delta.get(ds, -999.0) > 0.0 for ds in datasets):
            print(f"Early stop: trial {i} beats all baseline macro-F1 targets.")
            break

    if best_idx < 0:
        raise RuntimeError("No valid trial completed.")
    best_cfg = trials[best_idx - 1]

    final_dir = out_root / "final_best"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_cmd = [
        "python",
        ".\\scripts\\train_st_expert_fusion.py",
        "--artifacts-root",
        str(artifacts_root),
        "--datasets",
        ",".join(datasets),
        "--seeds",
        args.final_seeds,
        "--epochs",
        str(args.epochs_final),
        "--hidden-dim",
        str(best_cfg["hidden_dim"]),
        "--dst-model",
        "dstgnn_proposed",
        "--method-name",
        str(args.method_name),
        "--dst-focal-alpha",
        str(best_cfg["dst_focal_alpha"]),
        "--dst-lambda-contrastive",
        str(best_cfg["dst_lambda_contrastive"]),
        "--dst-logit-adjust-tau",
        str(best_cfg["dst_logit_adjust_tau"]),
        "--dst-edge-dropout",
        str(best_cfg["dst_edge_dropout"]),
        "--dst-feature-mask",
        str(best_cfg["dst_feature_mask"]),
        "--fusion-mode",
        str(best_cfg["fusion_mode"]),
        "--full-min-dst-weight",
        str(best_cfg["full_min_dst_weight"]),
        "--output-dir",
        str(final_dir),
    ]
    if best_cfg["dst_use_focal"]:
        final_cmd.append("--dst-use-focal")
    if best_cfg.get("use_tree_experts", False):
        final_cmd.append("--use-tree-experts")
    if best_cfg["dst_augment_with_tree_probs"]:
        final_cmd.append("--dst-augment-with-tree-probs")
    if best_cfg["meta_class_weight_balanced"]:
        final_cmd.append("--meta-class-weight-balanced")
    _run(final_cmd, cwd=project_root)

    ranking_df = pd.DataFrame(trial_rows).sort_values("score_vs_baseline_macro_f1_mean", ascending=False)
    ranking_df.to_csv(out_root / "trial_ranking.csv", index=False)

    with (out_root / "best_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_trial_id": best_idx,
                "best_score_vs_baseline_macro_f1_mean": best_score,
                "best_config": best_cfg,
                "method_name": args.method_name,
                "targets_macro_f1": targets,
                "datasets": datasets,
            },
            f,
            indent=2,
        )

    print("Done.")
    print(f"Search dir: {out_root}")
    print(f"Trial ranking: {out_root / 'trial_ranking.csv'}")
    print(f"Best config: {out_root / 'best_config.json'}")
    print(f"Final results: {final_dir / 'st_expert_fusion_summary_mean_std.csv'}")


if __name__ == "__main__":
    main()
