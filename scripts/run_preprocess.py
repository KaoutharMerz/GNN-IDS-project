from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ids_pipeline.datasets import load_dataset
from ids_pipeline.graphs import (
    adaptive_graph_construction,
    build_snapshot_ranges,
    materialize_snapshot_graphs,
    snapshot_label_distribution,
)
from ids_pipeline.preprocess import (
    create_binary_balanced_subset,
    compute_class_distribution,
    create_imbalanced_subset,
    preprocess_data_like_reference,
    random_oversample_to_min_count,
    scale_features_fit_on_full_data,
)


TARGET_COLUMNS = {
    "nsl_kdd": "attack",
    "unsw_nb15": "label",
    "cicids2017": " Label",
    "kdd_cup_99": "Attack Type",
}

STATIC_LABEL_LEGENDS = {
    "nsl_kdd": {"0": "normal", "1": "neptune", "2": "other_attacks"},
    "unsw_nb15": {"0": "normal", "1": "attack"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible IDS preprocessing pipeline (matching baseline setup)."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["nsl_kdd", "unsw_nb15", "cicids2017", "kdd_cup_99"],
        help="Dataset key.",
    )
    parser.add_argument("--root", required=True, help="Root folder containing raw dataset files.")
    parser.add_argument("--output", required=True, help="Output folder for artifacts.")
    parser.add_argument("--subset-size", type=int, default=5000, help="Scaled sample budget for large classes.")
    parser.add_argument(
        "--subset-mode",
        choices=["proportional", "binary_balanced"],
        default="proportional",
        help=(
            "Subset selection strategy: "
            "'proportional' keeps rare classes + proportionally samples majorities; "
            "'binary_balanced' enforces 50/50 split for binary targets."
        ),
    )
    parser.add_argument(
        "--large-class-threshold",
        type=int,
        default=500,
        help="Classes above this count are proportionally downsampled.",
    )
    parser.add_argument(
        "--scaling-mode",
        choices=["train_only", "full_subset"],
        default="train_only",
        help=(
            "Feature scaling policy: "
            "'train_only' fits scaler on train split only (recommended, leakage-safe); "
            "'full_subset' reproduces baseline notebook behavior."
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=5000)
    parser.add_argument("--step-size", type=int, default=1)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--adaptive-metric", default="euclidean")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--cicids-files",
        default="",
        help="Comma-separated CICIDS file list. Default: Wednesday-workingHours.pcap_ISCX.csv",
    )
    parser.add_argument(
        "--kdd-file",
        default="kddcup.data_10_percent.gz",
        help="KDDCup file name under root.",
    )
    parser.add_argument(
        "--unsw-task",
        choices=["binary", "multiclass"],
        default="binary",
        help="For UNSW-NB15: binary uses label, multiclass uses attack_cat.",
    )
    parser.add_argument(
        "--preserve-original-order",
        action="store_true",
        help="If set, sampled rows are restored to original row order before snapshot slicing.",
    )
    parser.add_argument(
        "--materialize-snapshots",
        type=int,
        default=0,
        help="If >0, save first N snapshot graphs as npz.",
    )
    parser.add_argument(
        "--no-split-shuffle",
        action="store_true",
        help="Disable shuffle in train/test split (useful for temporal-order experiments).",
    )
    parser.add_argument(
        "--oversample",
        choices=["none", "random"],
        default="none",
        help="Apply training-only oversampling for rare classes (recommended for multiclass).",
    )
    parser.add_argument(
        "--oversample-min-count",
        type=int,
        default=300,
        help="Minimum samples per class in train split when oversample=random.",
    )
    return parser.parse_args()


def resolve_target_column(dataset: str, unsw_task: str) -> str:
    if dataset == "unsw_nb15":
        return "attack_cat" if unsw_task == "multiclass" else "label"
    return TARGET_COLUMNS[dataset]


def build_feature_alignment_audit(
    dataset: str,
    frame: pd.DataFrame,
    *,
    unsw_task: str | None = None,
) -> dict[str, object]:
    audit: dict[str, object] = {"dataset": dataset, "paper_aligned": None}
    if dataset == "unsw_nb15":
        removed_in_reference = [
            "sloss",
            "dloss",
            "dwin",
            "ct_src_dport_ltm",
            "ct_dst_src_ltm",
            "ct_ftp_cmd",
            "ct_srv_dst",
        ]
        missing_after_loader = [c for c in removed_in_reference if c not in frame.columns]
        leakage_removed: list[str] = []
        if unsw_task == "multiclass" and "label" not in frame.columns:
            leakage_removed.append("label")
        audit.update(
            {
                "paper_removed_features_expected": removed_in_reference,
                "paper_removed_features_missing_after_loader": missing_after_loader,
                "network_bytes_present": bool("network_bytes" in frame.columns),
                "unsw_task": unsw_task,
                "multiclass_target_present": bool("attack_cat" in frame.columns),
                "binary_label_present": bool("label" in frame.columns),
                "leakage_columns_removed": leakage_removed,
                "paper_aligned": bool(len(missing_after_loader) == len(removed_in_reference))
                and bool("network_bytes" in frame.columns),
            }
        )
    elif dataset == "nsl_kdd":
        audit.update(
            {
                "dropped_level_column": bool("level" not in frame.columns),
                "paper_aligned": bool("level" not in frame.columns),
            }
        )
    elif dataset == "kdd_cup_99":
        leakage_removed: list[str] = []
        if "target" not in frame.columns:
            leakage_removed.append("target")
        audit.update(
            {
                "attack_type_present": bool("Attack Type" in frame.columns),
                "raw_target_present": bool("target" in frame.columns),
                "leakage_columns_removed": leakage_removed,
                "paper_aligned": bool("Attack Type" in frame.columns) and bool("target" not in frame.columns),
            }
        )
    elif dataset == "cicids2017":
        audit.update(
            {
                "uses_selected_files_only": True,
                "paper_aligned": True,
            }
        )
    return audit


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    cicids_files = [f.strip() for f in args.cicids_files.split(",") if f.strip()] or None

    print(f"[1/7] Loading dataset '{args.dataset}' from: {root}")
    raw_df = load_dataset(
        args.dataset,
        root,
        cicids_files=cicids_files,
        kdd_file=args.kdd_file,
        unsw_multiclass=(args.dataset == "unsw_nb15" and args.unsw_task == "multiclass"),
    )
    feature_alignment_audit = build_feature_alignment_audit(
        args.dataset,
        raw_df,
        unsw_task=(args.unsw_task if args.dataset == "unsw_nb15" else None),
    )
    if args.dataset == "kdd_cup_99" and "target" in raw_df.columns:
        raise RuntimeError(
            "Leakage guard failed: 'target' still present in KDD features. "
            "Please verify loader leakage filtering."
        )
    if args.dataset == "unsw_nb15" and args.unsw_task == "multiclass" and "label" in raw_df.columns:
        raise RuntimeError(
            "Leakage guard failed: 'label' still present in UNSW multiclass features. "
            "Please verify loader leakage filtering."
        )
    target_col = resolve_target_column(args.dataset, args.unsw_task)
    if target_col not in raw_df.columns:
        raise KeyError(f"Target column '{target_col}' not found in loaded frame.")

    print(f"[2/7] Baseline preprocessing on dataframe shape: {raw_df.shape}")
    preprocessed = preprocess_data_like_reference(raw_df, target_col=target_col)
    proc_df = preprocessed.frame

    print(f"[3/7] Creating imbalanced subset (size budget={args.subset_size})")
    if args.subset_mode == "binary_balanced":
        subset_df = create_binary_balanced_subset(
            proc_df,
            target_col=target_col,
            new_dataset_size=args.subset_size,
            random_state=args.seed,
            preserve_original_order=args.preserve_original_order,
        )
    else:
        subset_df = create_imbalanced_subset(
            proc_df,
            target_col=target_col,
            new_dataset_size=args.subset_size,
            large_class_threshold=args.large_class_threshold,
            random_state=args.seed,
            preserve_original_order=args.preserve_original_order,
        )

    print(f"[4/7] Scaling numeric features (mode={args.scaling_mode})")
    split_shuffle = not bool(args.no_split_shuffle)
    if args.scaling_mode == "full_subset":
        scaled_df, scaled_columns = scale_features_fit_on_full_data(subset_df, target_col=target_col)
        X_all = scaled_df.drop(columns=[target_col])
        y_all = scaled_df[target_col]
        stratify_y = y_all if split_shuffle and y_all.value_counts().min() >= 2 else None
        train_X, test_X, train_y, test_y = train_test_split(
            X_all,
            y_all,
            test_size=args.test_size,
            random_state=args.seed,
            shuffle=split_shuffle,
            stratify=stratify_y,
        )
    else:
        # Leakage-safe path: split first, fit scaler on train only, then transform test/full.
        X_raw = subset_df.drop(columns=[target_col]).copy()
        y_all = subset_df[target_col].copy()
        stratify_y = y_all if split_shuffle and y_all.value_counts().min() >= 2 else None
        train_X, test_X, train_y, test_y = train_test_split(
            X_raw,
            y_all,
            test_size=args.test_size,
            random_state=args.seed,
            shuffle=split_shuffle,
            stratify=stratify_y,
        )

        scaled_columns = train_X.select_dtypes(include=["number"]).columns.tolist()
        if scaled_columns:
            scaler = StandardScaler()
            # Cast numeric feature columns to float before scaling assignment to
            # avoid dtype upcast warnings on integer-backed DataFrame blocks.
            train_X = train_X.copy()
            test_X = test_X.copy()
            train_X.loc[:, scaled_columns] = train_X[scaled_columns].astype(float)
            test_X.loc[:, scaled_columns] = test_X[scaled_columns].astype(float)
            scaler.fit(train_X[scaled_columns])
            train_X = train_X.copy()
            test_X = test_X.copy()
            train_X.loc[:, scaled_columns] = scaler.transform(train_X[scaled_columns])
            test_X.loc[:, scaled_columns] = scaler.transform(test_X[scaled_columns])

            X_all = X_raw.copy()
            X_all.loc[:, scaled_columns] = X_all[scaled_columns].astype(float)
            X_all.loc[:, scaled_columns] = scaler.transform(X_all[scaled_columns])
        else:
            X_all = X_raw.copy()

        scaled_df = pd.concat(
            [X_all.reset_index(drop=True), y_all.reset_index(drop=True)],
            axis=1,
        )

    print("[5/7] Train/test split + adaptive graph construction")

    train_dist_before = compute_class_distribution(train_y)
    train_dist_after = train_dist_before.copy()
    oversample_applied = False
    if args.oversample == "random":
        train_size_before = len(train_X)
        train_X, train_y = random_oversample_to_min_count(
            train_X,
            train_y,
            min_count=args.oversample_min_count,
            random_state=args.seed,
        )
        train_dist_after = compute_class_distribution(train_y)
        oversample_applied = len(train_X) > train_size_before
        if oversample_applied:
            print(
                f"        Oversampling applied on train split: "
                f"{len(train_dist_before)} classes, min_count={args.oversample_min_count}, "
                f"new_train_size={len(train_X)}"
            )
        else:
            print(
                "        Oversampling requested but no class was below min_count; "
                "train split unchanged."
            )

    train_edge_index = adaptive_graph_construction(
        train_X.to_numpy(),
        k=args.k,
        adaptive_metric=args.adaptive_metric,
        threshold=args.threshold,
    )
    test_edge_index = adaptive_graph_construction(
        test_X.to_numpy(),
        k=args.k,
        adaptive_metric=args.adaptive_metric,
        threshold=args.threshold,
    )

    np.savez_compressed(
        output / "train_graph.npz",
        x=train_X.to_numpy(),
        y=train_y.to_numpy(),
        edge_index=train_edge_index,
    )
    np.savez_compressed(
        output / "test_graph.npz",
        x=test_X.to_numpy(),
        y=test_y.to_numpy(),
        edge_index=test_edge_index,
    )

    print("[6/7] Snapshot slicing by row order")
    snapshot_ranges = build_snapshot_ranges(
        num_rows=len(scaled_df),
        window_size=args.window_size,
        step_size=args.step_size,
    )
    snapshot_manifest = snapshot_label_distribution(
        scaled_df[target_col].to_numpy(),
        snapshot_ranges,
    )
    snapshot_manifest.to_csv(output / "snapshot_manifest.csv", index=False)

    if args.materialize_snapshots > 0:
        print(f"        Materializing first {args.materialize_snapshots} snapshots...")
        materialize_snapshot_graphs(
            features=X_all.to_numpy(),
            labels=y_all.to_numpy(),
            ranges=snapshot_ranges,
            output_dir=output / "snapshots",
            max_snapshots=args.materialize_snapshots,
            k=args.k,
            adaptive_metric=args.adaptive_metric,
            threshold=args.threshold,
        )

    print("[7/7] Exporting metadata and class distributions")
    pre_dist = compute_class_distribution(proc_df[target_col])
    subset_dist = compute_class_distribution(subset_df[target_col])
    pre_dist.to_csv(output / "class_distribution_preprocessed.csv", index=False)
    subset_dist.to_csv(output / "class_distribution_subset.csv", index=False)
    train_dist_before.to_csv(output / "class_distribution_train_before_oversample.csv", index=False)
    train_dist_after.to_csv(output / "class_distribution_train_after_oversample.csv", index=False)

    metadata = {
        "dataset": args.dataset,
        "root": str(root),
        "target_col": target_col,
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "preprocessed_shape": [int(proc_df.shape[0]), int(proc_df.shape[1])],
        "subset_shape": [int(subset_df.shape[0]), int(subset_df.shape[1])],
        "train_size": int(len(train_X)),
        "test_size": int(len(test_X)),
        "train_size_before_oversample": int(int(train_dist_before["count"].sum())),
        "train_size_after_oversample": int(int(train_dist_after["count"].sum())),
        "feature_count": int(X_all.shape[1]),
        "scaled_columns_count": int(len(scaled_columns)),
        "scaled_columns": scaled_columns,
        "target_mapping": preprocessed.target_mapping,
        "encoded_feature_columns": preprocessed.encoded_feature_columns,
        "subset_size_budget": args.subset_size,
        "subset_mode": args.subset_mode,
        "scaling_mode": args.scaling_mode,
        "large_class_threshold": args.large_class_threshold,
        "preserve_original_order": bool(args.preserve_original_order),
        "split_shuffle": bool(split_shuffle),
        "window_size": args.window_size,
        "step_size": args.step_size,
        "snapshot_count": int(len(snapshot_ranges)),
        "k": args.k,
        "adaptive_metric": args.adaptive_metric,
        "threshold": args.threshold,
        "stratified_split": bool(stratify_y is not None),
        "unsw_task": args.unsw_task if args.dataset == "unsw_nb15" else None,
        "oversample_mode": args.oversample,
        "oversample_min_count": args.oversample_min_count if oversample_applied else None,
        "oversample_applied": oversample_applied,
        "feature_alignment_audit": feature_alignment_audit,
    }

    label_legend = preprocessed.target_mapping
    if not label_legend:
        label_legend = STATIC_LABEL_LEGENDS.get(args.dataset)
    metadata["label_legend"] = label_legend

    with (output / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with (output / "label_legend.json").open("w", encoding="utf-8") as f:
        json.dump(label_legend, f, indent=2)

    print("Done.")
    print(f"Artifacts saved to: {output}")
    print("Key files:")
    print(f" - {output / 'metadata.json'}")
    print(f" - {output / 'label_legend.json'}")
    print(f" - {output / 'class_distribution_preprocessed.csv'}")
    print(f" - {output / 'class_distribution_subset.csv'}")
    print(f" - {output / 'class_distribution_train_before_oversample.csv'}")
    print(f" - {output / 'class_distribution_train_after_oversample.csv'}")
    print(f" - {output / 'train_graph.npz'}")
    print(f" - {output / 'test_graph.npz'}")
    print(f" - {output / 'snapshot_manifest.csv'}")


if __name__ == "__main__":
    main()
