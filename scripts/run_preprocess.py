from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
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
    create_multiclass_balanced_subset,
    create_multiclass_tempered_subset,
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

UNSW_MULTICLASS_COARSE6_MAP = {
    "normal": "normal",
    "generic": "generic",
    "exploits": "exploits",
    "fuzzers": "fuzzers",
    "dos": "dos_recon",
    "reconnaissance": "dos_recon",
    "analysis": "rare_intrusion",
    "backdoors": "rare_intrusion",
    "shellcode": "rare_intrusion",
    "worms": "rare_intrusion",
    "unknown_attack": "rare_intrusion",
}

UNSW_MULTICLASS_COARSE3_MAP = {
    "normal": "normal",
    "generic": "common_attack",
    "exploits": "common_attack",
    "fuzzers": "common_attack",
    "dos": "common_attack",
    "reconnaissance": "common_attack",
    "analysis": "rare_attack",
    "backdoors": "rare_attack",
    "shellcode": "rare_attack",
    "worms": "rare_attack",
    "unknown_attack": "rare_attack",
}


def _temporal_global_split_indices(num_rows: int, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    if num_rows < 2:
        return np.arange(num_rows), np.array([], dtype=int)
    n_test = int(round(num_rows * test_size))
    n_test = max(1, min(n_test, num_rows - 1))
    train_idx = np.arange(0, num_rows - n_test, dtype=int)
    test_idx = np.arange(num_rows - n_test, num_rows, dtype=int)
    return train_idx, test_idx


def _temporal_stratified_split_indices(y: pd.Series, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    y_local = y.reset_index(drop=True)
    for _, idx in y_local.groupby(y_local).groups.items():
        cls_idx = np.array(sorted(int(i) for i in idx), dtype=int)
        if cls_idx.size <= 1:
            train_parts.append(cls_idx)
            continue
        n_test = int(round(cls_idx.size * test_size))
        n_test = max(1, min(n_test, cls_idx.size - 1))
        train_parts.append(cls_idx[:-n_test])
        test_parts.append(cls_idx[-n_test:])

    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.array([], dtype=int)
    test_idx = np.sort(np.concatenate(test_parts)) if test_parts else np.array([], dtype=int)
    return train_idx, test_idx


def _ensure_all_classes_in_train(
    y: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Guarantee every class present in y exists in train split.
    If a class is missing from train, move the earliest sample of that class from
    test -> train (minimal disturbance, deterministic).
    """
    y_local = y.reset_index(drop=True)
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)

    all_classes = set(y_local.unique().tolist())
    train_classes = set(y_local.iloc[train_idx].unique().tolist()) if train_idx.size > 0 else set()
    missing = [c for c in all_classes if c not in train_classes]
    if not missing:
        return np.sort(train_idx), np.sort(test_idx)

    for cls in missing:
        candidates = [int(i) for i in np.sort(test_idx) if y_local.iat[int(i)] == cls]
        if not candidates:
            continue
        picked = int(candidates[0])
        test_idx = test_idx[test_idx != picked]
        train_idx = np.append(train_idx, picked)

    return np.sort(train_idx), np.sort(test_idx)


def _ensure_shareable_classes_in_test(
    y: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ensure classes with at least 2 samples globally are represented in test.
    If missing, move one deterministic sample train -> test.
    """
    y_local = y.reset_index(drop=True)
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)

    class_counts = y_local.value_counts()
    shareable_classes = {cls for cls, count in class_counts.items() if int(count) >= 2}
    if not shareable_classes:
        return np.sort(train_idx), np.sort(test_idx)

    test_classes = set(y_local.iloc[test_idx].unique().tolist()) if test_idx.size > 0 else set()
    missing = [c for c in shareable_classes if c not in test_classes]
    if not missing:
        return np.sort(train_idx), np.sort(test_idx)

    for cls in missing:
        candidates = [int(i) for i in np.sort(train_idx) if y_local.iat[int(i)] == cls]
        if not candidates:
            continue
        # Move the latest candidate to preserve the train prefix as much as possible.
        picked = int(candidates[-1])
        train_idx = train_idx[train_idx != picked]
        test_idx = np.append(test_idx, picked)

    return np.sort(train_idx), np.sort(test_idx)


def _should_fallback_from_chrono_global(
    y: pd.Series,
    test_idx: np.ndarray,
    test_size: float,
) -> bool:
    """
    Decide whether chrono_global produced a degenerate test split.
    Fallback criteria:
    - Missing any shareable class in test.
    - Or test count for a shareable class is far below its expected amount.
    """
    y_local = y.reset_index(drop=True)
    test_idx = np.asarray(test_idx, dtype=int)
    if test_idx.size == 0:
        return True

    global_counts = y_local.value_counts()
    shareable_classes = [cls for cls, count in global_counts.items() if int(count) >= 2]
    if not shareable_classes:
        return False

    test_counts = y_local.iloc[test_idx].value_counts()

    for cls in shareable_classes:
        observed = int(test_counts.get(cls, 0))
        if observed <= 0:
            return True
        expected = max(1, int(round(int(global_counts[cls]) * float(test_size))))
        min_acceptable = max(1, int(round(0.5 * expected)))
        if observed < min_acceptable:
            return True

    return False


def split_features_labels(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float,
    seed: int,
    split_mode: str,
    anti_duplicate_split: bool = False,
    group_split_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, bool, bool]:
    """
    Returns train_X, test_X, train_y, test_y, split_shuffle, stratified_split.
    """
    if split_mode == "random":
        if anti_duplicate_split:
            if group_split_cols:
                valid_group_cols = [c for c in group_split_cols if c in X.columns]
                group_df = X[valid_group_cols].copy() if valid_group_cols else X.copy()
            else:
                group_df = X.copy()

            groups = pd.util.hash_pandas_object(
                group_df.reset_index(drop=True),
                index=False,
            ).to_numpy()
            unique_groups = np.unique(groups)
            if unique_groups.size >= 2:
                best_split: tuple[np.ndarray, np.ndarray] | None = None
                best_coverage = -1
                expected_classes = int(y.nunique())
                min_classes_each = min(2, expected_classes)
                for attempt in range(20):
                    splitter = GroupShuffleSplit(
                        n_splits=1,
                        test_size=test_size,
                        random_state=seed + attempt,
                    )
                    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
                    train_classes = int(y.iloc[train_idx].nunique())
                    test_classes = int(y.iloc[test_idx].nunique())
                    coverage = train_classes + test_classes
                    if coverage > best_coverage:
                        best_coverage = coverage
                        best_split = (train_idx, test_idx)
                    if train_classes >= min_classes_each and test_classes >= min_classes_each:
                        best_split = (train_idx, test_idx)
                        break

                if best_split is not None:
                    train_idx, test_idx = best_split
                    train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
                    train_idx, test_idx = _ensure_shareable_classes_in_test(y, train_idx, test_idx)
                    train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
                    train_X, test_X = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
                    train_y, test_y = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
                    return train_X, test_X, train_y, test_y, True, False

        stratify_y = y if y.value_counts().min() >= 2 else None
        train_X, test_X, train_y, test_y = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=stratify_y,
        )
        # Safety net (especially when stratify is unavailable due to very rare classes).
        combined = pd.concat([train_X, test_X], axis=0).reset_index(drop=True)
        combined_y = pd.concat([train_y, test_y], axis=0).reset_index(drop=True)
        train_idx = np.arange(len(train_X), dtype=int)
        test_idx = np.arange(len(train_X), len(combined), dtype=int)
        train_idx, test_idx = _ensure_all_classes_in_train(combined_y, train_idx, test_idx)
        train_idx, test_idx = _ensure_shareable_classes_in_test(combined_y, train_idx, test_idx)
        train_idx, test_idx = _ensure_all_classes_in_train(combined_y, train_idx, test_idx)
        train_X, test_X = combined.iloc[train_idx].copy(), combined.iloc[test_idx].copy()
        train_y, test_y = combined_y.iloc[train_idx].copy(), combined_y.iloc[test_idx].copy()
        return train_X, test_X, train_y, test_y, True, bool(stratify_y is not None)

    if split_mode == "chrono_global":
        train_idx, test_idx = _temporal_global_split_indices(len(y), test_size)
        used_stratified = False
        if _should_fallback_from_chrono_global(y, test_idx, test_size):
            alt_train_idx, alt_test_idx = _temporal_stratified_split_indices(y, test_size)
            if alt_train_idx.size > 0 and alt_test_idx.size > 0:
                train_idx, test_idx = alt_train_idx, alt_test_idx
                used_stratified = True
        train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
        train_idx, test_idx = _ensure_shareable_classes_in_test(y, train_idx, test_idx)
        train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
        train_X, test_X = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        train_y, test_y = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        return train_X, test_X, train_y, test_y, False, used_stratified

    if split_mode == "chrono_stratified":
        train_idx, test_idx = _temporal_stratified_split_indices(y, test_size)
        if train_idx.size == 0 or test_idx.size == 0:
            # Safe fallback if class topology makes chrono stratification degenerate.
            return split_features_labels(
                X,
                y,
                test_size=test_size,
                seed=seed,
                split_mode="random",
            )
        train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
        train_idx, test_idx = _ensure_shareable_classes_in_test(y, train_idx, test_idx)
        train_idx, test_idx = _ensure_all_classes_in_train(y, train_idx, test_idx)
        train_X, test_X = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        train_y, test_y = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        return train_X, test_X, train_y, test_y, False, True

    raise ValueError(f"Unsupported split_mode: {split_mode}")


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
        "--subset-stage",
        choices=["before_split", "after_split"],
        default="before_split",
        help=(
            "When to apply subset sampling: "
            "'before_split' reproduces baseline notebook order; "
            "'after_split' applies split first, then samples train subset (strict anti-leakage)."
        ),
    )
    parser.add_argument(
        "--test-subset-size-after-split",
        type=int,
        default=0,
        help=(
            "Optional cap for test set size when --subset-stage=after_split. "
            "0 keeps full test split."
        ),
    )
    parser.add_argument(
        "--subset-mode",
        choices=["proportional", "binary_balanced", "multiclass_balanced", "multiclass_tempered"],
        default="proportional",
        help=(
            "Subset selection strategy: "
            "'proportional' keeps rare classes + proportionally samples majorities; "
            "'binary_balanced' enforces 50/50 split for binary targets; "
            "'multiclass_balanced' enforces near-uniform class quotas for multiclass targets; "
            "'multiclass_tempered' keeps unequal ratios but tempers extreme imbalance."
        ),
    )
    parser.add_argument(
        "--multiclass-temper-alpha",
        type=float,
        default=0.5,
        help=(
            "Tempering exponent for --subset-mode=multiclass_tempered. "
            "0.0 ~ balanced, 1.0 ~ proportional."
        ),
    )
    parser.add_argument(
        "--multiclass-min-per-class",
        type=int,
        default=50,
        help=(
            "Minimum per-class quota for --subset-mode=multiclass_tempered "
            "(best-effort under fixed subset size)."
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
        "--unsw-multiclass-grouping",
        choices=["none", "coarse6", "coarse3"],
        default="none",
        help=(
            "Optional UNSW multiclass label grouping before encoding. "
            "'coarse6' maps attack_cat to: normal, generic, exploits, fuzzers, dos_recon, rare_intrusion; "
            "'coarse3' maps attack_cat to: normal, common_attack, rare_attack."
        ),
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
        "--deduplicate-before-split",
        action="store_true",
        help=(
            "Drop exact duplicate feature rows on the sampled subset before train/test split "
            "(keep first occurrence, preserves temporal order)."
        ),
    )
    parser.add_argument(
        "--deduplicate-before-subset",
        action="store_true",
        help=(
            "Drop exact duplicate feature rows after baseline preprocessing and before subset sampling. "
            "Useful to keep near-target subset size while avoiding duplicate leakage."
        ),
    )
    parser.add_argument(
        "--no-split-shuffle",
        action="store_true",
        help="Disable shuffle in train/test split (useful for temporal-order experiments).",
    )
    parser.add_argument(
        "--split-mode",
        choices=["random", "chrono_global", "chrono_stratified"],
        default="random",
        help=(
            "Train/test split strategy: "
            "'random' (stratified when possible), "
            "'chrono_global' (prefix train, suffix test), "
            "'chrono_stratified' (time-order split inside each class)."
        ),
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
    parser.add_argument(
        "--anti-duplicate-split",
        action="store_true",
        help=(
            "For random split only: keep duplicate rows in the same split "
            "(group-aware split) to avoid train/test contamination."
        ),
    )
    parser.add_argument(
        "--group-split-cols",
        default="",
        help=(
            "Optional comma-separated feature columns for group-aware random split. "
            "If provided with --anti-duplicate-split, rows sharing these identity fields "
            "are kept in the same split."
        ),
    )
    parser.add_argument(
        "--drop-feature-cols",
        default="",
        help=(
            "Optional comma-separated feature columns to drop before split/scaling "
            "(e.g., srcip,dstip,sport,dsport,stime,ltime)."
        ),
    )
    return parser.parse_args()


def resolve_target_column(dataset: str, unsw_task: str) -> str:
    if dataset == "unsw_nb15":
        return "attack_cat" if unsw_task == "multiclass" else "label"
    return TARGET_COLUMNS[dataset]


def maybe_group_unsw_multiclass_labels(
    df: pd.DataFrame,
    *,
    unsw_task: str,
    grouping: str,
) -> tuple[pd.DataFrame, dict[str, str] | None]:
    if unsw_task != "multiclass" or grouping == "none":
        return df, None
    if "attack_cat" not in df.columns:
        return df, None

    if grouping not in {"coarse6", "coarse3"}:
        raise ValueError(f"Unsupported UNSW multiclass grouping strategy: {grouping}")

    out = df.copy()
    src = out["attack_cat"].astype(str).str.strip().str.lower()
    if grouping == "coarse6":
        mapping = UNSW_MULTICLASS_COARSE6_MAP
        default_label = "rare_intrusion"
    else:
        mapping = UNSW_MULTICLASS_COARSE3_MAP
        default_label = "rare_attack"
    mapped = src.map(mapping).fillna(default_label)
    out["attack_cat"] = mapped
    return out, dict(mapping)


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
    group_split_cols = [c.strip() for c in str(args.group_split_cols).split(",") if c.strip()]
    drop_feature_cols = [c.strip() for c in str(args.drop_feature_cols).split(",") if c.strip()]

    print(f"[1/7] Loading dataset '{args.dataset}' from: {root}")
    raw_df = load_dataset(
        args.dataset,
        root,
        cicids_files=cicids_files,
        kdd_file=args.kdd_file,
        unsw_multiclass=(args.dataset == "unsw_nb15" and args.unsw_task == "multiclass"),
    )
    unsw_group_map: dict[str, str] | None = None
    if args.dataset == "unsw_nb15" and args.unsw_task == "multiclass":
        raw_df, unsw_group_map = maybe_group_unsw_multiclass_labels(
            raw_df,
            unsw_task=args.unsw_task,
            grouping=args.unsw_multiclass_grouping,
        )
        if unsw_group_map is not None:
            grouped_counts = raw_df["attack_cat"].astype(str).value_counts()
            print(
                "        Applied UNSW multiclass grouping "
                f"({args.unsw_multiclass_grouping}): classes={grouped_counts.shape[0]}"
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

    dedupe_removed_before_subset = 0
    if args.deduplicate_before_subset:
        feature_cols = [c for c in proc_df.columns if c != target_col]
        if feature_cols:
            before = int(len(proc_df))
            proc_df = proc_df.loc[
                ~proc_df[feature_cols].duplicated(keep="first")
            ].reset_index(drop=True)
            dedupe_removed_before_subset = before - int(len(proc_df))
            if dedupe_removed_before_subset > 0:
                print(
                    f"[2.1/7] Deduplicated preprocessed frame before subset: "
                    f"removed {dedupe_removed_before_subset} exact feature-duplicate rows"
                )

    split_mode = args.split_mode
    if args.no_split_shuffle and split_mode == "random":
        split_mode = "chrono_global"

    dedupe_removed_rows = 0
    dropped_feature_cols: list[str] = []
    split_shuffle = False
    stratified_split = False
    train_size_before_subset_sampling: int | None = None
    test_size_before_subset_sampling: int | None = None
    test_sampling_applied_after_split = False

    if args.subset_stage == "before_split":
        print(f"[3/7] Creating imbalanced subset (size budget={args.subset_size})")
        if args.subset_mode == "binary_balanced":
            subset_df = create_binary_balanced_subset(
                proc_df,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )
        elif args.subset_mode == "multiclass_balanced":
            subset_df = create_multiclass_balanced_subset(
                proc_df,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )
        elif args.subset_mode == "multiclass_tempered":
            subset_df = create_multiclass_tempered_subset(
                proc_df,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                alpha=args.multiclass_temper_alpha,
                min_per_class=args.multiclass_min_per_class,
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

        if args.deduplicate_before_split:
            feature_cols = [c for c in subset_df.columns if c != target_col]
            if feature_cols:
                before = int(len(subset_df))
                subset_df = subset_df.loc[
                    ~subset_df[feature_cols].duplicated(keep="first")
                ].reset_index(drop=True)
                dedupe_removed_rows = before - int(len(subset_df))
                if dedupe_removed_rows > 0:
                    print(
                        f"[3.1/7] Deduplicated sampled subset before split: "
                        f"removed {dedupe_removed_rows} exact feature-duplicate rows"
                    )

        if drop_feature_cols:
            removable = [c for c in drop_feature_cols if c in subset_df.columns and c != target_col]
            if removable:
                subset_df = subset_df.drop(columns=removable)
                dropped_feature_cols = sorted(removable)
                print(
                    f"[3.2/7] Dropped requested feature columns before split/scaling: "
                    f"{', '.join(dropped_feature_cols)}"
                )

        print(f"[4/7] Scaling numeric features (mode={args.scaling_mode})")
        if args.scaling_mode == "full_subset":
            scaled_df, scaled_columns = scale_features_fit_on_full_data(subset_df, target_col=target_col)
            X_all = scaled_df.drop(columns=[target_col])
            y_all = scaled_df[target_col]
            train_X, test_X, train_y, test_y, split_shuffle, stratified_split = split_features_labels(
                X_all,
                y_all,
                test_size=args.test_size,
                seed=args.seed,
                split_mode=split_mode,
                anti_duplicate_split=bool(args.anti_duplicate_split),
                group_split_cols=group_split_cols,
            )
        else:
            # Leakage-safe path: split first, fit scaler on train only, then transform test/full.
            X_raw = subset_df.drop(columns=[target_col]).copy()
            y_all = subset_df[target_col].copy()
            train_X, test_X, train_y, test_y, split_shuffle, stratified_split = split_features_labels(
                X_raw,
                y_all,
                test_size=args.test_size,
                seed=args.seed,
                split_mode=split_mode,
                anti_duplicate_split=bool(args.anti_duplicate_split),
                group_split_cols=group_split_cols,
            )

            scaled_columns = train_X.select_dtypes(include=["number"]).columns.tolist()
            if scaled_columns:
                scaler = StandardScaler()
                train_X = train_X.copy()
                test_X = test_X.copy()
                scaler.fit(train_X[scaled_columns].astype(float))
                train_scaled = pd.DataFrame(
                    scaler.transform(train_X[scaled_columns].astype(float)),
                    index=train_X.index,
                    columns=scaled_columns,
                )
                test_scaled = pd.DataFrame(
                    scaler.transform(test_X[scaled_columns].astype(float)),
                    index=test_X.index,
                    columns=scaled_columns,
                )
                train_X = train_X.drop(columns=scaled_columns).join(train_scaled)
                test_X = test_X.drop(columns=scaled_columns).join(test_scaled)

                X_all = X_raw.copy()
                all_scaled = pd.DataFrame(
                    scaler.transform(X_all[scaled_columns].astype(float)),
                    index=X_all.index,
                    columns=scaled_columns,
                )
                X_all = X_all.drop(columns=scaled_columns).join(all_scaled)
            else:
                X_all = X_raw.copy()

            scaled_df = pd.concat(
                [X_all.reset_index(drop=True), y_all.reset_index(drop=True)],
                axis=1,
            )
    else:
        print(
            f"[3/7] Split-first strict mode: split on full preprocessed data, "
            f"then sample train subset (budget={args.subset_size})"
        )
        X_raw_full = proc_df.drop(columns=[target_col]).copy()
        y_raw_full = proc_df[target_col].copy()
        train_X_raw, test_X_raw, train_y_raw, test_y_raw, split_shuffle, stratified_split = split_features_labels(
            X_raw_full,
            y_raw_full,
            test_size=args.test_size,
            seed=args.seed,
            split_mode=split_mode,
            anti_duplicate_split=bool(args.anti_duplicate_split),
            group_split_cols=group_split_cols,
        )
        train_size_before_subset_sampling = int(len(train_X_raw))
        test_size_before_subset_sampling = int(len(test_X_raw))

        train_df_full = pd.concat(
            [train_X_raw.reset_index(drop=True), train_y_raw.reset_index(drop=True)],
            axis=1,
        )
        if args.subset_mode == "binary_balanced":
            train_subset_df = create_binary_balanced_subset(
                train_df_full,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )
        elif args.subset_mode == "multiclass_balanced":
            train_subset_df = create_multiclass_balanced_subset(
                train_df_full,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )
        elif args.subset_mode == "multiclass_tempered":
            train_subset_df = create_multiclass_tempered_subset(
                train_df_full,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                alpha=args.multiclass_temper_alpha,
                min_per_class=args.multiclass_min_per_class,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )
        else:
            train_subset_df = create_imbalanced_subset(
                train_df_full,
                target_col=target_col,
                new_dataset_size=args.subset_size,
                large_class_threshold=args.large_class_threshold,
                random_state=args.seed,
                preserve_original_order=args.preserve_original_order,
            )

        test_df_full = pd.concat(
            [test_X_raw.reset_index(drop=True), test_y_raw.reset_index(drop=True)],
            axis=1,
        )
        if args.test_subset_size_after_split > 0 and len(test_df_full) > int(args.test_subset_size_after_split):
            test_subset_df = create_imbalanced_subset(
                test_df_full,
                target_col=target_col,
                new_dataset_size=int(args.test_subset_size_after_split),
                large_class_threshold=args.large_class_threshold,
                random_state=args.seed + 17,
                preserve_original_order=args.preserve_original_order,
            )
            test_sampling_applied_after_split = True
            print(
                "        Test split capped after split-first mode: "
                f"{len(test_df_full)} -> {len(test_subset_df)} rows"
            )
        else:
            test_subset_df = test_df_full.copy()

        if args.deduplicate_before_split:
            dedupe_cols_train = [c for c in train_subset_df.columns if c != target_col]
            dedupe_cols_test = [c for c in test_subset_df.columns if c != target_col]
            before = int(len(train_subset_df) + len(test_subset_df))
            if dedupe_cols_train:
                train_subset_df = train_subset_df.loc[
                    ~train_subset_df[dedupe_cols_train].duplicated(keep="first")
                ].reset_index(drop=True)
            if dedupe_cols_test:
                test_subset_df = test_subset_df.loc[
                    ~test_subset_df[dedupe_cols_test].duplicated(keep="first")
                ].reset_index(drop=True)
            dedupe_removed_rows = before - int(len(train_subset_df) + len(test_subset_df))
            if dedupe_removed_rows > 0:
                print(
                    f"[3.1/7] Deduplicated sampled train/test after split-first mode: "
                    f"removed {dedupe_removed_rows} exact feature-duplicate rows"
                )

        if drop_feature_cols:
            removable = [c for c in drop_feature_cols if c in train_subset_df.columns and c != target_col]
            if removable:
                train_subset_df = train_subset_df.drop(columns=removable)
                test_subset_df = test_subset_df.drop(columns=removable)
                dropped_feature_cols = sorted(removable)
                print(
                    f"[3.2/7] Dropped requested feature columns before scaling: "
                    f"{', '.join(dropped_feature_cols)}"
                )

        subset_df = pd.concat([train_subset_df, test_subset_df], ignore_index=True)
        train_X = train_subset_df.drop(columns=[target_col]).copy()
        train_y = train_subset_df[target_col].copy()
        test_X = test_subset_df.drop(columns=[target_col]).copy()
        test_y = test_subset_df[target_col].copy()

        print(f"[4/7] Scaling numeric features (mode={args.scaling_mode})")
        if args.scaling_mode == "full_subset":
            scaled_columns = train_X.select_dtypes(include=["number"]).columns.tolist()
            if scaled_columns:
                scaler = StandardScaler()
                scaler.fit(subset_df[scaled_columns].astype(float))
                train_scaled = pd.DataFrame(
                    scaler.transform(train_X[scaled_columns].astype(float)),
                    index=train_X.index,
                    columns=scaled_columns,
                )
                test_scaled = pd.DataFrame(
                    scaler.transform(test_X[scaled_columns].astype(float)),
                    index=test_X.index,
                    columns=scaled_columns,
                )
                train_X = train_X.drop(columns=scaled_columns).join(train_scaled)
                test_X = test_X.drop(columns=scaled_columns).join(test_scaled)
            X_all = pd.concat([train_X.reset_index(drop=True), test_X.reset_index(drop=True)], axis=0)
        else:
            scaled_columns = train_X.select_dtypes(include=["number"]).columns.tolist()
            if scaled_columns:
                scaler = StandardScaler()
                scaler.fit(train_X[scaled_columns].astype(float))
                train_scaled = pd.DataFrame(
                    scaler.transform(train_X[scaled_columns].astype(float)),
                    index=train_X.index,
                    columns=scaled_columns,
                )
                test_scaled = pd.DataFrame(
                    scaler.transform(test_X[scaled_columns].astype(float)),
                    index=test_X.index,
                    columns=scaled_columns,
                )
                train_X = train_X.drop(columns=scaled_columns).join(train_scaled)
                test_X = test_X.drop(columns=scaled_columns).join(test_scaled)
            X_all = pd.concat([train_X.reset_index(drop=True), test_X.reset_index(drop=True)], axis=0)

        y_all = pd.concat([train_y.reset_index(drop=True), test_y.reset_index(drop=True)], axis=0)
        scaled_df = pd.concat([X_all.reset_index(drop=True), y_all.reset_index(drop=True)], axis=1)

    print("[5/7] Train/test split + adaptive graph construction")
    subset_classes = sorted(pd.Series(y_all).unique().tolist())
    train_classes = sorted(pd.Series(train_y).unique().tolist())
    test_classes = sorted(pd.Series(test_y).unique().tolist())
    missing_in_train = [c for c in subset_classes if c not in set(train_classes)]
    class_counts_all = pd.Series(y_all).value_counts()
    shareable_classes = sorted([c for c in subset_classes if int(class_counts_all.get(c, 0)) >= 2])
    missing_in_test_shareable = [c for c in shareable_classes if c not in set(test_classes)]
    if missing_in_train:
        raise RuntimeError(
            f"Class-coverage guard failed: classes missing in train split: {missing_in_train}"
        )
    if missing_in_test_shareable:
        raise RuntimeError(
            "Class-coverage guard failed: shareable classes missing in test split: "
            f"{missing_in_test_shareable}"
        )
    print(
        "        Class coverage check: OK "
        f"(subset={len(subset_classes)} classes, train={len(train_classes)}, test={len(test_classes)})"
    )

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
        "subset_stage": args.subset_stage,
        "test_subset_size_after_split": (
            int(args.test_subset_size_after_split) if int(args.test_subset_size_after_split) > 0 else None
        ),
        "train_size_before_subset_sampling": train_size_before_subset_sampling,
        "test_size_before_subset_sampling": test_size_before_subset_sampling,
        "test_sampling_applied_after_split": bool(test_sampling_applied_after_split),
        "subset_mode": args.subset_mode,
        "multiclass_temper_alpha": (
            float(args.multiclass_temper_alpha)
            if args.subset_mode == "multiclass_tempered"
            else None
        ),
        "multiclass_min_per_class": (
            int(args.multiclass_min_per_class)
            if args.subset_mode == "multiclass_tempered"
            else None
        ),
        "deduplicate_before_subset": bool(args.deduplicate_before_subset),
        "dedupe_removed_before_subset": int(dedupe_removed_before_subset),
        "deduplicate_before_split": bool(args.deduplicate_before_split),
        "dedupe_removed_rows": int(dedupe_removed_rows),
        "subset_classes": [str(c) for c in subset_classes],
        "train_classes": [str(c) for c in train_classes],
        "test_classes": [str(c) for c in test_classes],
        "missing_in_train_after_split": [str(c) for c in missing_in_train],
        "missing_in_test_shareable_after_split": [str(c) for c in missing_in_test_shareable],
        "scaling_mode": args.scaling_mode,
        "large_class_threshold": args.large_class_threshold,
        "preserve_original_order": bool(args.preserve_original_order),
        "split_mode": split_mode,
        "split_shuffle": bool(split_shuffle),
        "anti_duplicate_split": bool(args.anti_duplicate_split),
        "group_split_cols": group_split_cols,
        "dropped_feature_cols": dropped_feature_cols,
        "window_size": args.window_size,
        "step_size": args.step_size,
        "snapshot_count": int(len(snapshot_ranges)),
        "k": args.k,
        "adaptive_metric": args.adaptive_metric,
        "threshold": args.threshold,
        "stratified_split": bool(stratified_split),
        "unsw_task": args.unsw_task if args.dataset == "unsw_nb15" else None,
        "unsw_multiclass_grouping": (
            args.unsw_multiclass_grouping if args.dataset == "unsw_nb15" and args.unsw_task == "multiclass" else None
        ),
        "unsw_multiclass_group_map": unsw_group_map,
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
