from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PreprocessResult:
    frame: pd.DataFrame
    target_mapping: dict[str, int] | None
    encoded_feature_columns: list[str]


def preprocess_data_like_reference(df: pd.DataFrame, target_col: str) -> PreprocessResult:
    work = df.copy()

    numeric_cols = work.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = work.select_dtypes(exclude=["number"]).columns.tolist()

    if numeric_cols:
        work[numeric_cols] = work[numeric_cols].replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=numeric_cols)

    if categorical_cols:
        # Drop missing feature categories, but do not drop target rows here.
        # Target NaNs (if any) are handled explicitly below after dataset-level
        # leakage-safe label normalization.
        categorical_feature_cols = [c for c in categorical_cols if c != target_col]
        if categorical_feature_cols:
            work = work.dropna(subset=categorical_feature_cols)

    target_mapping = None
    encoded_feature_columns: list[str] = []

    if target_col not in work.columns:
        raise KeyError(f"Target column '{target_col}' does not exist after preprocessing.")
    work = work.dropna(subset=[target_col])

    for col in categorical_cols:
        if col == target_col:
            continue
        le = LabelEncoder()
        work[col] = le.fit_transform(work[col].astype(str))
        encoded_feature_columns.append(col)

    if work[target_col].dtype.kind not in "biufc":
        target_encoder = LabelEncoder()
        work[target_col] = target_encoder.fit_transform(work[target_col].astype(str))
        target_mapping = {
            str(cls_name): int(idx)
            for idx, cls_name in enumerate(target_encoder.classes_)
        }

    return PreprocessResult(
        frame=work,
        target_mapping=target_mapping,
        encoded_feature_columns=encoded_feature_columns,
    )


def compute_class_distribution(labels: pd.Series) -> pd.DataFrame:
    counts = labels.value_counts(dropna=False)
    ratios = counts / float(len(labels))
    out = pd.DataFrame(
        {
            "class": counts.index.astype(str),
            "count": counts.values.astype(int),
            "ratio": ratios.values,
        }
    )
    return out


def create_imbalanced_subset(
    df: pd.DataFrame,
    target_col: str,
    *,
    new_dataset_size: int = 5000,
    large_class_threshold: int = 500,
    random_state: int = 42,
    preserve_original_order: bool = False,
) -> pd.DataFrame:
    class_counts = df[target_col].value_counts()
    large_classes = class_counts[class_counts > large_class_threshold]
    small_classes = class_counts[class_counts <= large_class_threshold]

    sampled_data = []

    rare_total = int(small_classes.sum())
    if rare_total > int(new_dataset_size):
        raise ValueError(
            f"Cannot keep all rare classes: rare_total={rare_total} exceeds "
            f"new_dataset_size={new_dataset_size}. Increase new_dataset_size."
        )

    # Keep all rare classes exactly as requested.
    for class_label in small_classes.index:
        sampled_data.append(df[df[target_col] == class_label])

    majority_budget = int(new_dataset_size) - rare_total
    if majority_budget > 0 and not large_classes.empty:
        total_large_samples = int(large_classes.sum())
        target_total_large = min(majority_budget, total_large_samples)

        # Proportional allocation on majority classes with exact sum match.
        quotas = (large_classes / total_large_samples) * target_total_large
        base_counts = quotas.astype(int)
        remainder = int(target_total_large - int(base_counts.sum()))
        if remainder > 0:
            fractional = (quotas - base_counts).sort_values(ascending=False)
            for class_label in fractional.index[:remainder]:
                base_counts[class_label] += 1

        for class_label, original_count in large_classes.items():
            sample_size = min(int(base_counts[class_label]), int(original_count))
            if sample_size <= 0:
                continue
            sampled_class = df[df[target_col] == class_label].sample(
                n=sample_size,
                random_state=random_state,
            )
            sampled_data.append(sampled_class)

    if not sampled_data:
        # Fallback: if thresholds create empty splits, sample globally.
        sampled_data = [df.sample(n=min(int(new_dataset_size), len(df)), random_state=random_state)]

    reduced = pd.concat(sampled_data, axis=0)
    if preserve_original_order:
        reduced = reduced.sort_index()
    reduced = reduced.reset_index(drop=True)
    return reduced


def create_binary_balanced_subset(
    df: pd.DataFrame,
    target_col: str,
    *,
    new_dataset_size: int = 5000,
    random_state: int = 42,
    preserve_original_order: bool = False,
) -> pd.DataFrame:
    class_counts = df[target_col].value_counts()
    if len(class_counts) != 2:
        raise ValueError(
            f"Binary balanced mode requires exactly 2 classes, found {len(class_counts)}."
        )
    if new_dataset_size <= 0:
        raise ValueError("new_dataset_size must be > 0.")

    per_class = int(new_dataset_size // 2)
    remainder = int(new_dataset_size - (2 * per_class))

    # Put remainder on minority class (if any) to slightly favor attacks when odd size.
    minority_label = class_counts.idxmin()
    target_counts = {label: per_class for label in class_counts.index}
    if remainder > 0:
        target_counts[minority_label] += remainder

    sampled_parts = []
    for label in class_counts.index:
        target_n = int(target_counts[label])
        available = int(class_counts[label])
        replace = target_n > available
        part = df[df[target_col] == label].sample(
            n=target_n,
            replace=replace,
            random_state=random_state,
        )
        sampled_parts.append(part)

    reduced = pd.concat(sampled_parts, axis=0)
    if preserve_original_order:
        reduced = reduced.sort_index()
    else:
        reduced = reduced.sample(frac=1.0, random_state=random_state)
    return reduced.reset_index(drop=True)


def scale_features_fit_on_full_data(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, list[str]]:
    feature_df = df.drop(columns=[target_col]).copy()
    label_series = df[target_col].copy()

    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    scaler = StandardScaler()
    feature_df[numeric_cols] = scaler.fit_transform(feature_df[numeric_cols])

    merged = pd.concat([feature_df, label_series], axis=1)
    return merged, numeric_cols


def random_oversample_to_min_count(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    min_count: int,
    random_state: int = 42,
    shuffle: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    if min_count <= 0:
        raise ValueError("min_count must be > 0 for oversampling.")

    work = X.copy()
    work["_target_tmp_"] = y.values
    counts = work["_target_tmp_"].value_counts()
    pieces = [work]

    for class_label, count in counts.items():
        count = int(count)
        if count >= min_count:
            continue
        needed = min_count - count
        class_rows = work[work["_target_tmp_"] == class_label]
        sampled = class_rows.sample(
            n=needed,
            replace=True,
            random_state=random_state + int(class_label) if str(class_label).isdigit() else random_state,
        )
        pieces.append(sampled)

    out = pd.concat(pieces, axis=0)
    if shuffle:
        out = out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    y_out = out["_target_tmp_"].copy()
    X_out = out.drop(columns=["_target_tmp_"])
    return X_out, y_out
