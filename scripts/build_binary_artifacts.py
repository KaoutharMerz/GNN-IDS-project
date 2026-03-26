from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create binary views (normal vs attack) from existing artifact folders.")
    parser.add_argument("--artifacts-root", required=True, help="Root with source dataset artifact folders.")
    parser.add_argument(
        "--output-root",
        default="",
        help="Destination root for generated binary artifact folders. Default: artifacts-root.",
    )
    parser.add_argument(
        "--datasets",
        default="nsl_kdd_os,kdd_cup_99_os,cicids2017_os,unsw_nb15_multiclass_os",
        help="Comma-separated source dataset folders under artifacts-root.",
    )
    parser.add_argument("--output-suffix", default="_binary")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _looks_normal(name: str) -> bool:
    key = str(name).strip().lower()
    return ("normal" in key) or ("benign" in key)


def _resolve_normal_class_id(label_legend: dict[str, Any] | None) -> int:
    if not label_legend:
        return 0

    # Case A: {"0": "normal", ...}
    for k, v in label_legend.items():
        if _looks_normal(v):
            try:
                return int(k)
            except Exception:
                pass

    # Case B: {"normal": 1, ...}
    for k, v in label_legend.items():
        if _looks_normal(k):
            try:
                return int(v)
            except Exception:
                pass

    return 0


def _to_binary_distribution(y: np.ndarray) -> pd.DataFrame:
    vals, counts = np.unique(y.astype(int), return_counts=True)
    total = int(counts.sum())
    rows = []
    for c, n in zip(vals.tolist(), counts.tolist()):
        rows.append({"class": int(c), "count": int(n), "ratio": float(n / max(1, total))})
    return pd.DataFrame(rows).sort_values("class").reset_index(drop=True)


def _convert_snapshot_manifest(src_csv: Path, dst_csv: Path, normal_id: int) -> None:
    if not src_csv.exists():
        return
    df = pd.read_csv(src_csv)
    if "label_distribution" not in df.columns:
        df.to_csv(dst_csv, index=False)
        return

    converted: list[str] = []
    for raw in df["label_distribution"].tolist():
        if not isinstance(raw, str) or not raw.strip():
            converted.append(str({0: 0, 1: 0}))
            continue
        try:
            payload = ast.literal_eval(raw)
        except Exception:
            converted.append(str({0: 0, 1: 0}))
            continue
        if not isinstance(payload, dict):
            converted.append(str({0: 0, 1: 0}))
            continue
        normal_count = 0
        attack_count = 0
        for k, v in payload.items():
            try:
                cid = int(k)
            except Exception:
                continue
            cnt = int(v)
            if cid == int(normal_id):
                normal_count += cnt
            else:
                attack_count += cnt
        converted.append(str({0: normal_count, 1: attack_count}))

    out = df.copy()
    out["label_distribution"] = converted
    out.to_csv(dst_csv, index=False)


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.write_bytes(src.read_bytes())


def main() -> None:
    args = parse_args()
    root = Path(args.artifacts_root).expanduser().resolve()
    out_root = Path(args.output_root).expanduser().resolve() if args.output_root else root
    out_root.mkdir(parents=True, exist_ok=True)
    datasets = _parse_csv_list(args.datasets)

    for ds in datasets:
        src = root / ds
        if not src.exists():
            print(f"[skip] Missing source dataset folder: {src}")
            continue

        dst = out_root / f"{ds}{args.output_suffix}"
        if dst.exists():
            if args.overwrite:
                for p in sorted(dst.rglob("*"), reverse=True):
                    if p.is_file():
                        p.unlink()
                    else:
                        p.rmdir()
                dst.rmdir()
            else:
                print(f"[skip] Destination exists: {dst} (use --overwrite)")
                continue
        dst.mkdir(parents=True, exist_ok=True)

        metadata_path = src / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        legend_path = src / "label_legend.json"
        label_legend = json.loads(legend_path.read_text(encoding="utf-8")) if legend_path.exists() else None
        normal_id = _resolve_normal_class_id(label_legend)

        train_npz = np.load(src / "train_graph.npz")
        test_npz = np.load(src / "test_graph.npz")

        y_train_bin = (train_npz["y"].astype(int) != int(normal_id)).astype(np.int64)
        y_test_bin = (test_npz["y"].astype(int) != int(normal_id)).astype(np.int64)

        np.savez_compressed(
            dst / "train_graph.npz",
            x=train_npz["x"],
            y=y_train_bin,
            edge_index=train_npz["edge_index"],
        )
        np.savez_compressed(
            dst / "test_graph.npz",
            x=test_npz["x"],
            y=y_test_bin,
            edge_index=test_npz["edge_index"],
        )

        # Recompute class distributions where possible.
        subset_total = np.concatenate([y_train_bin, y_test_bin], axis=0)
        dist_subset = _to_binary_distribution(subset_total)
        dist_subset.to_csv(dst / "class_distribution_subset.csv", index=False)

        for name in [
            "class_distribution_train_before_oversample.csv",
            "class_distribution_train_after_oversample.csv",
            "class_distribution_preprocessed.csv",
        ]:
            src_csv = src / name
            if src_csv.exists():
                try:
                    original = pd.read_csv(src_csv)
                    if "class" in original.columns and "count" in original.columns:
                        counts = {0: 0, 1: 0}
                        for _, row in original.iterrows():
                            cid = int(row["class"])
                            cnt = int(row["count"])
                            if cid == int(normal_id):
                                counts[0] += cnt
                            else:
                                counts[1] += cnt
                        total = counts[0] + counts[1]
                        out = pd.DataFrame(
                            [
                                {"class": 0, "count": counts[0], "ratio": counts[0] / max(1, total)},
                                {"class": 1, "count": counts[1], "ratio": counts[1] / max(1, total)},
                            ]
                        )
                        out.to_csv(dst / name, index=False)
                    else:
                        _copy_if_exists(src_csv, dst / name)
                except Exception:
                    _copy_if_exists(src_csv, dst / name)

        _convert_snapshot_manifest(src / "snapshot_manifest.csv", dst / "snapshot_manifest.csv", normal_id=normal_id)

        metadata_out = dict(metadata)
        metadata_out["source_dataset"] = ds
        metadata_out["binary_view"] = True
        metadata_out["normal_class_id_in_source"] = int(normal_id)
        metadata_out["target_col"] = f"{metadata.get('target_col', 'label')}_binary"
        metadata_out["label_legend"] = {"0": "normal", "1": "attack"}
        metadata_out["train_size"] = int(y_train_bin.shape[0])
        metadata_out["test_size"] = int(y_test_bin.shape[0])
        metadata_out["subset_shape"] = [int(subset_total.shape[0]), int(train_npz["x"].shape[1] + 1)]
        with (dst / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata_out, f, indent=2)
        with (dst / "label_legend.json").open("w", encoding="utf-8") as f:
            json.dump({"0": "normal", "1": "attack"}, f, indent=2)

        print(f"[ok] {ds} -> {dst.name} (normal_id={normal_id})")


if __name__ == "__main__":
    main()
