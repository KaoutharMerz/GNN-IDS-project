from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def adaptive_graph_construction(
    features: np.ndarray,
    *,
    k: int = 20,
    adaptive_metric: str = "euclidean",
    threshold: float = 0.5,
) -> np.ndarray:
    num_nodes = int(features.shape[0])
    if num_nodes <= 1:
        return np.zeros((2, 0), dtype=np.int64)

    k_eff = max(1, min(int(k), num_nodes - 1))

    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=adaptive_metric)
    nn.fit(features)
    distances, neighbors = nn.kneighbors(features, return_distance=True)

    # Drop self-neighbor at position 0.
    distances = distances[:, 1:]
    neighbors = neighbors[:, 1:]

    # Local scaling makes threshold stable across datasets and feature spaces.
    local_scale = np.median(distances, axis=1)
    local_scale = np.clip(local_scale, 1e-6, None)

    src: list[int] = []
    dst: list[int] = []

    for i in range(num_nodes):
        nbr_idx = neighbors[i]
        d_i = distances[i]
        denom = np.clip(local_scale[i] * local_scale[nbr_idx], 1e-12, None)
        sim = np.exp(-(d_i ** 2) / denom)
        keep = sim >= float(threshold)

        # Avoid disconnected nodes when similarity threshold is too strict.
        if not np.any(keep):
            keep[np.argmin(d_i)] = True

        kept_neighbors = nbr_idx[keep]
        if kept_neighbors.size == 0:
            continue
        src.extend([i] * int(kept_neighbors.size))
        dst.extend(kept_neighbors.tolist())

    if not src:
        chain_src = np.arange(0, num_nodes - 1, dtype=np.int64)
        chain_dst = np.arange(1, num_nodes, dtype=np.int64)
        edge_index = np.vstack([chain_src, chain_dst])
    else:
        edge_index = np.vstack([np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)])

    # Undirected graph for stable message passing.
    rev = edge_index[[1, 0], :]
    edge_index = np.concatenate([edge_index, rev], axis=1)
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    edge_index = np.unique(edge_index, axis=1)
    return edge_index.astype(np.int64, copy=False)


def build_snapshot_ranges(num_rows: int, window_size: int, step_size: int) -> list[tuple[int, int]]:
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if step_size <= 0:
        raise ValueError("step_size must be > 0")
    if num_rows <= 0:
        return []
    if num_rows < window_size:
        return [(0, num_rows)]
    return [(start, start + window_size) for start in range(0, num_rows - window_size + 1, step_size)]


def snapshot_label_distribution(labels: np.ndarray, ranges: list[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for snapshot_id, (start, end) in enumerate(ranges):
        snap_labels = labels[start:end]
        values, counts = np.unique(snap_labels, return_counts=True)
        distribution = {str(v): int(c) for v, c in zip(values, counts)}
        rows.append(
            {
                "snapshot_id": snapshot_id,
                "start_idx": start,
                "end_idx": end,
                "num_nodes": int(end - start),
                "label_distribution": distribution,
            }
        )
    return pd.DataFrame(rows)


def materialize_snapshot_graphs(
    features: np.ndarray,
    labels: np.ndarray,
    ranges: list[tuple[int, int]],
    output_dir: Path,
    *,
    max_snapshots: int,
    k: int,
    adaptive_metric: str,
    threshold: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    total = min(max_snapshots, len(ranges))

    for snapshot_id, (start, end) in enumerate(ranges[:total]):
        x = features[start:end]
        y = labels[start:end]
        edge_index = adaptive_graph_construction(
            x,
            k=k,
            adaptive_metric=adaptive_metric,
            threshold=threshold,
        )
        file_path = output_dir / f"snapshot_{snapshot_id:05d}.npz"
        np.savez_compressed(
            file_path,
            x=x,
            y=y,
            edge_index=edge_index,
            start_idx=start,
            end_idx=end,
        )
