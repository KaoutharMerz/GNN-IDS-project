# -*- coding: utf-8 -*-
"""
adapt/pt_to_snapshots.py
=========================
Convertit un DIDS TemporalData .pt → listes de snapshot PyG Data
compatibles avec notre OursModel (edge_index, edge_attr, y).

Usage :
    from adapt.pt_to_snapshots import pt_to_snapshots
    train_g, val_g, test_g = pt_to_snapshots(pt_path, window=200)
"""
from __future__ import annotations
from pathlib import Path
from typing import List

import torch
from torch_geometric.data import Data


def pt_to_snapshots(
    pt_path: str | Path,
    window:  int = 200,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
) -> tuple[List[Data], List[Data], List[Data]]:
    """
    Charge un DIDS .pt et découpe en snapshots fenêtrés.

    Chaque snapshot est un PyG Data avec :
      edge_index : [2, E]   src/dst node IDs (reindexés 0-based dans la fenêtre)
      edge_attr  : [E, F]   flow features (= msg)
      y          : [E]      label binaire
      x          : [N, F]   features nœuds = moyenne des features des flows adjacents
    """
    pt_path = Path(pt_path)
    td = torch.load(pt_path, weights_only=False, map_location="cpu")
    n  = td.num_events
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)

    ranges = {
        "train": (0,      n_tr),
        "val":   (n_tr,   n_tr + n_va),
        "test":  (n_tr + n_va, n),
    }

    result = {}
    for split, (lo, hi) in ranges.items():
        graphs = []
        for start in range(lo, hi, window):
            end   = min(start + window, hi)
            idx   = torch.arange(start, end)
            src   = td.src[idx]
            dst   = td.dst[idx]
            feat  = td.msg[idx].float()
            lab   = td.label[idx].long()

            # Reindex nodes 0-based dans la fenêtre
            all_nodes = torch.cat([src, dst]).unique()
            id_map    = torch.zeros(int(all_nodes.max().item()) + 1, dtype=torch.long)
            id_map[all_nodes] = torch.arange(len(all_nodes))
            edge_index = torch.stack([id_map[src], id_map[dst]], dim=0)

            # Features nœuds = moyenne des edge_attr adjacents
            n_nodes = len(all_nodes)
            x = torch.zeros(n_nodes, feat.size(1))
            cnt = torch.zeros(n_nodes, 1)
            for i, (s, d) in enumerate(zip(edge_index[0].tolist(), edge_index[1].tolist())):
                x[s] += feat[i]; cnt[s] += 1
                x[d] += feat[i]; cnt[d] += 1
            x = x / cnt.clamp(min=1)

            g = Data(x=x, edge_index=edge_index, edge_attr=feat, y=lab)
            graphs.append(g)
        result[split] = graphs
        print(f"  [{split}] {len(graphs)} snapshots", flush=True)

    return result["train"], result["val"], result["test"]
