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

            all_nodes = torch.cat([src, dst]).unique()
            id_map    = torch.zeros(int(all_nodes.max().item()) + 1, dtype=torch.long)
            id_map[all_nodes] = torch.arange(len(all_nodes))
            edge_index = torch.stack([id_map[src], id_map[dst]], dim=0)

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
