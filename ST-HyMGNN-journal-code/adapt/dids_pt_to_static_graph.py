# -*- coding: utf-8 -*-
"""
adapt/dids_pt_to_static_graph.py
==================================
Convertit un .pt DIDS (TemporalData) en 3 graphes statiques PyG (Data)
compatibles avec GraphIDS : edge_index, edge_attr, edge_labels.

GraphIDS attend (PreSplitNetFlowDataset) :
    data.edge_index  : [2, E]
    data.edge_attr   : [E, feat_dim]
    data.edge_labels : [E]        (0=benign, 1=attack)
    data.num_nodes   : int

Usage :
    from adapt.dids_pt_to_static_graph import dids_pt_to_graphids_splits
    train_g, val_g, test_g = dids_pt_to_graphids_splits("CIC-ToN-IoT.pt")
    torch.save({"train": train_g, "val": val_g, "test": test_g}, "graphids_ton.pt")
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch_geometric.data import Data, TemporalData

sys.path.insert(0, str(Path(__file__).parent.parent))
from dids_setup import TRAIN_FRAC, VAL_FRAC


def _slice_td(td: TemporalData, lo: int, hi: int) -> Data:
    """Extrait [lo:hi] du TemporalData -> static PyG Data."""
    idx         = torch.arange(lo, hi)
    edge_index  = torch.stack([td.src[idx], td.dst[idx]], dim=0)
    edge_attr   = td.msg[idx].float()
    edge_labels = td.label[idx].long()
    num_nodes   = int(max(td.src.max(), td.dst.max()).item()) + 1
    return Data(
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_labels=edge_labels,
        num_nodes=num_nodes,
    )


def dids_pt_to_graphids_splits(
    pt_path: str | Path,
) -> tuple[Data, Data, Data]:
    """
    Charge un .pt DIDS, split 70/15/15 chronologique,
    retourne (train_graph, val_graph, test_graph) pour GraphIDS.
    """
    pt_path = Path(pt_path)
    print(f"Chargement {pt_path.name} ...", flush=True)
    td = torch.load(pt_path, weights_only=False, map_location="cpu")
    n  = td.num_events
    n_tr = int(n * TRAIN_FRAC)
    n_va = int(n * VAL_FRAC)

    print(f"  Total events: {n} | train:{n_tr} val:{n_va} test:{n - n_tr - n_va}")
    print(f"  msg dim: {td.msg.shape[1]}")

    train_g = _slice_td(td, 0,            n_tr)
    val_g   = _slice_td(td, n_tr,         n_tr + n_va)
    test_g  = _slice_td(td, n_tr + n_va,  n)

    for name, g in [("train", train_g), ("val", val_g), ("test", test_g)]:
        n_att = int(g.edge_labels.sum())
        print(f"  {name}: {g.num_edges} edges  ({n_att} attaques, "
              f"{g.num_edges - n_att} benign)  nodes={g.num_nodes}")
    return train_g, val_g, test_g


def save_graphids_splits(pt_path: str | Path, out_dir: str | Path):
    """Sauvegarde train/val/test_graph.pt dans out_dir (compatible PreSplitNetFlowDataset)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_g, val_g, test_g = dids_pt_to_graphids_splits(pt_path)
    torch.save(train_g, out_dir / "train_graph.pt")
    torch.save(val_g,   out_dir / "val_graph.pt")
    torch.save(test_g,  out_dir / "test_graph.pt")
    print(f"  Sauvegarde dans {out_dir}")
    return train_g, val_g, test_g


def rows_to_static_graphids(graph_dir: str | Path, version: str = "v2") -> tuple[Data, Data, Data]:
    """
    Charge train/val/test_rows.csv (nos graphs 701515) et construit
    des graphes statiques compatibles GraphIDS avec les vrais node IDs (IP+port encodes).

    Utiliser cette fonction pour bot_v2 / ton_v2 (pas de .pt DIDS disponible).
    GraphIDS attend : edge_index, edge_attr, edge_labels, num_nodes.
    """
    from adapt.rows_to_temporaldata import load_temporal_from_csv

    graph_dir = Path(graph_dir)
    tds = {}
    all_src, all_dst = [], []

    for split in ("train", "val", "test"):
        csv = graph_dir / f"{split}_rows.csv"
        assert csv.exists(), f"Manquant: {csv}"
        print(f"  Chargement {csv.name} ...", flush=True)
        td = load_temporal_from_csv(csv, version=version)
        tds[split] = td
        all_src.append(td.src)
        all_dst.append(td.dst)
        print(f"    -> {td.num_events} events", flush=True)

    global_max = int(torch.cat(all_src + all_dst).max().item()) + 1

    splits = {}
    for split, td in tds.items():
        edge_index  = torch.stack([td.src, td.dst], dim=0)
        edge_attr   = td.msg.float()
        edge_labels = td.label.long()
        n_att = int(edge_labels.sum())
        print(f"  [{split}] {td.num_events} edges  ({n_att} attaques, "
              f"{td.num_events - n_att} benign)  nodes={global_max}", flush=True)
        splits[split] = Data(edge_index=edge_index, edge_attr=edge_attr,
                             edge_labels=edge_labels, num_nodes=global_max)
    return splits["train"], splits["val"], splits["test"]


def save_graphids_splits_from_snapshots(graph_dir: str | Path, out_dir: str | Path,
                                        version: str = "v2"):
    """Convertit nos rows.csv -> static GraphIDS et sauvegarde dans out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_g, val_g, test_g = rows_to_static_graphids(graph_dir, version=version)
    torch.save(train_g, out_dir / "train_graph.pt")
    torch.save(val_g,   out_dir / "val_graph.pt")
    torch.save(test_g,  out_dir / "test_graph.pt")
    print(f"  Sauvegarde dans {out_dir}", flush=True)
    return train_g, val_g, test_g


if __name__ == "__main__":
    import sys
    from dids_setup import DIDS_COMPAT, WORKSPACE

    keys = sys.argv[1:] if len(sys.argv) > 1 else ["edge", "ton_cic"]
    for key in keys:
        cfg = DIDS_COMPAT[key]
        out = WORKSPACE / "adapt_cache" / "graphids" / key
        print(f"\n=== {cfg['nice']} ===")
        save_graphids_splits(cfg["pt"], out)
