# -*- coding: utf-8 -*-
"""
adapt/build_linegraphs.py
==========================
Construit des line-graph snapshots pour DLGNN depuis deux sources :

  Source A — DIDS .pt (TemporalData) : pour EdgeIIoT, CIC-ToN-IoT
  Source B — nos snapshot graphs (train/val/test_graphs.pt) : pour V2 701515, V3

Structure d'un line-graph snapshot (PyG Data) :
    x           : [N, feat_dim]  features de chaque flow (nœud)
    edge_index  : [2, M]         connexions entre flows partageant une IP
    y           : [N]            label binaire de chaque flow

Usage :
    from adapt.build_linegraphs import build_linegraphs_from_pt, build_linegraphs_from_snapshots
"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict
from typing import List
import torch
from torch_geometric.data import Data, TemporalData

sys.path.insert(0, str(Path(__file__).parent.parent))
from dids_setup import TRAIN_FRAC, VAL_FRAC


# ─── Utilitaire commun : flow-graph → line-graph ─────────────────────────────

def _build_line_graph(src_ids: torch.Tensor,
                      dst_ids: torch.Tensor,
                      features: torch.Tensor,
                      labels:   torch.Tensor,
                      max_neighbors_per_ip: int = 0) -> Data:
    """
    Étant donné un batch de flows (src_ids, dst_ids, features, labels),
    construit le line-graph où :
      - chaque flow = un nœud (features = flow features)
      - deux flows partagent une arête s'ils ont un IP en commun (src ou dst)
    """
    n = features.size(0)
    if n == 0:
        return Data(x=torch.zeros(0, features.size(1)),
                    edge_index=torch.zeros(2, 0, dtype=torch.long),
                    y=torch.zeros(0, dtype=torch.long))

    # Index : IP → liste d'indices de flows
    ip_to_flows: dict[int, list[int]] = defaultdict(list)
    for i, (s, d) in enumerate(zip(src_ids.tolist(), dst_ids.tolist())):
        ip_to_flows[s].append(i)
        ip_to_flows[d].append(i)

    # Construire les arêtes (paires de flows partageant une IP)
    edges_u, edges_v = [], []
    for flows in ip_to_flows.values():
        if len(flows) < 2:
            continue
        k = len(flows) - 1 if max_neighbors_per_ip <= 0 else max_neighbors_per_ip
        for a in range(len(flows)):
            upper = min(a + 1 + k, len(flows))
            for b in range(a + 1, upper):
                u, v = flows[a], flows[b]
                edges_u.extend([u, v])
                edges_v.extend([v, u])

    if edges_u:
        edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)

    return Data(x=features.float(), edge_index=edge_index, y=labels.long())


# ─── Source A : DIDS .pt → line-graph snapshots ──────────────────────────────

def build_linegraphs_from_pt(
    pt_path:    str | Path,
    window:     int = 200,   # events par snapshot (= batch_size DIDS)
    max_per_ip: int = 0,
) -> dict[str, List[Data]]:
    """
    Charge un DIDS .pt et produit des snapshots de line-graphs.
    Split 70/15/15 chronologique.
    window = nb d'events par snapshot (DIDS batch_size = 200).
    """
    pt_path = Path(pt_path)
    td  = torch.load(pt_path, weights_only=False, map_location="cpu")
    n   = td.num_events
    n_tr = int(n * TRAIN_FRAC)
    n_va = int(n * VAL_FRAC)

    ranges = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, n)}
    result: dict[str, List[Data]] = {}

    for split, (lo, hi) in ranges.items():
        graphs = []
        for start in range(lo, hi, window):
            end = min(start + window, hi)
            idx = torch.arange(start, end)
            lg = _build_line_graph(
                td.src[idx], td.dst[idx], td.msg[idx], td.label[idx],
                max_neighbors_per_ip=max_per_ip)
            graphs.append(lg)
        result[split] = graphs
        print(f"  [{split}] {len(graphs)} snapshots", flush=True)
    return result


# ─── Source B : nos snapshot graphs → line-graph snapshots ───────────────────

def build_linegraphs_from_snapshots(
    graph_dir: str | Path,
    max_neighbors_per_ip: int = 0,
) -> dict[str, List[Data]]:
    """
    Charge train/val/test_graphs.pt (nos snapshot graphs)
    et construit les line-graphs snapshot par snapshot.

    Chaque snapshot est un PyG Data avec :
        edge_index : [2, E]   (src_node, dst_node = node IDs)
        edge_attr  : [E, F]   (features)
        y          : [E]      (labels par edge = par flow)
    → Dans le line-graph, chaque edge du snapshot devient un nœud.
      Deux nœuds sont reliés s'ils partagent un nœud dans le graphe original.
    """
    graph_dir = Path(graph_dir)
    result: dict[str, List[Data]] = {}

    for split in ("train", "val", "test"):
        pt_path = graph_dir / f"{split}_graphs.pt"
        assert pt_path.exists(), f"Fichier manquant: {pt_path}"
        snapshots = torch.load(pt_path, weights_only=False, map_location="cpu")
        lg_list   = []
        n_real_total = 0
        n_aux_total = 0

        for snap in snapshots:
            ei = snap.edge_index          # [2, E]
            ea = snap.edge_attr           # [E, F]
            yl = snap.y if hasattr(snap, "y") else torch.zeros(ei.size(1), dtype=torch.long)
            if snap.edge_index.size(1) == 0:
                continue
            # Our graphs may contain auxiliary reverse/motif edges with y=-1.
            # DLGNN line-graph nodes must correspond to real NetFlow records only.
            real_mask = yl >= 0
            if not bool(real_mask.any()):
                continue
            n_real_total += int(real_mask.sum().item())
            n_aux_total += int((~real_mask).sum().item())
            ei = ei[:, real_mask]
            ea = ea[real_mask]
            yl = yl[real_mask]
            # Dans nos graphs : node_id dans edge_index = IP (recodé)
            src_ids = ei[0]   # node source de chaque flow
            dst_ids = ei[1]   # node dest   de chaque flow
            # Binarise y toujours : 0=benign, >0=attack.
            yl_bin = (yl > 0).long()
            lg = _build_line_graph(src_ids, dst_ids, ea, yl_bin,
                                   max_neighbors_per_ip=max_neighbors_per_ip)
            if lg.x.size(0) > 0:
                lg_list.append(lg)

        result[split] = lg_list
        print(f"  [{split}] {len(lg_list)} line-graph snapshots "
              f"(real_flow_edges={n_real_total}, filtered_aux_edges={n_aux_total})", flush=True)
    return result


def build_linegraphs_from_snapshots_mc(
    graph_dir: str | Path,
    ds_key: str = None,
    max_neighbors_per_ip: int = 0,
) -> dict[str, List[Data]]:
    """
    Comme build_linegraphs_from_snapshots mais conserve g.y original (multiclasse).
    Pour cic_v3, applique CIC_V3_GROUPING sur g.y.
    """
    from adapt.load_our_split import CIC_V3_GROUPING
    import torch

    graph_dir = Path(graph_dir)
    result: dict[str, List[Data]] = {}

    for split in ("train", "val", "test"):
        pt_path = graph_dir / f"{split}_graphs.pt"
        assert pt_path.exists(), f"Fichier manquant: {pt_path}"
        snapshots = torch.load(pt_path, weights_only=False, map_location="cpu")
        lg_list   = []
        n_real_total = 0
        n_aux_total = 0

        for snap in snapshots:
            ei = snap.edge_index
            ea = snap.edge_attr
            yl = snap.y if hasattr(snap, "y") else torch.zeros(ei.size(1), dtype=torch.long)
            if snap.edge_index.size(1) == 0:
                continue
            # Keep only real flow edges. Synthetic reverse/motif edges (y=-1)
            # are structural for our model, but must not become line-graph nodes.
            real_mask = yl >= 0
            if not bool(real_mask.any()):
                continue
            n_real_total += int(real_mask.sum().item())
            n_aux_total += int((~real_mask).sum().item())
            ei = ei[:, real_mask]
            ea = ea[real_mask]
            yl = yl[real_mask]
            src_ids = ei[0]; dst_ids = ei[1]
            # MC : garde y tel quel après filtrage des arêtes auxiliaires.
            yl_mc = yl.clone().long()
            if ds_key == "cic_v3":
                yl_mc = torch.tensor(
                    [CIC_V3_GROUPING.get(int(v), 0) for v in yl_mc.tolist()],
                    dtype=torch.long)
            lg = _build_line_graph(src_ids, dst_ids, ea, yl_mc,
                                   max_neighbors_per_ip=max_neighbors_per_ip)
            if lg.x.size(0) > 0:
                lg_list.append(lg)

        result[split] = lg_list
        print(f"  [{split}] {len(lg_list)} line-graph snapshots (MC) "
              f"(real_flow_edges={n_real_total}, filtered_aux_edges={n_aux_total})", flush=True)
    return result


def save_linegraphs(lg_dict: dict[str, List[Data]], out_dir: str | Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, graphs in lg_dict.items():
        p = out_dir / f"{split}_linegraphs.pt"
        torch.save(graphs, p)
        print(f"  Sauvegardé {p.name} ({len(graphs)} snapshots)")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from dids_setup import DIDS_COMPAT, ADDITIONAL_V2, V3_DATASETS, WORKSPACE

    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["pt", "graphs"], required=True,
                   help="pt = DIDS .pt | graphs = nos snapshot graphs")
    p.add_argument("--dataset", required=True,
                   help="clé dans dids_setup (ex: edge, ton_cic, bot_v2, bot_v3)")
    p.add_argument("--window", type=int, default=200)
    args = p.parse_args()

    all_cfg = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS}
    cfg     = all_cfg[args.dataset]
    out_dir = WORKSPACE / "adapt_cache" / "linegraphs" / args.dataset

    print(f"\n=== Linegraphs — {cfg['nice']} (source={args.source}) ===")
    if args.source == "pt":
        assert cfg["pt"] is not None, "Pas de .pt pour ce dataset"
        lg = build_linegraphs_from_pt(cfg["pt"], window=args.window)
    else:
        assert cfg["our_graphs"] is not None, "Pas de our_graphs pour ce dataset"
        version = "v3" if "v3" in args.dataset else "v2"
        lg = build_linegraphs_from_snapshots(cfg["our_graphs"])

    save_linegraphs(lg, out_dir)
    print(f"\nTerminé → {out_dir}")
