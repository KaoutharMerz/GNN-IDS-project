from __future__ import annotations
from paths import RELEASE_ROOT

import ipaddress
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import TemporalData

sys.path.insert(0, str(RELEASE_ROOT))
from dids_setup import FEAT_COLS_V2, FEAT_COLS_V3

def _ip_port_encode(ip: str, port) -> int:
    try:
        b_ip   = bin(int(ipaddress.IPv4Address(ip))).replace("0b","").zfill(32)
        b_port = bin(int(port)).replace("0b","").zfill(16)
        return int(b_ip + b_port, 2) & 0x7FFF_FFFF
    except Exception:
        return 0

def _series_to_node_ids(ip_col: pd.Series, port_col: pd.Series) -> torch.Tensor:
    raw = [_ip_port_encode(ip, p) for ip, p in zip(ip_col, port_col)]
    unique_sorted = sorted(set(raw))
    remap = {v: i for i, v in enumerate(unique_sorted)}
    return torch.tensor([remap[x] for x in raw], dtype=torch.long)

def load_temporal_from_csv(csv_path: Path, version: str = "v2") -> TemporalData:

    df = pd.read_csv(csv_path, low_memory=False)
    df = df.fillna(0)

    feat_cols = FEAT_COLS_V2 if version == "v2" else FEAT_COLS_V3
    present   = [c for c in feat_cols if c in df.columns]
    if len(present) < len(feat_cols):
        missing = set(feat_cols) - set(present)
        print(f"[rows_to_temporaldata] WARN: {len(missing)} features absentes, remplies à 0: {missing}")

    src    = _series_to_node_ids(df["IPV4_SRC_ADDR"], df["L4_SRC_PORT"])
    dst    = _series_to_node_ids(df["IPV4_DST_ADDR"], df["L4_DST_PORT"])
    t      = torch.tensor(df["FLOW_START_MILLISECONDS"].values, dtype=torch.long)
    msg    = torch.tensor(df[present].values, dtype=torch.float32)
    label  = torch.tensor(df["y_binary"].values, dtype=torch.long)
    attack = torch.tensor(df["y_multi"].values,  dtype=torch.long)

    return TemporalData(src=src, dst=dst, t=t, msg=msg, label=label, attack=attack)

def load_splits_as_temporaldata(
    graph_dir: Path,
    version: str = "v2",
) -> tuple[TemporalData, TemporalData, TemporalData]:

    graph_dir = Path(graph_dir)
    splits = {}
    for split in ("train", "val", "test"):
        csv = graph_dir / f"{split}_rows.csv"
        assert csv.exists(), f"Fichier manquant: {csv}"
        print(f"  Chargement {csv.name} ...", flush=True)
        splits[split] = load_temporal_from_csv(csv, version=version)
        print(f"    → {splits[split].num_events} events, msg={splits[split].msg.shape}", flush=True)
    return splits["train"], splits["val"], splits["test"]

if __name__ == "__main__":

    from dids_setup import ADDITIONAL_V2
    cfg = ADDITIONAL_V2["bot_v2"]
    tr, va, te = load_splits_as_temporaldata(cfg["our_graphs"], version="v2")
    print(f"BoT IoT V2 — train:{tr.num_events} val:{va.num_events} test:{te.num_events}")
    print(f"msg shape train: {tr.msg.shape}")
    print(f"src range: {tr.src.min()}–{tr.src.max()}")
