# -*- coding: utf-8 -*-
"""
adapt/rows_to_temporaldata.py
==============================
Charge train_rows.csv / val_rows.csv / test_rows.csv (nos graphs 701515/v3_unified)
et retourne des TemporalData compatibles DIDS.

Usage :
    from adapt.rows_to_temporaldata import load_splits_as_temporaldata
    train_td, val_td, test_td = load_splits_as_temporaldata(graph_dir, version="v2")
"""
from __future__ import annotations
import ipaddress
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import TemporalData

sys.path.insert(0, str(Path(__file__).parent.parent))
from dids_setup import FEAT_COLS_V2, FEAT_COLS_V3


# ── Encodage IP+port → node_id entier (même logique que DIDS addr2num) ────────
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


# ── Chargeur principal ────────────────────────────────────────────────────────
def load_temporal_from_csv(csv_path: Path, version: str = "v2") -> TemporalData:
    """
    Charge un rows.csv et construit un TemporalData.

    Colonnes requises dans le CSV :
        IPV4_SRC_ADDR, L4_SRC_PORT, IPV4_DST_ADDR, L4_DST_PORT,
        FLOW_START_MILLISECONDS, y_binary, y_multi
        + les 41 (v2) ou 49 (v3) features flow.
    """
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
    """
    Retourne (train_td, val_td, test_td) depuis les 3 rows.csv d'un graph_dir.
    """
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
    # Test rapide sur BoT IoT V2
    from dids_setup import ADDITIONAL_V2
    cfg = ADDITIONAL_V2["bot_v2"]
    tr, va, te = load_splits_as_temporaldata(cfg["our_graphs"], version="v2")
    print(f"BoT IoT V2 — train:{tr.num_events} val:{va.num_events} test:{te.num_events}")
    print(f"msg shape train: {tr.msg.shape}")
    print(f"src range: {tr.src.min()}–{tr.src.max()}")
