from __future__ import annotations
from paths import RELEASE_ROOT

import os
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import scipy.sparse as sp
import torch

_BASE = RELEASE_ROOT / "dids_data_our_split"

REGISTRY = {

    "bot_v2":  ("NF-BoT-IoT-v2",    _BASE / "NF-BoT-IoT-v2-v2_our_split.pt"),
    "ton_v2":  ("NF-ToN-IoT-v2",    _BASE / "NF-ToN-IoT-v2-v2_our_split.pt"),
    "unsw_v2": ("NF-UNSW-NB15-v2",  _BASE / "NF-UNSW-NB15-v2_our_split.pt"),

    "bot_v3":  ("NF-BoT-IoT-v3",    _BASE / "NF-BoT-IoT-v3_our_split.pt"),
    "cic_v3":  ("NF-CICIDS2018-v3", _BASE / "NF-CICIDS2018-v3_our_split.pt"),
    "ton_v3":  ("NF-ToN-IoT-v3",    _BASE / "NF-ToN-IoT-v3_our_split.pt"),
    "unsw_v3": ("NF-UNSW-NB15-v3",  _BASE / "NF-UNSW-NB15-v3_our_split.pt"),
}

def override_registry_root(data_root: str):

    global REGISTRY
    base = Path(data_root) / "dids_td"
    REGISTRY = {
        "bot_v2":  ("NF-BoT-IoT-v2",    base / "NF-BoT-IoT-v2-v2_our_split.pt"),
        "ton_v2":  ("NF-ToN-IoT-v2",    base / "NF-ToN-IoT-v2-v2_our_split.pt"),
        "unsw_v2": ("NF-UNSW-NB15-v2",  base / "NF-UNSW-NB15-v2_our_split.pt"),
        "bot_v3":  ("NF-BoT-IoT-v3",    base / "NF-BoT-IoT-v3_our_split.pt"),
        "cic_v3":  ("NF-CICIDS2018-v3", base / "NF-CICIDS2018-v3_our_split.pt"),
        "ton_v3":  ("NF-ToN-IoT-v3",    base / "NF-ToN-IoT-v3_our_split.pt"),
        "unsw_v3": ("NF-UNSW-NB15-v3",  base / "NF-UNSW-NB15-v3_our_split.pt"),
    }

def _raw_splits(ds_key: str):

    _, path = REGISTRY[ds_key]
    assert Path(path).exists(), f"TemporalData manquant: {path}"
    return torch.load(str(path), map_location="cpu", weights_only=False)

def _zscore_columns(x: np.ndarray) -> np.ndarray:
    mu = x.mean(0, keepdims=True)
    std = x.std(0, keepdims=True).clip(1e-6)
    return ((x - mu) / std).astype(np.float32)

def _build_node_features(src: np.ndarray, dst: np.ndarray, msg: np.ndarray,
                         n_nodes: int, mode: str) -> np.ndarray:
    fd = msg.shape[1]
    if mode == "mean":
        acc = np.zeros((n_nodes, fd), dtype=np.float32)
        cnt = np.zeros(n_nodes, dtype=np.float32)
        np.add.at(acc, src, msg)
        np.add.at(acc, dst, msg)
        np.add.at(cnt, src, 1.0)
        np.add.at(cnt, dst, 1.0)
        cnt = np.where(cnt > 0, cnt, 1.0)
        return (acc / cnt[:, None]).astype(np.float32)

    if mode != "stats":
        raise ValueError(f"Unknown node feature mode: {mode}")

    total_sum = np.zeros((n_nodes, fd), dtype=np.float32)
    total_sq = np.zeros((n_nodes, fd), dtype=np.float32)
    out_sum = np.zeros((n_nodes, fd), dtype=np.float32)
    in_sum = np.zeros((n_nodes, fd), dtype=np.float32)
    total_cnt = np.zeros(n_nodes, dtype=np.float32)
    out_cnt = np.zeros(n_nodes, dtype=np.float32)
    in_cnt = np.zeros(n_nodes, dtype=np.float32)

    np.add.at(total_sum, src, msg)
    np.add.at(total_sum, dst, msg)
    np.add.at(total_sq, src, msg * msg)
    np.add.at(total_sq, dst, msg * msg)
    np.add.at(out_sum, src, msg)
    np.add.at(in_sum, dst, msg)
    np.add.at(total_cnt, src, 1.0)
    np.add.at(total_cnt, dst, 1.0)
    np.add.at(out_cnt, src, 1.0)
    np.add.at(in_cnt, dst, 1.0)

    safe_total = np.where(total_cnt > 0, total_cnt, 1.0)
    safe_out = np.where(out_cnt > 0, out_cnt, 1.0)
    safe_in = np.where(in_cnt > 0, in_cnt, 1.0)
    total_mean = total_sum / safe_total[:, None]
    out_mean = out_sum / safe_out[:, None]
    in_mean = in_sum / safe_in[:, None]
    total_var = np.maximum(total_sq / safe_total[:, None] - total_mean * total_mean, 0.0)
    total_std = np.sqrt(total_var).astype(np.float32)
    count_feat = np.stack([
        np.log1p(total_cnt),
        np.log1p(out_cnt),
        np.log1p(in_cnt),
    ], axis=1).astype(np.float32)

    x = np.concatenate([total_mean, total_std, out_mean, in_mean, count_feat], axis=1)
    return _zscore_columns(x)

def load_for_dmgi_ssdcm(ds_key: str, K: int = 4, feature_mode: str = "mean",
                        adjacency_mode: str = "benign"):

    splits = _raw_splits(ds_key)
    tr_td = splits["train"]; va_td = splits["val"]; te_td = splits["test"]

    def to_np(td_attr):
        return td_attr.numpy().astype(np.int64)

    tr_src_raw = to_np(tr_td.src); tr_dst_raw = to_np(tr_td.dst)
    va_src_raw = to_np(va_td.src); va_dst_raw = to_np(va_td.dst)
    te_src_raw = to_np(te_td.src); te_dst_raw = to_np(te_td.dst)
    tr_lbl = to_np(tr_td.label); va_lbl = to_np(va_td.label); te_lbl = to_np(te_td.label)

    all_n = np.unique(np.concatenate([tr_src_raw, tr_dst_raw,
                                       va_src_raw, va_dst_raw,
                                       te_src_raw, te_dst_raw]))
    rmap = np.empty(int(all_n.max()) + 1, dtype=np.int64)
    rmap[all_n] = np.arange(len(all_n), dtype=np.int64)
    N = len(all_n)
    tr_src = rmap[tr_src_raw]; tr_dst = rmap[tr_dst_raw]
    va_src = rmap[va_src_raw]; va_dst = rmap[va_dst_raw]
    te_src = rmap[te_src_raw]; te_dst = rmap[te_dst_raw]

    tr_msg = tr_td.msg.float().numpy()
    va_msg = va_td.msg.float().numpy()
    te_msg = te_td.msg.float().numpy()
    mu  = tr_msg.mean(0, keepdims=True)
    std = tr_msg.std(0,  keepdims=True).clip(1e-6)
    tr_msg = (tr_msg - mu) / std
    va_msg = (va_msg - mu) / std
    te_msg = (te_msg - mu) / std

    X = _build_node_features(tr_src, tr_dst, tr_msg, N, feature_mode)
    fd = X.shape[1]
    X_t = torch.FloatTensor(X).unsqueeze(0)

    if adjacency_mode == "benign":
        edge_mask = tr_lbl == 0
    elif adjacency_mode == "all":
        edge_mask = np.ones_like(tr_lbl, dtype=bool)
    else:
        raise ValueError(f"Unknown adjacency_mode: {adjacency_mode}")
    b_src = tr_src[edge_mask]; b_dst = tr_dst[edge_mask]
    b_t   = tr_td.t.numpy()[edge_mask]
    chunks = np.array_split(np.argsort(b_t, kind="stable"), K)
    adjs = []
    for chunk in chunks:
        if len(chunk) == 0:
            a = sp.eye(N, format="csr")
        else:
            s_c = b_src[chunk]; d_c = b_dst[chunk]
            a = sp.csr_matrix(
                (np.ones(len(s_c) * 2, dtype=np.float32),
                 (np.concatenate([s_c, d_c]), np.concatenate([d_c, s_c]))),
                shape=(N, N))
            a += sp.eye(N, format="csr")
        adjs.append(_sp_to_torch(_normalize_adj(a)))

    for name, lbl_sl in [("train", tr_lbl), ("val", va_lbl), ("test", te_lbl)]:
        bn = int((lbl_sl == 0).sum()); at = int((lbl_sl == 1).sum())
        print(f"  {name:5s}: {len(lbl_sl):,} edges (benign={bn}, attack={at})")
    print(f"  adjacency_mode={adjacency_mode} edges={len(b_src):,}")

    return (X_t, adjs, N, fd,
            tr_src, tr_dst, tr_lbl,
            va_src, va_dst, va_lbl,
            te_src, te_dst, te_lbl)

def load_for_eresgat_egraphsage(ds_key: str, max_neigh: int = 50):

    from collections import defaultdict
    splits = _raw_splits(ds_key)
    tr_td = splits["train"]; va_td = splits["val"]; te_td = splits["test"]

    tr_src_raw = tr_td.src.numpy().astype(np.int64)
    tr_dst_raw = tr_td.dst.numpy().astype(np.int64)
    va_src_raw = va_td.src.numpy().astype(np.int64)
    va_dst_raw = va_td.dst.numpy().astype(np.int64)
    te_src_raw = te_td.src.numpy().astype(np.int64)
    te_dst_raw = te_td.dst.numpy().astype(np.int64)

    all_n = np.unique(np.concatenate([tr_src_raw, tr_dst_raw,
                                       va_src_raw, va_dst_raw,
                                       te_src_raw, te_dst_raw]))
    rmap = np.empty(int(all_n.max()) + 1, dtype=np.int64)
    rmap[all_n] = np.arange(len(all_n), dtype=np.int64)
    N = len(all_n)

    tr_src = rmap[tr_src_raw]; tr_dst = rmap[tr_dst_raw]
    va_src = rmap[va_src_raw]; va_dst = rmap[va_dst_raw]
    te_src = rmap[te_src_raw]; te_dst = rmap[te_dst_raw]

    all_src = np.concatenate([tr_src, va_src, te_src])
    all_dst = np.concatenate([tr_dst, va_dst, te_dst])

    tr_msg = tr_td.msg.float().numpy()
    va_msg = va_td.msg.float().numpy()
    te_msg = te_td.msg.float().numpy()
    mu  = tr_msg.mean(0, keepdims=True)
    std = tr_msg.std(0,  keepdims=True).clip(1e-6)
    all_msg = np.concatenate([
        (tr_msg - mu) / std,
        (va_msg - mu) / std,
        (te_msg - mu) / std,
    ], axis=0)

    device = torch.device("cpu")
    edge_feat = torch.tensor(all_msg, dtype=torch.float, device=device)
    adj       = np.column_stack([all_src, all_dst])

    tr_lbl = tr_td.label.numpy().astype(np.int64)
    va_lbl = va_td.label.numpy().astype(np.int64)
    te_lbl = te_td.label.numpy().astype(np.int64)
    labels = np.concatenate([tr_lbl, va_lbl, te_lbl])

    n_tr = len(tr_src); n_va = len(va_src)
    adj_lists = defaultdict(set)
    for i in range(n_tr):
        if len(adj_lists[tr_src[i]]) < max_neigh: adj_lists[tr_src[i]].add(i)
        if len(adj_lists[tr_dst[i]]) < max_neigh: adj_lists[tr_dst[i]].add(i)

    lbl_t = torch.tensor(labels, dtype=torch.long, device=device)
    tr_idx  = np.arange(0,    n_tr)
    val_idx = np.arange(n_tr, n_tr + n_va)
    te_idx  = np.arange(n_tr + n_va, len(labels))

    for name, sl in [("train", tr_lbl), ("val", va_lbl), ("test", te_lbl)]:
        bn = int((sl == 0).sum()); at = int((sl == 1).sum())
        print(f"  {name:5s}: {len(sl):,} edges (benign={bn}, attack={at})")

    return edge_feat, adj, adj_lists, labels, lbl_t, N, device, tr_idx, val_idx, te_idx

def load_for_euler(ds_key: str, window: int = 60000):

    splits = _raw_splits(ds_key)
    tr_td = splits["train"]; va_td = splits["val"]; te_td = splits["test"]

    tr_src_raw = tr_td.src.numpy().astype(np.int64)
    tr_dst_raw = tr_td.dst.numpy().astype(np.int64)
    va_src_raw = va_td.src.numpy().astype(np.int64)
    va_dst_raw = va_td.dst.numpy().astype(np.int64)
    te_src_raw = te_td.src.numpy().astype(np.int64)
    te_dst_raw = te_td.dst.numpy().astype(np.int64)

    all_n = np.unique(np.concatenate([tr_src_raw, tr_dst_raw,
                                       va_src_raw, va_dst_raw,
                                       te_src_raw, te_dst_raw]))
    rmap = np.empty(int(all_n.max()) + 1, dtype=np.int64)
    rmap[all_n] = np.arange(len(all_n), dtype=np.int64)
    N = len(all_n)

    tr_msg = tr_td.msg.float().numpy()
    va_msg = va_td.msg.float().numpy()
    te_msg = te_td.msg.float().numpy()
    mu  = tr_msg.mean(0, keepdims=True)
    std = tr_msg.std(0,  keepdims=True).clip(1e-6)
    tr_msg = torch.FloatTensor((tr_msg - mu) / std)
    va_msg = torch.FloatTensor((va_msg - mu) / std)
    te_msg = torch.FloatTensor((te_msg - mu) / std)

    def to_snaps(src_raw, dst_raw, t_raw, lbl_raw, msg, benign_cls=0):
        src = rmap[src_raw]; dst = rmap[dst_raw]
        t   = t_raw.numpy() if hasattr(t_raw, 'numpy') else t_raw
        lbl = lbl_raw.numpy().astype(np.int64) if hasattr(lbl_raw, 'numpy') else lbl_raw
        uid = np.unique(t // window)
        snaps = []
        for sid in uid:
            m = (t // window) == sid
            if m.sum() == 0: continue
            snaps.append((src[m], dst[m], msg[m], lbl[m]))
        return snaps

    tr_snaps  = to_snaps(tr_src_raw, tr_dst_raw, tr_td.t, tr_td.label, tr_msg)
    va_snaps  = to_snaps(va_src_raw, va_dst_raw, va_td.t, va_td.label, va_msg)
    te_snaps  = to_snaps(te_src_raw, te_dst_raw, te_td.t, te_td.label, te_msg)

    for name, snaps in [("train", tr_snaps), ("val", va_snaps), ("test", te_snaps)]:
        print(f"  {name:5s}: {len(snaps)} snapshots")

    return tr_snaps, va_snaps, te_snaps, N

BENIGN_ATK = {
    "bot_v2": 0, "ton_v2": 0, "unsw_v2": 2,
    "bot_v3": 0, "cic_v3": 0, "ton_v3": 1, "unsw_v3": 2,
}

N_CLASSES_MC = {
    "bot_v2": 5, "ton_v2": 10, "unsw_v2": 10,
    "bot_v3": 5, "cic_v3": 7, "ton_v3": 10, "unsw_v3": 10,
}

CIC_V3_GROUPING = {
    0: 0,
    1: 1,
    2: 2,
    3: 2,
    4: 3,
    5: 3,
    6: 3,
    7: 4,
    8: 4,
    9: 4,
    10: 4,
    11: 5,
    12: 6,
    13: 2,
    14: 5,
}

def _get_attack_labels(ds_key: str, td_split):

    atk = td_split.attack.numpy().astype(np.int64)
    if ds_key == "cic_v3":
        atk = np.array([CIC_V3_GROUPING[int(a)] for a in atk], dtype=np.int64)
    return atk

def load_mc_labels(ds_key: str):

    splits = _raw_splits(ds_key)
    tr_atk = _get_attack_labels(ds_key, splits["train"])
    va_atk = _get_attack_labels(ds_key, splits["val"])
    te_atk = _get_attack_labels(ds_key, splits["test"])
    n_cls  = N_CLASSES_MC[ds_key]
    ben    = BENIGN_ATK[ds_key] if ds_key != "cic_v3" else 0
    return tr_atk, va_atk, te_atk, n_cls, ben

def load_normalized_edge_messages(ds_key: str):

    splits = _raw_splits(ds_key)
    tr_msg = splits["train"].msg.float().numpy()
    va_msg = splits["val"].msg.float().numpy()
    te_msg = splits["test"].msg.float().numpy()
    mu  = tr_msg.mean(0, keepdims=True)
    std = tr_msg.std(0, keepdims=True).clip(1e-6)
    return (
        ((tr_msg - mu) / std).astype(np.float32),
        ((va_msg - mu) / std).astype(np.float32),
        ((te_msg - mu) / std).astype(np.float32),
    )

def load_for_dmgi_ssdcm_mc(ds_key: str, K: int = 4, feature_mode: str = "mean"):

    (X_t, adjs, N, fd,
     tr_src, tr_dst, _,
     va_src, va_dst, _,
     te_src, te_dst, _) = load_for_dmgi_ssdcm(
         ds_key, K, feature_mode=feature_mode, adjacency_mode="all")
    tr_lbl, va_lbl, te_lbl, n_cls, ben = load_mc_labels(ds_key)
    print(f"  [MC] {n_cls} classes  benign_id={ben}")
    return (X_t, adjs, N, fd, n_cls,
            tr_src, tr_dst, tr_lbl,
            va_src, va_dst, va_lbl,
            te_src, te_dst, te_lbl)

def load_for_eresgat_egraphsage_mc(ds_key: str, max_neigh: int = 50):

    edge_feat, adj, adj_lists, _, _, N, device, tr_idx, val_idx, te_idx = \
        load_for_eresgat_egraphsage(ds_key, max_neigh)
    tr_lbl, va_lbl, te_lbl, n_cls, ben = load_mc_labels(ds_key)
    labels = np.concatenate([tr_lbl, va_lbl, te_lbl])
    lbl_t  = torch.tensor(labels, dtype=torch.long, device=device)
    print(f"  [MC] {n_cls} classes  benign_id={ben}")
    return edge_feat, adj, adj_lists, labels, lbl_t, N, device, tr_idx, val_idx, te_idx, n_cls

def load_for_euler_mc(ds_key: str, window: int = 60000):

    splits = _raw_splits(ds_key)
    tr_td = splits["train"]; va_td = splits["val"]; te_td = splits["test"]

    tr_src_raw = tr_td.src.numpy().astype(np.int64)
    tr_dst_raw = tr_td.dst.numpy().astype(np.int64)
    va_src_raw = va_td.src.numpy().astype(np.int64)
    va_dst_raw = va_td.dst.numpy().astype(np.int64)
    te_src_raw = te_td.src.numpy().astype(np.int64)
    te_dst_raw = te_td.dst.numpy().astype(np.int64)

    all_n = np.unique(np.concatenate([tr_src_raw, tr_dst_raw,
                                       va_src_raw, va_dst_raw,
                                       te_src_raw, te_dst_raw]))
    rmap = np.empty(int(all_n.max()) + 1, dtype=np.int64)
    rmap[all_n] = np.arange(len(all_n), dtype=np.int64)
    N = len(all_n)

    tr_msg = tr_td.msg.float().numpy()
    va_msg = va_td.msg.float().numpy()
    te_msg = te_td.msg.float().numpy()
    mu  = tr_msg.mean(0, keepdims=True)
    std = tr_msg.std(0,  keepdims=True).clip(1e-6)
    tr_msg = torch.FloatTensor((tr_msg - mu) / std)
    va_msg = torch.FloatTensor((va_msg - mu) / std)
    te_msg = torch.FloatTensor((te_msg - mu) / std)

    tr_atk = _get_attack_labels(ds_key, tr_td)
    va_atk = _get_attack_labels(ds_key, va_td)
    te_atk = _get_attack_labels(ds_key, te_td)
    n_cls  = N_CLASSES_MC[ds_key]

    tr_bin = tr_td.label.numpy().astype(np.int64)
    va_bin = va_td.label.numpy().astype(np.int64)
    te_bin = te_td.label.numpy().astype(np.int64)

    def to_snaps_mc(src_raw, dst_raw, t_raw, atk, bin_lbl, msg):
        src = rmap[src_raw]; dst = rmap[dst_raw]
        t   = t_raw.numpy() if hasattr(t_raw, "numpy") else t_raw
        uid = np.unique(t // window)
        snaps = []
        for sid in uid:
            m = (t // window) == sid
            if m.sum() == 0: continue
            snaps.append((src[m], dst[m], msg[m], atk[m], bin_lbl[m]))
        return snaps

    tr_snaps = to_snaps_mc(tr_src_raw, tr_dst_raw, tr_td.t, tr_atk, tr_bin, tr_msg)
    va_snaps = to_snaps_mc(va_src_raw, va_dst_raw, va_td.t, va_atk, va_bin, va_msg)
    te_snaps = to_snaps_mc(te_src_raw, te_dst_raw, te_td.t, te_atk, te_bin, te_msg)

    print(f"  [MC] {n_cls} classes")
    for name, snaps in [("train", tr_snaps), ("val", va_snaps), ("test", te_snaps)]:
        print(f"  {name:5s}: {len(snaps)} snapshots")
    return tr_snaps, va_snaps, te_snaps, N, n_cls

def _sp_to_torch(mat):
    mat = mat.tocoo().astype(np.float32)
    idx = torch.LongTensor(np.vstack([mat.row, mat.col]))
    val = torch.FloatTensor(mat.data)
    return torch.sparse.FloatTensor(idx, val, torch.Size(mat.shape))

def _normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1)).flatten()
    dinv = np.power(d, -0.5, where=d > 0, out=np.zeros_like(d, dtype=float))
    D = sp.diags(dinv)
    return (D @ adj @ D).tocsr()
