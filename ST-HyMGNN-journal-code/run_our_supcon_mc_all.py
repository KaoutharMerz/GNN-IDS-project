# -*- coding: utf-8 -*-
"""
run_our_supcon_mc_all.py
=========================
Notre SupCon multiclasse — v2 BOT+TON+UNSW / v3 BOT+CIC+TON+UNSW

Pipeline :
  Phase 1 : pretraining SupCon avec labels BINAIRES (inchangé : g.y > 0)
             → réutilise le checkpoint binaire si présent dans checkpoints_supcon_v3/
  Phase 2 : head linéaire n_cls classes, labels MC = g.y (filtré ≥ 0)
             → pour cic_v3 : applique CIC_V3_GROUPING sur g.y
  Résultats → results/{v2|v3}/{ds}/our_supcon_mc/seed{N}/

Usage:
    python run_our_supcon_mc_all.py --datasets bot_v2 ton_v2 unsw_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                                    --seeds 42 43 47 45 46
    # Sur Narval:
    python run_our_supcon_mc_all.py --data-root /path/to/data
"""
from __future__ import annotations
import argparse, json, os, sys, time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "our_model"))

from ours_model import OursModel, SupConHNM, augment_edge_attr
from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   BENIGN_ATK, N_CLASSES_MC, CIC_V3_GROUPING)
from dids_setup import ADDITIONAL_V2, V3_DATASETS
_ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}

RESULTS_DIR = SCRIPT_DIR / "results"
CKPT_DIR_BIN = SCRIPT_DIR / "checkpoints_supcon_v3"     # checkpoints Phase 1 binaires
CKPT_DIR_MC  = SCRIPT_DIR / "checkpoints_supcon_mc_all"  # checkpoints Phase 1 MC (v2)


# ── Hyperparamètres ───────────────────────────────────────────────────────────

P1_HP = dict(
    hidden=128, pretrain_epochs=60, pretrain_lr=3e-4, pretrain_patience=18,
    temperature=0.2, hard_neg_topk=512, max_supcon_n=3000,
    binary_supcon_mix=0.0,
    confusion_pairs="", confusion_loss_weight=0.0, confusion_margin=0.15,
    confusion_max_per_class=512,
    encoder_finetune_epochs=0, encoder_finetune_lr=1e-4, encoder_finetune_max_edges=3000,
    prototype_refine_epochs=0, prototype_refine_lr=8e-5,
    prototype_temperature=0.2, prototype_max_edges=3000,
    prototype_confusion_weight=0.2, prototype_confusion_margin=0.1,
)
P2_HP = dict(
    head_epochs=100, head_patience=20, head_lr=5e-4, batch=4096,
    class_weight_power=0.5,
    head_layers=1, head_hidden_mult=0.5, head_dropout=0.2,
    label_smoothing=0.0,
    head_loss="ce", focal_gamma=1.5, val_metric="macro",
    calibrate_bias=False, calib_metric="macro_weighted", calib_step=0.5, calib_rounds=4,
    balanced_head_sampler=False,
    head_mode="flat",
    head_use_flow_features=False,
)

RUN_PROFILE = "default"
OUT_METHOD = "our_supcon_mc"
FORCE_PRETRAIN = False
ABLATION = "full"

ABLATION_CHOICES = [
    "full",
    "no_hnm",
    "no_motif_channel",
    "no_flow_channel",
    "no_tham",
    "no_node_memory",
    "no_link_memory",
    "no_motif_memory",
    "no_flow_geometry",
]

PROFILE_PRESETS = {
    "default": {
        "p1": {},
        "p2": {},
    },
    "strong_mc": {
        "p1": {
            "hidden": 192,
            "pretrain_epochs": 90,
            "pretrain_patience": 25,
            "hard_neg_topk": 1024,
            "max_supcon_n": 6000,
            "temperature": 0.18,
        },
        "p2": {
            "head_epochs": 180,
            "head_patience": 35,
            "head_lr": 3e-4,
            "class_weight_power": 0.75,
            "head_layers": 2,
            "head_hidden_mult": 1.0,
            "head_dropout": 0.15,
            "label_smoothing": 0.02,
        },
    },
}


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ── Chargement des snapshots ──────────────────────────────────────────────────

def compact_graph(g):
    if g.edge_index.size(1) == 0: return g
    unique_nodes = g.edge_index.reshape(-1).unique()
    n_new = unique_nodes.size(0)
    if n_new >= g.num_nodes: return g
    mapping = torch.full((g.num_nodes,), -1, dtype=torch.long)
    mapping[unique_nodes] = torch.arange(n_new)
    g2 = g.__copy__()
    g2.edge_index = mapping[g.edge_index]
    g2.num_nodes = n_new
    return g2


def load_snapshots(graph_dir: Path, split: str):
    path = graph_dir / f"{split}_graphs.pt"
    assert path.exists(), f"Manquant: {path}"
    graphs = torch.load(path, weights_only=False, map_location="cpu")
    return [compact_graph(g) for g in graphs]


def limit_graphs_for_smoke(graphs, max_graphs: int | None, seed: int, split: str):
    """Optional local smoke-test limiter; defaults keep the full protocol unchanged."""
    if max_graphs is None or max_graphs <= 0 or len(graphs) <= max_graphs:
        return graphs
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(graphs), size=max_graphs, replace=False))
    print(f"  [smoke] {split}: using {len(idx)}/{len(graphs)} graphs")
    return [graphs[int(i)] for i in idx]


# ── Phase 1 : pretraining SupCon (binaire) ───────────────────────────────────

def multiclass_labels_for_graph(g, ds_key: str, device: str):
    y = g.y.clone().long()
    if ds_key == "cic_v3":
        y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()],
                         dtype=torch.long)
    return y.to(device), (y >= 0).to(device)


def balanced_supcon_indices(labels: torch.Tensor, max_n: int) -> torch.Tensor:
    if labels.numel() <= max_n:
        return torch.arange(labels.numel(), device=labels.device)
    classes = labels.unique(sorted=True)
    per_cls = max(1, max_n // max(int(classes.numel()), 1))
    chunks = []
    for cls in classes:
        idx = (labels == cls).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        take = min(idx.numel(), per_cls)
        chunks.append(idx[torch.randperm(idx.numel(), device=labels.device)[:take]])
    if not chunks:
        return torch.randperm(labels.numel(), device=labels.device)[:max_n]
    out = torch.cat(chunks)
    if out.numel() < max_n:
        keep = torch.ones(labels.numel(), dtype=torch.bool, device=labels.device)
        keep[out] = False
        pool = keep.nonzero(as_tuple=True)[0]
        extra = min(pool.numel(), max_n - out.numel())
        if extra > 0:
            out = torch.cat([out, pool[torch.randperm(pool.numel(), device=labels.device)[:extra]]])
    return out[torch.randperm(out.numel(), device=labels.device)[:max_n]]


def parse_confusion_pairs(spec: str | None, ds_key: str) -> list[tuple[int, int]]:
    if spec is None:
        return []
    spec = str(spec).strip().lower()
    if not spec:
        return []
    if spec == "auto":
        if ds_key in {"ton_v2", "ton_v3"}:
            return [(2, 3), (4, 9), (5, 7)]
        if ds_key in {"bot_v2", "bot_v3"}:
            return [(1, 2), (3, 4)]
        return []

    pairs = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        sep = "-" if "-" in chunk else ":"
        a, b = chunk.split(sep, 1)
        pairs.append((int(a), int(b)))
    return pairs


def confusion_aware_margin_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    labels: torch.Tensor,
    pairs: list[tuple[int, int]],
    margin: float,
    max_per_class: int,
) -> torch.Tensor:
    if not pairs:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0)
    lab = torch.cat([labels, labels], dim=0)
    losses = []
    for a, b in pairs:
        ia = (lab == int(a)).nonzero(as_tuple=True)[0]
        ib = (lab == int(b)).nonzero(as_tuple=True)[0]
        if ia.numel() == 0 or ib.numel() == 0:
            continue
        if ia.numel() > max_per_class:
            ia = ia[torch.randperm(ia.numel(), device=ia.device)[:max_per_class]]
        if ib.numel() > max_per_class:
            ib = ib[torch.randperm(ib.numel(), device=ib.device)[:max_per_class]]
        # z is L2-normalized, so dot product is cosine similarity.
        sim = torch.mm(z[ia], z[ib].T)
        losses.append(torch.relu(sim - float(margin)).pow(2).mean())
    if not losses:
        return z1.new_tensor(0.0)
    return torch.stack(losses).mean()


def _checkpoint_is_compatible(ck: dict, hp: dict, ds_key: str) -> bool:
    meta = ck.get("meta", {})
    if not isinstance(meta, dict):
        return False
    expected = {
        "ds_key": ds_key,
        "profile": RUN_PROFILE,
        "hidden": int(hp["hidden"]),
        "mc_labels": True,
    }
    if not all(meta.get(k) == v for k, v in expected.items()):
        return False
    checks = [
        ("binary_supcon_mix", 0.0),
        ("confusion_loss_weight", 0.0),
        ("confusion_margin", 0.15),
    ]
    for key, default in checks:
        if abs(float(meta.get(key, default)) - float(hp.get(key, default))) >= 1e-9:
            return False
    # If the confusion margin is disabled, the pair list has no effect on the
    # encoder and should not force an expensive Phase-1 retrain.
    if float(meta.get("confusion_loss_weight", 0.0)) == 0.0 and float(hp.get("confusion_loss_weight", 0.0)) == 0.0:
        return True
    return str(meta.get("confusion_pairs", "")) == str(hp.get("confusion_pairs", ""))


def pretrain_supcon(model, train_graphs, device, hp, ckpt_path: Path, ds_key: str):
    supcon_loss = SupConHNM(temperature=hp["temperature"],
                             hard_neg_topk=hp["hard_neg_topk"])
    confusion_pairs = parse_confusion_pairs(hp.get("confusion_pairs", ""), ds_key)
    conf_w = float(hp.get("confusion_loss_weight", 0.0))
    if conf_w > 0 and confusion_pairs:
        print(f"  Confusion-aware SupCon pairs={confusion_pairs} weight={conf_w}", flush=True)
    if ckpt_path.exists() and not FORCE_PRETRAIN:
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        if _checkpoint_is_compatible(ck, hp, ds_key):
            model.load_state_dict(ck["model"])
            print(f"  Phase 1 checkpoint charge ({ckpt_path.name})")
            return model
        print(f"  Phase 1 checkpoint ignore: metadata incompatible/stale ({ckpt_path.name})")
    elif ckpt_path.exists() and FORCE_PRETRAIN:
        print(f"  Phase 1 checkpoint ignore: --force-pretrain ({ckpt_path.name})")


    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["pretrain_lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["pretrain_epochs"], eta_min=1e-5)
    best_loss = float("inf"); patience_cnt = 0

    print(f"  Phase 1 SupCon ({hp['pretrain_epochs']} ep)...")
    for epoch in range(1, hp["pretrain_epochs"] + 1):
        model.train(); total = 0.0; nb = 0
        idx = torch.randperm(len(train_graphs))
        for i in idx:
            g = train_graphs[i.item()].to(device)
            if g.edge_index.size(1) < 4: continue
            try:
                model.reset_memory()
                _, z1 = model(g)
                g2 = g.clone(); g2.edge_attr = augment_edge_attr(g.edge_attr, mask_ratio=0.15)
                model.detach_memory()
                _, z2 = model(g2)
                labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
                if valid_mask.sum() < 4: continue
                z1v = z1[valid_mask]; z2v = z2[valid_mask]; lg = labels_g[valid_mask]
                N = z1v.size(0)
                if N > hp["max_supcon_n"]:
                    perm = balanced_supcon_indices(lg, hp["max_supcon_n"])
                    z1s, z2s, ls = z1v[perm], z2v[perm], lg[perm]
                else:
                    z1s, z2s, ls = z1v, z2v, lg
                loss_mc = supcon_loss(z1s, z2s, ls)
                mix = float(hp.get("binary_supcon_mix", 0.0))
                if mix > 0:
                    ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != "cic_v3" else 0
                    bin_labels = (ls != int(ben_cls)).long()
                    loss_bin = supcon_loss(z1s, z2s, bin_labels)
                    loss = (1.0 - mix) * loss_mc + mix * loss_bin
                else:
                    loss = loss_mc
                if conf_w > 0 and confusion_pairs:
                    loss_conf = confusion_aware_margin_loss(
                        z1s, z2s, ls, confusion_pairs,
                        margin=float(hp.get("confusion_margin", 0.15)),
                        max_per_class=int(hp.get("confusion_max_per_class", 512)),
                    )
                    loss = loss + conf_w * loss_conf
                if torch.isnan(loss): continue
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); total += loss.item(); nb += 1
                model.detach_memory()
            except Exception: model.reset_memory(); continue
        scheduler.step()
        avg = total / max(nb, 1)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  [P1 ep{epoch:3d}] loss={avg:.4f}", flush=True)
        if avg < best_loss:
            best_loss = avg; patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= hp["pretrain_patience"]:
                print(f"  Phase1 EarlyStop ep{epoch}"); break
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "epoch": epoch,
        "hp": dict(hp),
        "meta": {
            "ds_key": ds_key,
            "profile": RUN_PROFILE,
            "hidden": int(hp["hidden"]),
            "mc_labels": True,
            "binary_supcon_mix": float(hp.get("binary_supcon_mix", 0.0)),
            "confusion_pairs": str(hp.get("confusion_pairs", "")),
            "confusion_loss_weight": float(hp.get("confusion_loss_weight", 0.0)),
            "confusion_margin": float(hp.get("confusion_margin", 0.15)),
            "label_source": "multiclass_labels_for_graph",
        },
    }, ckpt_path)
    return model


# ── Extraction embeddings MC ──────────────────────────────────────────────────

def _class_weights_from_graphs(graphs, ds_key: str, n_cls: int, power: float) -> torch.Tensor:
    counts = np.zeros(n_cls, dtype=np.float64)
    for g in graphs:
        y = g.y.clone().long()
        if ds_key == "cic_v3":
            y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()],
                             dtype=torch.long)
        y = y[y >= 0].cpu().numpy()
        if len(y):
            vals, cnt = np.unique(y, return_counts=True)
            for v, c in zip(vals, cnt):
                if 0 <= int(v) < n_cls:
                    counts[int(v)] += float(c)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_cls * counts)
    weights = np.power(weights.astype(np.float32), float(power))
    return torch.tensor(weights, dtype=torch.float32)


def finetune_encoder_mc(model, train_graphs, device, hp, ds_key: str, n_cls: int,
                        class_weight_power: float):
    epochs = int(hp.get("encoder_finetune_epochs", 0))
    if epochs <= 0:
        return model

    hidden = int(hp["hidden"])
    head = nn.Sequential(
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.LayerNorm(hidden),
        nn.Dropout(0.1),
        nn.Linear(hidden, n_cls),
    ).to(device)
    cw = _class_weights_from_graphs(train_graphs, ds_key, n_cls, class_weight_power).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=float(hp.get("encoder_finetune_lr", 1e-4)),
        weight_decay=1e-4,
    )
    max_edges = int(hp.get("encoder_finetune_max_edges", 3000))
    print(f"  Encoder MC finetune ({epochs} ep, max_edges={max_edges})...", flush=True)
    for ep in range(1, epochs + 1):
        model.train(); head.train()
        total = 0.0; nb = 0
        for i in torch.randperm(len(train_graphs)):
            g = train_graphs[i.item()].to(device)
            if g.edge_index.size(1) < 2:
                continue
            try:
                model.reset_memory()
                emb, _ = model(g)
                labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
                if valid_mask.sum() < 2:
                    continue
                X = emb[valid_mask]
                y = labels_g[valid_mask]
                if X.size(0) > max_edges:
                    idx = balanced_supcon_indices(y, max_edges)
                    X, y = X[idx], y[idx]
                loss = criterion(head(X), y)
                if torch.isnan(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                opt.step()
                model.detach_memory()
                total += float(loss.item()); nb += 1
            except Exception:
                model.reset_memory()
                continue
        print(f"  [FT ep{ep:3d}] loss={total / max(nb, 1):.4f}", flush=True)
    return model


def _valid_mc_xy_from_graph(model, g, ds_key: str, device: str):
    emb, _ = model(g)
    labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
    if valid_mask.sum() < 2:
        return None, None
    return emb[valid_mask], labels_g[valid_mask]


def compute_global_prototypes(model, graphs, device, hp, ds_key: str, n_cls: int):
    max_edges = int(hp.get("prototype_max_edges", 3000))
    sums = None
    counts = torch.zeros(n_cls, device=device)
    model.eval(); model.reset_memory()
    with torch.no_grad():
        for g in graphs:
            g = g.to(device)
            if g.edge_index.size(1) < 2:
                continue
            X, y = _valid_mc_xy_from_graph(model, g, ds_key, device)
            if X is None:
                continue
            if X.size(0) > max_edges:
                idx = balanced_supcon_indices(y, max_edges)
                X, y = X[idx], y[idx]
            if sums is None:
                sums = torch.zeros(n_cls, X.size(1), device=device)
            for cls in y.unique(sorted=True):
                c = int(cls.item())
                if 0 <= c < n_cls:
                    m = y == c
                    sums[c] += X[m].sum(0)
                    counts[c] += float(m.sum().item())
            model.detach_memory()
    if sums is None:
        return None, None
    present = counts > 0
    protos = torch.zeros_like(sums)
    protos[present] = sums[present] / counts[present].unsqueeze(1).clamp(min=1.0)
    protos[present] = nn.functional.normalize(protos[present], dim=1)
    return protos.detach(), present.detach()


def prototype_refine_encoder(model, train_graphs, device, hp, ds_key: str, n_cls: int,
                             class_weight_power: float):
    epochs = int(hp.get("prototype_refine_epochs", 0))
    if epochs <= 0:
        return model

    pairs = parse_confusion_pairs(hp.get("confusion_pairs", ""), ds_key)
    temp = float(hp.get("prototype_temperature", 0.2))
    max_edges = int(hp.get("prototype_max_edges", 3000))
    conf_w = float(hp.get("prototype_confusion_weight", 0.2))
    conf_margin = float(hp.get("prototype_confusion_margin", 0.1))
    cw_all = _class_weights_from_graphs(train_graphs, ds_key, n_cls, class_weight_power).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp.get("prototype_refine_lr", 8e-5)), weight_decay=1e-4)

    print(f"  Prototype-aware refine ({epochs} ep, max_edges={max_edges})...", flush=True)
    for ep in range(1, epochs + 1):
        protos, present = compute_global_prototypes(model, train_graphs, device, hp, ds_key, n_cls)
        if protos is None or present.sum() < 2:
            print("  Prototype refine skipped: not enough class prototypes.", flush=True)
            return model
        proto_classes = present.nonzero(as_tuple=True)[0]
        class_to_col = {int(c.item()): j for j, c in enumerate(proto_classes)}
        proto_mat = protos[proto_classes].detach()
        weights = cw_all[proto_classes]

        model.train()
        total = 0.0; nb = 0
        for i in torch.randperm(len(train_graphs)):
            g = train_graphs[i.item()].to(device)
            if g.edge_index.size(1) < 2:
                continue
            try:
                model.reset_memory()
                X, y = _valid_mc_xy_from_graph(model, g, ds_key, device)
                if X is None:
                    continue
                keep = torch.zeros_like(y, dtype=torch.bool)
                for cls in proto_classes:
                    keep |= y == int(cls.item())
                if keep.sum() < 2:
                    continue
                X, y = X[keep], y[keep]
                if X.size(0) > max_edges:
                    idx = balanced_supcon_indices(y, max_edges)
                    X, y = X[idx], y[idx]
                targets = torch.tensor([class_to_col[int(v.item())] for v in y],
                                       dtype=torch.long, device=device)
                logits = torch.mm(nn.functional.normalize(X, dim=1), proto_mat.T) / temp
                loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                if conf_w > 0 and pairs:
                    conf_losses = []
                    Xn = nn.functional.normalize(X, dim=1)
                    for a, b in pairs:
                        if int(a) in class_to_col and int(b) in class_to_col:
                            ma = y == int(a)
                            mb = y == int(b)
                            if ma.any():
                                sim_ab = Xn[ma] @ protos[int(b)].detach()
                                conf_losses.append(torch.relu(sim_ab - conf_margin).pow(2).mean())
                            if mb.any():
                                sim_ba = Xn[mb] @ protos[int(a)].detach()
                                conf_losses.append(torch.relu(sim_ba - conf_margin).pow(2).mean())
                    if conf_losses:
                        loss = loss + conf_w * torch.stack(conf_losses).mean()
                if torch.isnan(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                model.detach_memory()
                total += float(loss.item()); nb += 1
            except Exception:
                model.reset_memory()
                continue
        print(f"  [Proto ep{ep:3d}] loss={total / max(nb, 1):.4f}", flush=True)
    return model


def extract_embeddings_mc(model, graphs, device, ds_key, include_flow_features: bool = False):
    embs, ys = [], []
    model.eval(); model.reset_memory()
    with torch.no_grad():
        for g in graphs:
            if g.edge_index.size(1) < 2: continue
            g_dev = g.to(device)
            emb, _ = model(g_dev)
            if include_flow_features:
                emb = torch.cat([emb, g_dev.edge_attr.float()], dim=1)
            y = g.y.clone()
            # Applique CIC_V3_GROUPING si nécessaire
            if ds_key == "cic_v3":
                y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()],
                                  dtype=torch.long)
            embs.append(emb.cpu()); ys.append(y.cpu())
            model.detach_memory()
    if not embs:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.cat(embs), torch.cat(ys)


# ── Phase 2 : head linéaire MC ────────────────────────────────────────────────

def train_head_mc(X_tr, y_tr, X_va, y_va, n_cls, device, hp):
    in_dim = X_tr.shape[1]
    hidden_dim = max(n_cls * 8, int(in_dim * float(hp.get("head_hidden_mult", 0.5))))
    n_layers = max(1, int(hp.get("head_layers", 1)))
    dropout = float(hp.get("head_dropout", 0.2))
    layers = []
    prev_dim = in_dim
    for _ in range(n_layers):
        layers.extend([
            nn.Linear(prev_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        ])
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, n_cls))
    head = nn.Sequential(*layers).to(device)
    from sklearn.utils.class_weight import compute_class_weight
    y_np = y_tr.numpy()
    present_classes = np.unique(y_np)
    _w = np.ones(n_cls, dtype=np.float32)
    if len(present_classes) > 0:
        present_w = compute_class_weight("balanced", classes=present_classes, y=y_np)
        _w[present_classes.astype(int)] = present_w.astype(np.float32)
    _w = np.power(_w.astype(np.float32), float(hp.get("class_weight_power", 1.0)))
    cw = torch.FloatTensor(_w.astype(np.float32)).to(device)
    label_smoothing = float(hp.get("label_smoothing", 0.0))
    head_loss = str(hp.get("head_loss", "ce")).lower()
    focal_gamma = float(hp.get("focal_gamma", 1.5))
    if head_loss not in {"ce", "focal"}:
        raise ValueError(f"Unsupported head_loss={head_loss!r}; expected 'ce' or 'focal'.")

    def criterion(logits, targets):
        ce = nn.functional.cross_entropy(
            logits,
            targets,
            weight=cw,
            label_smoothing=label_smoothing,
            reduction="none" if head_loss == "focal" else "mean",
        )
        if head_loss == "ce":
            return ce
        pt = torch.exp(-ce.detach()).clamp(min=1e-6, max=1.0)
        return (((1.0 - pt) ** focal_gamma) * ce).mean()
    opt = torch.optim.Adam(head.parameters(), lr=hp["head_lr"], weight_decay=1e-4)
    train_ds = torch.utils.data.TensorDataset(X_tr, y_tr)
    if bool(hp.get("balanced_head_sampler", False)):
        counts = torch.bincount(y_tr.long(), minlength=n_cls).float().clamp(min=1.0)
        sample_weights = (1.0 / counts)[y_tr.long()]
        sampler = WeightedRandomSampler(
            weights=sample_weights.double(),
            num_samples=len(sample_weights),
            replacement=True,
        )
        loader = DataLoader(train_ds, batch_size=hp["batch"], sampler=sampler)
    else:
        loader = DataLoader(train_ds, batch_size=hp["batch"], shuffle=True)
    best_vf1 = 0.0; best_sd = None; patience_h = 0
    history = []
    for ep in range(1, hp["head_epochs"] + 1):
        head.train()
        total = 0.0
        nb = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(head(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.item()); nb += 1
        head.eval()
        with torch.no_grad():
            vp = head(X_va.to(device)).argmax(1).cpu()
        val_macro = f1_score(y_va.numpy(), vp.numpy(), average="macro", zero_division=0)
        val_weighted = f1_score(y_va.numpy(), vp.numpy(), average="weighted", zero_division=0)
        val_metric = str(hp.get("val_metric", "macro")).lower()
        if val_metric == "macro_weighted":
            val_score = 0.7 * val_macro + 0.3 * val_weighted
        elif val_metric == "weighted":
            val_score = val_weighted
        else:
            val_score = val_macro
        history.append({
            "epoch": ep,
            "loss": total / max(nb, 1),
            "val_macro_f1": float(val_macro),
            "val_weighted_f1": float(val_weighted),
            "val_score": float(val_score),
        })
        if val_score > best_vf1:
            best_vf1 = val_score; best_sd = deepcopy(head.state_dict()); patience_h = 0
        else:
            patience_h += 1
        if patience_h >= hp["head_patience"]:
            print(f"  Head EarlyStop ep={ep}  best_score={best_vf1:.4f}"); break
    if best_sd: head.load_state_dict(best_sd)
    return head, best_vf1, history


def _map_attack_labels(y: torch.Tensor, attack_classes: list[int]) -> torch.Tensor:
    out = torch.empty_like(y, dtype=torch.long)
    for j, cls in enumerate(attack_classes):
        out[y == int(cls)] = int(j)
    return out


def train_hierarchical_head_mc(X_tr, y_tr, X_va, y_va, n_cls, benign_cls, device, hp):
    attack_classes = [c for c in range(n_cls) if c != int(benign_cls)]
    yb_tr = (y_tr != int(benign_cls)).long()
    yb_va = (y_va != int(benign_cls)).long()
    print("  Head mode: hierarchical binary->attack", flush=True)
    bin_head, bin_score, bin_hist = train_head_mc(X_tr, yb_tr, X_va, yb_va, 2, device, hp)

    tr_att = y_tr != int(benign_cls)
    va_att = y_va != int(benign_cls)
    if tr_att.sum() == 0 or va_att.sum() == 0:
        raise RuntimeError("Hierarchical MC head needs attack samples in train and validation.")
    ya_tr = _map_attack_labels(y_tr[tr_att], attack_classes)
    ya_va = _map_attack_labels(y_va[va_att], attack_classes)
    att_head, att_score, att_hist = train_head_mc(
        X_tr[tr_att], ya_tr, X_va[va_att], ya_va, len(attack_classes), device, hp
    )
    history = []
    for h in bin_hist:
        hh = dict(h); hh["stage"] = "binary"; history.append(hh)
    for h in att_hist:
        hh = dict(h); hh["stage"] = "attack"; history.append(hh)
    return {
        "binary": bin_head,
        "attack": att_head,
        "attack_classes": attack_classes,
    }, float((bin_score + att_score) / 2.0), history


def predict_hierarchical_head(bundle, X, n_cls, benign_cls, device):
    with torch.no_grad():
        bin_logits = bundle["binary"](X.to(device)).cpu()
        att_logits = bundle["attack"](X.to(device)).cpu()
    bin_prob = torch.softmax(bin_logits, dim=1)
    att_prob = torch.softmax(att_logits, dim=1)
    proba = torch.zeros((X.shape[0], n_cls), dtype=torch.float32)
    proba[:, int(benign_cls)] = bin_prob[:, 0]
    for j, cls in enumerate(bundle["attack_classes"]):
        proba[:, int(cls)] = bin_prob[:, 1] * att_prob[:, j]
    logits = torch.log(proba.clamp(min=1e-12))
    pred = proba.argmax(1).numpy()
    return logits, proba.numpy(), pred


def _mc_selection_score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    metric = str(metric).lower()
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if metric == "weighted":
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric == "macro_weighted":
        weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        return float(0.7 * macro + 0.3 * weighted)
    return float(macro)


def fit_validation_logit_bias(logits: torch.Tensor, labels: torch.Tensor, n_cls: int, hp: dict):
    """Learn a per-class bias on validation only; disabled unless requested."""
    if not bool(hp.get("calibrate_bias", False)):
        return torch.zeros(n_cls, dtype=logits.dtype), 0.0

    y_np = labels.cpu().numpy()
    z = logits.detach().cpu()
    bias = torch.zeros(n_cls, dtype=z.dtype)
    metric = hp.get("calib_metric", "macro_weighted")
    best = _mc_selection_score(y_np, (z + bias).argmax(1).numpy(), metric)
    step0 = float(hp.get("calib_step", 0.5))
    rounds = int(hp.get("calib_rounds", 4))

    for r in range(max(1, rounds)):
        step = step0 / (2 ** r)
        improved = True
        while improved:
            improved = False
            for c in range(n_cls):
                for delta in (step, -step):
                    cand = bias.clone()
                    cand[c] += float(delta)
                    score = _mc_selection_score(y_np, (z + cand).argmax(1).numpy(), metric)
                    if score > best + 1e-6:
                        bias, best, improved = cand, score, True
    print(f"  Validation logit calibration: score={best:.4f} bias={bias.numpy().round(3).tolist()}")
    return bias, best


# ── Runner principal ──────────────────────────────────────────────────────────

def run_one(ds_key: str, nice_name: str, seed: int, device: str,
            train_graphs, val_graphs, test_graphs):
    print(f"\n{'='*60}")
    print(f"  SupCon MC — {nice_name}  (seed={seed})")
    print(f"{'='*60}")
    set_seed(seed)

    n_cls   = N_CLASSES_MC[ds_key]
    ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != "cic_v3" else 0
    hidden  = P1_HP["hidden"]

    edge_dim = train_graphs[0].edge_attr.shape[1]
    model_ablation = "full" if ABLATION == "no_hnm" else ABLATION
    model = OursModel(msg_dim=edge_dim, hidden=hidden, mode="ssl", ablation=model_ablation).to(device)

    # Checkpoint Phase 1 : priorité au binaire v3 si existe
    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    if ABLATION == "full" and OUT_METHOD in {"our_supcon_mc", "our_supcon_mc_strong"}:
        ckpt_root = CKPT_DIR_MC / RUN_PROFILE / ds_key
    else:
        ckpt_root = CKPT_DIR_MC / RUN_PROFILE / OUT_METHOD / ds_key
    ckpt_mc  = ckpt_root / f"seed{seed}_h{hidden}_mc_labels.pt"

    # Essaie ckpt binaire (peut être incompatible si different hidden) → fallback MC
    model = pretrain_supcon(model, train_graphs, device, P1_HP, ckpt_mc, ds_key)
    model = finetune_encoder_mc(
        model, train_graphs, device, P1_HP, ds_key, n_cls,
        float(P2_HP.get("class_weight_power", 0.5)),
    )
    model = prototype_refine_encoder(
        model, train_graphs, device, P1_HP, ds_key, n_cls,
        float(P2_HP.get("class_weight_power", 0.5)),
    )

    print("  Extraction embeddings MC...")
    use_flow_features = bool(P2_HP.get("head_use_flow_features", False))
    if use_flow_features:
        print("  Head input: [ST-HyMGNN embedding || flow features]", flush=True)
    X_tr, y_tr_full = extract_embeddings_mc(model, train_graphs, device, ds_key, use_flow_features)
    X_va, y_va_full = extract_embeddings_mc(model, val_graphs,   device, ds_key, use_flow_features)
    X_te, y_te_full = extract_embeddings_mc(model, test_graphs,  device, ds_key, use_flow_features)

    # Filtrage : garder uniquement les edges avec labels valides (≥ 0)
    tr_m = y_tr_full >= 0; X_tr, y_tr = X_tr[tr_m], y_tr_full[tr_m]
    va_m = y_va_full >= 0; X_va, y_va = X_va[va_m], y_va_full[va_m]
    te_m = y_te_full >= 0; X_te, y_te = X_te[te_m], y_te_full[te_m]
    print(f"  Train={X_tr.shape}  Val={X_va.shape}  Test={X_te.shape}  n_cls={n_cls}")

    if str(P2_HP.get("head_mode", "flat")).lower() == "hierarchical":
        head, best_vf1, head_history = train_hierarchical_head_mc(
            X_tr, y_tr, X_va, y_va, n_cls, ben_cls, device, P2_HP
        )
        calib_score = 0.0
        calib_bias = torch.zeros(n_cls)
        te_logits, te_proba, te_pred = predict_hierarchical_head(
            head, X_te, n_cls, ben_cls, device
        )
    else:
        head, best_vf1, head_history = train_head_mc(X_tr, y_tr, X_va, y_va, n_cls, device, P2_HP)
        head.eval()
        with torch.no_grad():
            va_logits = head(X_va.to(device)).cpu()
            calib_bias, calib_score = fit_validation_logit_bias(va_logits, y_va, n_cls, P2_HP)
            te_logits = head(X_te.to(device)).cpu() + calib_bias
            te_proba  = torch.softmax(te_logits, dim=1).numpy()
            te_pred   = te_logits.argmax(1).numpy()
    y_np = y_te.numpy()

    metrics = compute_mc_metrics_full(y_np, te_pred, te_proba, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": OUT_METHOD,
                    "ablation": ABLATION,
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "best_val_macro_f1": float(best_vf1),
                    "calib_val_score": float(calib_score),
                    "calibration_bias": calib_bias.numpy().astype(float).tolist(),
                    "profile": RUN_PROFILE,
                    "hp": {**P1_HP, **P2_HP}})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    out_dir = RESULTS_DIR / grp / ds_short / OUT_METHOD / f"seed{seed}"
    save_all_artifacts(
        out_dir=out_dir, seed=seed, method=OUT_METHOD, dataset=nice_name,
        y_pred=te_pred, y_true=y_np, y_score=te_proba, embeddings=X_te.numpy(),
        logits=te_logits.numpy(), metrics_dict=metrics,
        extra_meta={"n_classes": n_cls, "benign_cls": ben_cls},
        history=head_history, class_names=None, benign_cls=ben_cls,
    )
    if isinstance(head, dict):
        ck_head = {
            "binary": head["binary"].state_dict(),
            "attack": head["attack"].state_dict(),
            "attack_classes": head["attack_classes"],
        }
    else:
        ck_head = head.state_dict()
    torch.save({"head": ck_head, "seed": seed, "head_mode": P2_HP.get("head_mode", "flat")},
               str(out_dir / "checkpoint.pt"))
    return metrics


def main():
    global RUN_PROFILE, OUT_METHOD, FORCE_PRETRAIN, ABLATION
    pa = argparse.ArgumentParser()
    pa.add_argument("--datasets", nargs="+",
                    default=["bot_v2", "ton_v2", "unsw_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                    choices=list(REGISTRY))
    pa.add_argument("--seeds",     nargs="+", type=int, default=[42, 43, 47, 45, 46])
    pa.add_argument("--device",    default=None)
    pa.add_argument("--data-root", default=None)
    pa.add_argument("--profile", choices=sorted(PROFILE_PRESETS), default="default",
                    help="Capacity preset. strong_mc uses a wider encoder and deeper MC head.")
    pa.add_argument("--out-method", default=None,
                    help="Results subfolder/model name. Defaults to our_supcon_mc or our_supcon_mc_strong.")
    pa.add_argument("--ablation", choices=ABLATION_CHOICES, default="full")
    pa.add_argument("--force-pretrain", action="store_true",
                    help="Ignore existing SupCon phase-1 checkpoints and retrain them.")
    pa.add_argument("--hidden", type=int, default=None)
    pa.add_argument("--pretrain-epochs", type=int, default=None)
    pa.add_argument("--pretrain-patience", type=int, default=None)
    pa.add_argument("--max-supcon-n", type=int, default=None)
    pa.add_argument("--hard-neg-topk", type=int, default=None)
    pa.add_argument("--temperature", type=float, default=None)
    pa.add_argument("--binary-supcon-mix", type=float, default=None,
                    help="Mix MC SupCon with binary Benign/Attack SupCon during phase 1.")
    pa.add_argument("--confusion-pairs", default=None,
                    help="Confused class pairs for SupCon margin loss, e.g. '2-3,4-9' or 'auto'.")
    pa.add_argument("--confusion-loss-weight", type=float, default=None,
                    help="Weight of confusion-aware pair margin loss during SupCon.")
    pa.add_argument("--confusion-margin", type=float, default=None,
                    help="Max allowed cosine similarity for configured confused class pairs.")
    pa.add_argument("--confusion-max-per-class", type=int, default=None,
                    help="Max samples per class used by confusion-aware pair loss.")
    pa.add_argument("--encoder-finetune-epochs", type=int, default=None,
                    help="Supervised MC fine-tuning epochs for the encoder after SupCon.")
    pa.add_argument("--encoder-finetune-lr", type=float, default=None,
                    help="Learning rate for supervised MC encoder fine-tuning.")
    pa.add_argument("--encoder-finetune-max-edges", type=int, default=None,
                    help="Max balanced edges per snapshot during supervised encoder fine-tuning.")
    pa.add_argument("--prototype-refine-epochs", type=int, default=None,
                    help="Prototype-aware encoder refinement epochs after SupCon.")
    pa.add_argument("--prototype-refine-lr", type=float, default=None,
                    help="Learning rate for prototype-aware encoder refinement.")
    pa.add_argument("--prototype-temperature", type=float, default=None,
                    help="Temperature for prototype classification logits.")
    pa.add_argument("--prototype-max-edges", type=int, default=None,
                    help="Max balanced edges per snapshot for prototype computation/refinement.")
    pa.add_argument("--prototype-confusion-weight", type=float, default=None,
                    help="Weight for pushing embeddings away from confused-class prototypes.")
    pa.add_argument("--prototype-confusion-margin", type=float, default=None,
                    help="Cosine margin for confused-class prototype repulsion.")
    pa.add_argument("--head-epochs", type=int, default=None)
    pa.add_argument("--head-patience", type=int, default=None)
    pa.add_argument("--head-lr", type=float, default=None)
    pa.add_argument("--head-layers", type=int, default=None)
    pa.add_argument("--head-hidden-mult", type=float, default=None)
    pa.add_argument("--head-dropout", type=float, default=None)
    pa.add_argument("--head-mode", choices=["flat", "hierarchical"], default=None,
                    help="MC inference head: flat softmax or hierarchical Benign/Attack -> attack class.")
    pa.add_argument("--head-use-flow-features", action="store_true",
                    help="Use [learned embedding || normalized flow features] as MC head input.")
    pa.add_argument("--label-smoothing", type=float, default=None)
    pa.add_argument("--head-loss", choices=["ce", "focal"], default=None,
                    help="MC head loss. Default CE preserves the existing protocol.")
    pa.add_argument("--focal-gamma", type=float, default=None,
                    help="Focal-loss gamma when --head-loss focal is used.")
    pa.add_argument("--val-metric", choices=["macro", "macro_weighted", "weighted"], default=None,
                    help="Validation score used for early stopping/head selection.")
    pa.add_argument("--calibrate-bias", action="store_true",
                    help="Learn a per-class logit bias on validation before test inference.")
    pa.add_argument("--calib-metric", choices=["macro", "macro_weighted", "weighted"], default=None,
                    help="Validation metric optimized by --calibrate-bias.")
    pa.add_argument("--calib-step", type=float, default=None,
                    help="Initial coordinate-search step for validation logit calibration.")
    pa.add_argument("--calib-rounds", type=int, default=None,
                    help="Number of step-halving rounds for validation logit calibration.")
    pa.add_argument("--balanced-head-sampler", action="store_true",
                    help="Use a class-balanced sampler for MC head mini-batches.")
    pa.add_argument("--class-weight-power", type=float, default=None,
                    help="Power applied to balanced class weights in the MC head; 0.5=sqrt-balanced.")
    pa.add_argument("--max-train-graphs", type=int, default=None,
                    help="Local smoke only: randomly cap train snapshots; default uses all graphs.")
    pa.add_argument("--max-val-graphs", type=int, default=None,
                    help="Local smoke only: randomly cap val snapshots; default uses all graphs.")
    pa.add_argument("--max-test-graphs", type=int, default=None,
                    help="Local smoke only: randomly cap test snapshots; default uses all graphs.")
    args = pa.parse_args()

    RUN_PROFILE = args.profile
    FORCE_PRETRAIN = bool(args.force_pretrain)
    preset = PROFILE_PRESETS[args.profile]
    P1_HP.update(preset.get("p1", {}))
    P2_HP.update(preset.get("p2", {}))

    override_map = [
        ("hidden", P1_HP, "hidden"),
        ("pretrain_epochs", P1_HP, "pretrain_epochs"),
        ("pretrain_patience", P1_HP, "pretrain_patience"),
        ("max_supcon_n", P1_HP, "max_supcon_n"),
        ("hard_neg_topk", P1_HP, "hard_neg_topk"),
        ("temperature", P1_HP, "temperature"),
        ("binary_supcon_mix", P1_HP, "binary_supcon_mix"),
        ("confusion_pairs", P1_HP, "confusion_pairs"),
        ("confusion_loss_weight", P1_HP, "confusion_loss_weight"),
        ("confusion_margin", P1_HP, "confusion_margin"),
        ("confusion_max_per_class", P1_HP, "confusion_max_per_class"),
        ("encoder_finetune_epochs", P1_HP, "encoder_finetune_epochs"),
        ("encoder_finetune_lr", P1_HP, "encoder_finetune_lr"),
        ("encoder_finetune_max_edges", P1_HP, "encoder_finetune_max_edges"),
        ("prototype_refine_epochs", P1_HP, "prototype_refine_epochs"),
        ("prototype_refine_lr", P1_HP, "prototype_refine_lr"),
        ("prototype_temperature", P1_HP, "prototype_temperature"),
        ("prototype_max_edges", P1_HP, "prototype_max_edges"),
        ("prototype_confusion_weight", P1_HP, "prototype_confusion_weight"),
        ("prototype_confusion_margin", P1_HP, "prototype_confusion_margin"),
        ("head_epochs", P2_HP, "head_epochs"),
        ("head_patience", P2_HP, "head_patience"),
        ("head_lr", P2_HP, "head_lr"),
        ("head_layers", P2_HP, "head_layers"),
        ("head_hidden_mult", P2_HP, "head_hidden_mult"),
        ("head_dropout", P2_HP, "head_dropout"),
        ("head_mode", P2_HP, "head_mode"),
        ("label_smoothing", P2_HP, "label_smoothing"),
        ("head_loss", P2_HP, "head_loss"),
        ("focal_gamma", P2_HP, "focal_gamma"),
        ("val_metric", P2_HP, "val_metric"),
        ("calib_metric", P2_HP, "calib_metric"),
        ("calib_step", P2_HP, "calib_step"),
        ("calib_rounds", P2_HP, "calib_rounds"),
    ]
    for arg_name, hp, hp_key in override_map:
        value = getattr(args, arg_name)
        if value is not None:
            hp[hp_key] = value
    P2_HP["calibrate_bias"] = bool(args.calibrate_bias)
    P2_HP["balanced_head_sampler"] = bool(args.balanced_head_sampler)
    P2_HP["head_use_flow_features"] = bool(args.head_use_flow_features)
    if args.class_weight_power is not None:
        P2_HP["class_weight_power"] = float(args.class_weight_power)
    OUT_METHOD = args.out_method or ("our_supcon_mc_strong" if args.profile == "strong_mc" else "our_supcon_mc")
    ABLATION = args.ablation
    if ABLATION == "no_hnm":
        P1_HP["hard_neg_topk"] = 0
    print(f"[profile] {RUN_PROFILE} -> {OUT_METHOD}")
    print(f"[ablation] {ABLATION}")
    print(f"[P1] {P1_HP}")
    print(f"[P2] {P2_HP}")

    if args.data_root:
        override_registry_root(args.data_root)
        _dr = Path(args.data_root)
        ADDITIONAL_V2["bot_v2"]["our_graphs"] = _dr / "v2" / "BoT_IoT"      / "graphs_v2_701515"
        ADDITIONAL_V2["ton_v2"]["our_graphs"] = _dr / "v2" / "ToN_IoT"      / "graphs_v2_701515"
        ADDITIONAL_V2["unsw_v2"]["our_graphs"] = _dr / "v2" / "UNSW"        / "graphs_v2_701515"
        V3_DATASETS["bot_v3"]["our_graphs"]   = _dr / "v3" / "NF_BoT_IoT"   / "graphs_v3_unified"
        V3_DATASETS["cic_v3"]["our_graphs"]   = _dr / "v3" / "NF_CICIDS2018"/ "graphs_v3_unified"
        V3_DATASETS["ton_v3"]["our_graphs"]   = _dr / "v3" / "NF_ToN_IoT"   / "graphs_v3_unified"
        V3_DATASETS["unsw_v3"]["our_graphs"]  = _dr / "v3" / "NF_UNSW"      / "graphs_v3_unified"
        print(f"[data-root] {args.data_root}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    had_errors = False

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        graph_dir = Path(_ALL_DS[ds_key]["our_graphs"])
        print(f"\n{'#'*65}\n  {nice_name} [SupCon MC]\n{'#'*65}")
        print(f"  Chargement depuis {graph_dir} ...", flush=True)
        try:
            tr_g = load_snapshots(graph_dir, "train")
            va_g = load_snapshots(graph_dir, "val")
            te_g = load_snapshots(graph_dir, "test")
            tr_g = limit_graphs_for_smoke(tr_g, args.max_train_graphs, 1000 + len(ds_key), "train")
            va_g = limit_graphs_for_smoke(va_g, args.max_val_graphs, 2000 + len(ds_key), "val")
            te_g = limit_graphs_for_smoke(te_g, args.max_test_graphs, 3000 + len(ds_key), "test")
            print(f"  Train={len(tr_g)} Val={len(va_g)} Test={len(te_g)}")
        except Exception as e:
            print(f"  SKIP {ds_key}: {e}")
            had_errors = True
            continue
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, device, tr_g, va_g, te_g)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  ERROR {ds_key} seed={seed}: {e}")
                had_errors = True
        import gc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    if had_errors:
        raise SystemExit("SupCon MC finished with at least one failed dataset/seed; see the log above.")


if __name__ == "__main__":
    main()
