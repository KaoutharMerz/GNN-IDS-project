# -*- coding: utf-8 -*-
"""
run_ssdcm_mc_all.py
==================
SSDCM multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Phase 1 : SSDCM contrastif (inchange).
Phase 2 : EdgeClassifier(hid*2, n_cls) avec labels td.attack.
cic_v3 : 15 classes brutes → 7 groupes (CIC_V3_GROUPING).

Usage:
    python run_ssdcm_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                              --seeds 42 43 47 45 46
    # Sur Narval:
    python run_ssdcm_mc_all.py --data-root /path/to/data
                              --ssdcm-path /path/to/external/SSDCM-master
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
from copy import deepcopy
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(__file__))
from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   load_for_dmgi_ssdcm_mc, load_normalized_edge_messages,
                                   BENIGN_ATK, N_CLASSES_MC)

SCRIPT_DIR  = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"

SSDCM_HP = dict(hid=64, K=4, lr=1e-3, reg=1e-4, drop=0.0, act="prelu",
               epochs=200, patience=20,
               clf_lr=5e-4, clf_epochs=100, clf_patience=15, batch=4096)


def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


class EdgeClassifier(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        hidden = max(64, in_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_cls))

    def forward(self, z):
        return self.net(z)


def build_edge_features(Z, src, dst, edge_op, msg=None):
    z_src = Z[src]
    z_dst = Z[dst]
    if edge_op == "pair_ops":
        parts = [z_src, z_dst, torch.abs(z_src - z_dst), z_src * z_dst]
    else:
        parts = [z_src, z_dst]
    if msg is not None:
        parts.append(msg)
    return torch.cat(parts, dim=-1)


def make_class_weights(labels, n_cls, power=1.0, device="cpu"):
    weights = compute_class_weight("balanced", classes=np.arange(n_cls), y=labels)
    weights = np.asarray(weights, dtype=np.float32)
    if power != 1.0:
        weights = np.power(weights, power).astype(np.float32)
        weights = weights / max(weights.mean(), 1e-12)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def balanced_batch_indices(labels, batch_size, steps, device):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    pools = {int(c): np.flatnonzero(labels == c) for c in classes}
    per_class = max(1, batch_size // max(len(classes), 1))
    for _ in range(steps):
        chunks = []
        for c in classes:
            pool = pools[int(c)]
            replace = len(pool) < per_class
            chunks.append(np.random.choice(pool, size=per_class, replace=replace))
        idx = np.concatenate(chunks)
        if idx.size < batch_size:
            extra = np.random.choice(np.arange(len(labels)), size=batch_size - idx.size, replace=True)
            idx = np.concatenate([idx, extra])
        np.random.shuffle(idx)
        yield torch.as_tensor(idx[:batch_size], dtype=torch.long, device=device)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.softmax(logits, dim=-1).gather(1, target.view(-1, 1)).squeeze(1).clamp_min(1e-8)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def run_one(ds_key, nice_name, seed, device, n_cls, head_input, edge_op, node_feature_mode,
            clf_loss_name, focal_gamma, class_weight_power, balanced_batches,
            X_t, adjs, N, fd,
            tr_src, tr_dst, tr_lbl,
            va_src, va_dst, va_lbl,
            te_src, te_dst, te_lbl,
            tr_msg, va_msg, te_msg,
            GCN, Discriminator, AvgReadout):
    print(f"\n{'='*60}")
    print(f"  SSDCM MC — {nice_name}  (seed={seed})  n_cls={n_cls}")
    print(f"{'='*60}")
    set_seed(seed)

    K   = SSDCM_HP["K"]; hid = SSDCM_HP["hid"]
    dev = torch.device(device)
    X_dev  = X_t.to(dev)
    adjs_d = [a.to(dev) for a in adjs]
    ben_cls = BENIGN_ATK[ds_key] if ds_key != "cic_v3" else 0

    class SSDCMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.nb_graphs = K
            self.reg_coef  = SSDCM_HP["reg"]
            self.gcn     = nn.ModuleList([GCN(fd, hid, SSDCM_HP["act"], SSDCM_HP["drop"])
                                          for _ in range(K)])
            self.readout = AvgReadout()
            self.disc    = Discriminator(hid)
            self.act     = nn.Sigmoid()
            self.H       = nn.Parameter(torch.FloatTensor(1, N, hid))
            nn.init.xavier_normal_(self.H)
            self.b_xent  = nn.BCEWithLogitsLoss()

        def forward(self, feature, adj_mats, shuf, sparse=True):
            n = feature.shape[1]; d = feature.device
            lbl = torch.cat([torch.ones(1, n, device=d),
                              torch.zeros(1, n, device=d)], dim=1)
            h_1_all = []; h_2_all = []
            xent = torch.zeros(1, device=d)
            for i in range(self.nb_graphs):
                h_1 = self.gcn[i](feature, adj_mats[i], sparse)
                h_2 = self.gcn[i](shuf,    adj_mats[i], sparse)
                c   = self.act(self.readout(h_1))
                if c.dim() == h_1.dim() - 1:
                    c = c.unsqueeze(1).expand(-1, h_1.size(1), -1)
                elif c.dim() == 1 and h_1.dim() == 3:
                    c = c.view(1, 1, -1).expand(h_1.size(0), h_1.size(1), -1)
                xent += self.b_xent(self.disc(c, h_1, h_2), lbl)
                h_1_all.append(h_1); h_2_all.append(h_2)
            h_1_mean = torch.mean(torch.cat(h_1_all, 0), 0, keepdim=True)
            h_2_mean = torch.mean(torch.cat(h_2_all, 0), 0, keepdim=True)
            reg = ((self.H - h_1_mean) ** 2).sum() - ((self.H - h_2_mean) ** 2).sum()
            return xent + self.reg_coef * reg

    model = SSDCMModel().to(dev)
    opt   = Adam(model.parameters(), lr=SSDCM_HP["lr"])
    best_loss = float("inf"); best_state = None; no_imp = 0

    print(f"  Phase 1: SSDCM contrastif ({SSDCM_HP['epochs']} ep)...")
    for ep in range(1, SSDCM_HP["epochs"] + 1):
        model.train(); opt.zero_grad()
        perm = np.random.permutation(N)
        shuf = X_dev[:, perm, :]
        loss = model(X_dev, adjs_d, shuf, sparse=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        l_val = loss.item()
        if l_val < best_loss:
            best_loss = l_val; best_state = deepcopy(model.state_dict()); no_imp = 0
        else:
            no_imp += 1
        if no_imp >= SSDCM_HP["patience"]: break
        if ep % 20 == 0 or ep == 1:
            print(f"  [p1 ep{ep:3d}] loss={l_val:.4f}", flush=True)

    model.load_state_dict(best_state or deepcopy(model.state_dict()))
    model.eval()
    with torch.no_grad():
        Z = model.H.squeeze(0).detach()

    print(f"\n  Phase 2: EdgeClassifier MC ({n_cls} classes)...")
    cw = make_class_weights(tr_lbl, n_cls, power=class_weight_power, device=dev)

    # Paper-strict node-level adaptation: SSDCM learns node embeddings, then the
    # downstream edge classifier uses only endpoint embeddings. The optional
    # node_flow mode is kept for sensitivity checks, not for the main table.
    use_flow_features = head_input == "node_flow"
    msg_dim  = int(tr_msg.shape[1]) if use_flow_features else 0
    base_dim = hid * (4 if edge_op == "pair_ops" else 2)
    clf      = EdgeClassifier(base_dim + msg_dim, n_cls).to(dev)
    clf_opt  = Adam(clf.parameters(), lr=SSDCM_HP["clf_lr"], weight_decay=1e-4)
    if clf_loss_name == "focal":
        clf_loss = FocalLoss(weight=cw, gamma=focal_gamma)
    else:
        clf_loss = nn.CrossEntropyLoss(weight=cw)

    tr_src_t = torch.LongTensor(tr_src).to(dev)
    tr_dst_t = torch.LongTensor(tr_dst).to(dev)
    tr_lbl_t = torch.LongTensor(tr_lbl).to(dev)
    tr_msg_t = torch.FloatTensor(tr_msg).to(dev)
    va_src_t = torch.LongTensor(va_src).to(dev)
    va_dst_t = torch.LongTensor(va_dst).to(dev)
    va_msg_t = torch.FloatTensor(va_msg).to(dev)

    best_vf1 = -1.0; best_clf_sd = None; clf_history = []; no_imp_clf = 0

    for ep in range(1, SSDCM_HP["clf_epochs"] + 1):
        clf.train(); ep_loss = 0.0; n_b = 0
        if balanced_batches:
            steps = int(np.ceil(len(tr_src) / SSDCM_HP["batch"]))
            batch_iter = balanced_batch_indices(tr_lbl, SSDCM_HP["batch"], steps, dev)
        else:
            perm = torch.randperm(len(tr_src), device=dev)
            batch_iter = (perm[i: i + SSDCM_HP["batch"]] for i in range(0, len(tr_src), SSDCM_HP["batch"]))
        for bidx in batch_iter:
            clf_opt.zero_grad()
            z_in = build_edge_features(
                Z, tr_src_t[bidx], tr_dst_t[bidx], edge_op,
                tr_msg_t[bidx] if use_flow_features else None)
            loss = clf_loss(clf(z_in), tr_lbl_t[bidx])
            loss.backward(); clf_opt.step()
            ep_loss += loss.item(); n_b += 1
        clf.eval()
        with torch.no_grad():
            va_in = build_edge_features(
                Z, va_src_t, va_dst_t, edge_op,
                va_msg_t if use_flow_features else None)
            vp = clf(va_in).argmax(1).cpu().numpy()
        vf1 = float(f1_score(va_lbl, vp, average="macro", zero_division=0))
        clf_history.append({"epoch": ep, "loss": ep_loss / max(n_b, 1), "val_macro_f1": vf1})
        if vf1 > best_vf1:
            best_vf1 = vf1; best_clf_sd = deepcopy(clf.state_dict()); no_imp_clf = 0
        else:
            no_imp_clf += 1
            if no_imp_clf >= SSDCM_HP["clf_patience"]: break
        if ep % 10 == 0 or ep == 1:
            print(f"  [clf ep{ep:3d}] loss={ep_loss/max(n_b,1):.4f}  val_F1={vf1:.4f}", flush=True)

    clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
    clf.eval()
    te_src_t = torch.LongTensor(te_src).to(dev)
    te_dst_t = torch.LongTensor(te_dst).to(dev)
    te_msg_t = torch.FloatTensor(te_msg).to(dev)
    with torch.no_grad():
        te_emb = build_edge_features(
            Z, te_src_t, te_dst_t, edge_op,
            te_msg_t if use_flow_features else None)
        te_logits = clf(te_emb)
        te_proba  = torch.softmax(te_logits, dim=-1).cpu().numpy()
        te_pred   = te_logits.argmax(1).cpu().numpy()
        te_emb    = te_emb.cpu().numpy()

    metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": "ssdcm_mc",
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "best_val_macro_f1": float(best_vf1), "hp": SSDCM_HP,
                    "method_family": "SSDCM",
                    "head_input": head_input,
                    "edge_operator": edge_op,
                    "node_feature_mode": node_feature_mode,
                    "clf_loss": clf_loss_name,
                    "focal_gamma": focal_gamma,
                    "class_weight_power": class_weight_power,
                    "balanced_batches": bool(balanced_batches),
                    "fairness_mode": "adapted_edge_aware" if use_flow_features else "paper_strict_node_only",
                    "adaptation": ("SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst, flow_features]."
                                   if use_flow_features else
                                   ("SSDCM node embeddings are evaluated with [z_src, z_dst, |z_src-z_dst|, z_src*z_dst]; raw flow features are not concatenated."
                                    if edge_op == "pair_ops" else
                                    "SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst] only; raw flow features are not concatenated."))})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    method_name = "ssdcm_mc"
    if head_input == "node_flow":
        method_name += "_edgeaware"
    if node_feature_mode == "stats":
        method_name += "_node_stats"
    if edge_op != "concat":
        method_name += f"_{edge_op}"
    if balanced_batches:
        method_name += "_balanced"
    if clf_loss_name != "ce":
        method_name += f"_{clf_loss_name}"
    if class_weight_power != 0.5:
        method_name += f"_w{class_weight_power:g}"
    out_dir = RESULTS_DIR / grp / ds_short / method_name / f"seed{seed}"
    save_all_artifacts(
        out_dir=out_dir, seed=seed, method=method_name, dataset=nice_name,
        y_pred=te_pred, y_true=te_lbl, y_score=te_proba, embeddings=te_emb,
        logits=te_logits.cpu().numpy(), metrics_dict=metrics,
        extra_meta={"n_classes": n_cls, "benign_cls": ben_cls},
        history=clf_history, class_names=None, benign_cls=ben_cls,
    )
    torch.save({"ssdcm_model": best_state, "clf_model": best_clf_sd,
                "seed": seed, "hp": SSDCM_HP, "edge_operator": edge_op},
               str(out_dir / "checkpoint.pt"))
    save_loss_curve(clf_history, str(out_dir / "clf_loss.png"),
                    val_key="val_macro_f1", title=f"SSDCM-mc {nice_name} seed={seed}")
    return metrics


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--datasets", nargs="+",
                    default=["bot_v2", "ton_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                    choices=list(REGISTRY))
    pa.add_argument("--seeds",     nargs="+", type=int, default=[42, 43, 47, 45, 46])
    pa.add_argument("--device",    default=None)
    pa.add_argument("--data-root", default=None)
    pa.add_argument("--ssdcm-path", default=None)
    pa.add_argument("--head-input", choices=["node_only", "node_flow"], default="node_only",
                    help="Main-table default is node_only: downstream classifier uses [z_src,z_dst] without raw flow features.")
    pa.add_argument("--edge-op", choices=["concat", "pair_ops"], default="concat",
                    help="concat uses [z_src,z_dst]; pair_ops adds |diff| and Hadamard product without raw flow features.")
    pa.add_argument("--node-feature-mode", choices=["mean", "stats"], default="mean",
                    help="mean is the original node feature; stats adds train-only endpoint summaries without head flow features.")
    pa.add_argument("--clf-loss", choices=["ce", "focal"], default="ce",
                    help="Classifier loss. Focal is useful for severe multiclass imbalance.")
    pa.add_argument("--focal-gamma", type=float, default=2.0)
    pa.add_argument("--class-weight-power", type=float, default=1.0,
                    help="Power applied to balanced class weights; main-table default keeps full balanced weights.")
    pa.add_argument("--balanced-batches", action="store_true",
                    help="Oversample minority classes inside classifier minibatches.")
    args = pa.parse_args()

    if args.data_root:
        override_registry_root(args.data_root)

    ssdcm_path = args.ssdcm_path or os.environ.get(
        "SSDCM_PATH", "external/ssdcm-main")
    sys.path.insert(0, ssdcm_path)
    from layers.gcn           import GCN
    from layers.discriminator import Discriminator
    from layers.readout       import AvgReadout
    print(f"[SSDCM] importe depuis {ssdcm_path}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        print(f"\n{'#'*65}\n  {nice_name} [MC]\n{'#'*65}")
        data = load_for_dmgi_ssdcm_mc(ds_key, K=SSDCM_HP["K"], feature_mode=args.node_feature_mode)
        tr_msg, va_msg, te_msg = load_normalized_edge_messages(ds_key)
        # data = (X_t, adjs, N, fd, n_cls, tr_src, tr_dst, tr_lbl, ...)
        n_cls = data[4]
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, device, n_cls, args.head_input, args.edge_op, args.node_feature_mode,
                        args.clf_loss, args.focal_gamma, args.class_weight_power, args.balanced_batches,
                        data[0], data[1], data[2], data[3],
                        data[5], data[6], data[7],
                        data[8], data[9], data[10],
                        data[11], data[12], data[13],
                        tr_msg, va_msg, te_msg,
                        GCN, Discriminator, AvgReadout)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  ERROR {ds_key} seed={seed}: {e}")
                failures.append((ds_key, seed, str(e)))

    if failures:
        print("\nFAILURES:")
        for ds, seed, err in failures:
            print(f"  {ds} seed={seed}: {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
