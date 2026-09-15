# -*- coding: utf-8 -*-
"""
run_egraphsage_mc_all.py
========================
E-GraphSAGE multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Changement clé : n_class=n_cls au lieu de n_class=2, argmax au lieu de threshold.
cic_v3 : 15 classes → 7 groupes via load_for_eresgat_egraphsage_mc.

Usage:
    python run_egraphsage_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                                    --seeds 42 43 47 45 46
    # Sur Narval:
    python run_egraphsage_mc_all.py --data-root /path/to/data
                                    --eresgat-path /path/to/external/E-ResGAT-master
"""
from __future__ import annotations
import argparse, json, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(__file__))
from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   load_for_eresgat_egraphsage_mc, BENIGN_ATK)

SCRIPT_DIR  = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"

NODE_EMB_DIM   = 64
EGRAPHSAGE_HP  = dict(lr=0.003, epochs=50, patience=12, batch=512, num_sample=8)


def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def balanced_class_weights(y, n_cls):
    present = np.unique(y)
    w = np.ones(n_cls, dtype=np.float32)
    vals = compute_class_weight("balanced", classes=present, y=y)
    for c, v in zip(present, vals):
        if 0 <= int(c) < n_cls:
            w[int(c)] = float(v)
    return torch.FloatTensor(w)


@torch.no_grad()
def eval_batch_mc(model, edge_idx, n_cls, batch_size=200, return_emb=False):
    model.eval()
    all_proba = []; all_embs = []
    for i in range(0, len(edge_idx), batch_size):
        batch = list(edge_idx[i: i + batch_size])
        if not batch: continue
        logits, node_emb = model(batch)
        proba = torch.softmax(logits, dim=-1).cpu().numpy()
        all_proba.append(proba)
        if return_emb:
            all_embs.append(node_emb.cpu().numpy())
    proba_m = np.concatenate(all_proba)  if all_proba else np.zeros((0, n_cls))
    emb     = np.concatenate(all_embs, axis=0) if all_embs else None
    return (proba_m, emb) if return_emb else proba_m


def run_one(ds_key, nice_name, seed, n_cls,
            edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_device,
            tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder):
    print(f"\n{'='*60}")
    print(f"  E-GraphSAGE MC — {nice_name}  (seed={seed})  n_cls={n_cls}")
    print(f"{'='*60}")
    set_seed(seed)
    ben_cls = BENIGN_ATK[ds_key] if ds_key != "cic_v3" else 0

    ft   = edge_feat.shape[1]
    edge_feat_np = edge_feat.detach().cpu().numpy() if torch.is_tensor(edge_feat) else np.asarray(edge_feat)
    node_map = {i: i for i in range(N)}

    node_features = nn.Embedding(N, NODE_EMB_DIM)
    node_features.weight = nn.Parameter(torch.ones(N, NODE_EMB_DIM), requires_grad=False)
    edge_features = nn.Embedding(len(edge_feat_np), ft)
    edge_features.weight = nn.Parameter(torch.FloatTensor(edge_feat_np), requires_grad=False)

    hp = EGRAPHSAGE_HP
    agg1 = MeanAggregator(edge_features, gcn=False, cuda=False)
    enc1 = Encoder(node_features, ft, NODE_EMB_DIM, adj_lists, agg1,
                   num_sample=hp["num_sample"], gcn=True, cuda=False)
    agg2 = MeanAggregator(edge_features, gcn=False, cuda=False)
    enc2 = Encoder(lambda nodes: enc1(nodes).t(), ft, NODE_EMB_DIM, adj_lists, agg2,
                   num_sample=hp["num_sample"], base_model=enc1, gcn=True, cuda=False)
    model = EGraphSage(n_cls, enc2, edge_feat_np, node_map, adj, residual=True)

    model.xent = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], n_cls))
    opt     = Adam(model.parameters(), lr=EGRAPHSAGE_HP["lr"], weight_decay=1e-4)

    best_vf1 = -1.0; best_sd = None; no_imp = 0; history = []
    print(f"  Training ({hp['epochs']} ep)...")
    for ep in range(1, hp["epochs"] + 1):
        model.train(); total = 0.0; n_b = 0
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), hp["batch"]):
            batch = list(perm[i: i + hp["batch"]])
            opt.zero_grad()
            lbl_b = torch.LongTensor(labels[np.asarray(batch)])
            loss = model.loss(batch, lbl_b)
            loss.backward(); opt.step()
            total += loss.item(); n_b += 1

        proba_val = eval_batch_mc(model, val_idx, n_cls, hp["batch"])
        vp  = proba_val.argmax(1)
        vf1 = float(f1_score(labels[val_idx], vp, average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": total / max(n_b, 1), "val_macro_f1": vf1})
        print(f"  [ep{ep:2d}] loss={total/max(n_b,1):.4f}  val_F1={vf1:.4f}", flush=True)
        if vf1 > best_vf1:
            best_vf1 = vf1; best_sd = {k: v.clone() for k, v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= hp["patience"]: print(f"  EarlyStop ep{ep}"); break

    if best_sd: model.load_state_dict(best_sd)

    proba_te, te_emb = eval_batch_mc(model, te_idx, n_cls, hp["batch"], return_emb=True)
    te_pred = proba_te.argmax(1)
    te_lbl  = labels[te_idx]

    metrics = compute_mc_metrics_full(te_lbl, te_pred, proba_te, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": "egraphsage_mc",
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "best_val_macro_f1": float(best_vf1), "hp": hp,
                    "method_family": "E-GraphSAGE",
                    "fairness_mode": "paper_aligned_edge_supervised",
                    "adaptation": "Edge-centric supervised baseline using edge features and endpoint neighborhood aggregation."})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    out_dir = RESULTS_DIR / grp / ds_short / "egraphsage_mc" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    np.savez_compressed(str(out_dir / "predictions.npz"),
                        y_pred=te_pred, y_true=te_lbl, y_score=proba_te,
                        embeddings=te_emb if te_emb is not None else np.zeros(0))
    torch.save({"model": best_sd, "seed": seed, "hp": hp}, str(out_dir / "checkpoint.pt"))
    save_loss_curve(history, str(out_dir / "loss.png"),
                    val_key="val_macro_f1", title=f"EGraphSAGE-mc {nice_name} s={seed}")
    return metrics


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--datasets", nargs="+",
                    default=["bot_v2", "ton_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                    choices=list(REGISTRY))
    pa.add_argument("--seeds",       nargs="+", type=int, default=[42, 43, 47, 45, 46])
    pa.add_argument("--device",      default=None)
    pa.add_argument("--data-root",   default=None)
    pa.add_argument("--eresgat-path", default=None)
    args = pa.parse_args()

    if args.data_root:
        override_registry_root(args.data_root)

    eresgat_path = args.eresgat_path or os.environ.get(
        "ERESGAT_PATH", "external/E-ResGAT-master")
    sys.path.insert(0, eresgat_path)
    from models.egraphsage import EGraphSage, MeanAggregator, Encoder
    print(f"[EGraphSAGE] importe depuis {eresgat_path}")

    device = torch.device("cpu")
    print("[device] cpu (official E-GraphSAGE implementation converts tensors through NumPy)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        print(f"\n{'#'*65}\n  {nice_name} [MC]\n{'#'*65}")
        (edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev,
         tr_idx, val_idx, te_idx, n_cls) = load_for_eresgat_egraphsage_mc(ds_key)
        cpu_dev = device
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, n_cls,
                        edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev,
                        tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder)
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
