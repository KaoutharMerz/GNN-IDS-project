# -*- coding: utf-8 -*-
"""
run_eresgat_all.py
===================
E-ResGAT binaire SUPERVISE — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Generalise run_eresgat_unsw_v2.py.

Usage:
    python run_eresgat_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                              --seeds 42 43 47 45 46
    # Sur Narval:
    python run_eresgat_all.py --data-root /path/to/data
                              --eresgat-path /path/to/external/E-ResGAT-master
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, roc_curve,
                              precision_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(__file__))
from eval_utils import (compute_full_metrics, save_loss_curve, save_all_artifacts)
from adapt.load_our_split import REGISTRY, override_registry_root, load_for_eresgat_egraphsage

SCRIPT_DIR  = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"

BENIGN_CLS  = 0
CLASS_NAMES = ["Benign", "Attack"]

ERESGAT_HP = dict(num_of_layers=3, num_heads_per_layer=[4, 4, 4],
                  feat_dim_per_layer=8, lr=0.007, epochs=30, patience=7,
                  batch=200, fw=0.4,
                  add_skip_connection=False, residual=True, dropout=0.2)


def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def balanced_class_weights(y, n_cls=2):
    present = np.unique(y)
    w = np.ones(n_cls, dtype=np.float32)
    vals = compute_class_weight("balanced", classes=present, y=y)
    for c, v in zip(present, vals):
        if 0 <= int(c) < n_cls:
            w[int(c)] = float(v)
    return torch.FloatTensor(w)


def find_threshold(sc, yt, fw=0.4):
    fpr, tpr, ths = roc_curve(yt, sc)
    return ths[np.argmin(np.abs((1 - fw) * tpr - fw * (1 - fpr)))]


def patch_final_classifier(model, ft, hp, out_dim, device):
    """E-ResGAT has a hardcoded 10-logit final layer; patch it per task."""
    nh = hp["num_heads_per_layer"][-1]
    fout = hp["feat_dim_per_layer"]
    lin_in = nh * fout + (ft if hp.get("residual", False) else 0)
    model.gat_net[-1].linear_last = nn.Linear(lin_in, out_dim, bias=True).to(device)
    nn.init.xavier_uniform_(model.gat_net[-1].linear_last.weight)
    if model.gat_net[-1].linear_last.bias is not None:
        nn.init.zeros_(model.gat_net[-1].linear_last.bias)
    return lin_in


@torch.no_grad()
def eval_batch(model, edge_idx, lbl_t, loss_fn, batch_size=200, device="cpu", return_emb=False):
    model.eval()
    all_probs = []; all_embs = []; total_loss = 0.0; n_b = 0
    for i in range(0, len(edge_idx), batch_size):
        batch = list(edge_idx[i: i + batch_size])
        if not batch: continue
        out = model(batch)
        (_, scores, _, idx), node_emb = out
        out_sel = scores.index_select(0, idx)
        if out_sel.size(1) != 2:
            raise RuntimeError(f"E-ResGAT binary head has {out_sel.size(1)} outputs, expected 2")
        loss = loss_fn(out_sel, lbl_t[batch])
        total_loss += loss.item(); n_b += 1
        probs = torch.softmax(out_sel, dim=-1)[:, 1].cpu().numpy()
        all_probs.append(probs)
        if return_emb:
            batch_emb = node_emb.index_select(0, idx)
            all_embs.append(batch_emb.cpu().numpy())
    sc  = np.concatenate(all_probs) if all_probs else np.array([])
    emb = np.concatenate(all_embs, axis=0) if all_embs else None
    return (sc, total_loss / max(n_b, 1), emb) if return_emb else (sc, total_loss / max(n_b, 1))


def run_one(ds_key, nice_name, seed, device,
            edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_device,
            tr_idx, val_idx, te_idx, EResGAT):
    print(f"\n{'='*60}")
    print(f"  E-ResGAT SUP — {nice_name}  (seed={seed})")
    print(f"{'='*60}")
    set_seed(seed)

    ft = edge_feat.shape[1]
    hp = ERESGAT_HP
    config = {
        "num_of_layers":          hp["num_of_layers"],
        "num_heads_per_layer":    hp["num_heads_per_layer"],
        "num_features_per_layer": [ft] + [hp["feat_dim_per_layer"]] * hp["num_of_layers"],
        "num_identity_feats":     ft,
        "add_skip_connection":    hp["add_skip_connection"],
        "bias":                   True,
        "dropout":                hp["dropout"],
        "residual":               hp["residual"],
        "layer_type":             "IMP1",
    }
    model = EResGAT(
        num_of_layers=config["num_of_layers"],
        num_heads_per_layer=config["num_heads_per_layer"],
        num_features_per_layer=config["num_features_per_layer"],
        num_identity_feats=config["num_identity_feats"],
        edge_feat=edge_feat,
        adj=adj,
        adj_lists=adj_lists,
        device=cpu_device,
        add_skip_connection=config["add_skip_connection"],
        bias=config["bias"],
        residual=config["residual"],
        dropout=config["dropout"],
    ).to(cpu_device)
    lin_in = patch_final_classifier(model, ft, hp, 2, cpu_device)
    print(f"  Final layer patched: Linear({lin_in}, 2)")

    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], 2).to(cpu_device))
    opt     = Adam(model.parameters(), lr=hp["lr"], weight_decay=1e-4)

    best_vf1 = -1.0; best_sd = None; no_imp = 0; history = []

    print(f"  Training ({hp['epochs']} ep)...")
    for ep in range(1, hp["epochs"] + 1):
        model.train(); total = 0.0; n_b = 0
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), hp["batch"]):
            batch = list(perm[i: i + hp["batch"]])
            opt.zero_grad()
            out = model(batch)
            (_, scores, _, idx), _ = out
            out_sel = scores.index_select(0, idx)
            if out_sel.size(1) != 2:
                raise RuntimeError(f"E-ResGAT binary head has {out_sel.size(1)} outputs, expected 2")
            loss = loss_fn(out_sel, lbl_t[batch])
            loss.backward(); opt.step()
            total += loss.item(); n_b += 1

        sc_val, _ = eval_batch(model, val_idx, lbl_t, loss_fn, hp["batch"])
        thr = find_threshold(sc_val, labels[val_idx], fw=hp["fw"])
        vp  = (sc_val >= thr).astype(int)
        vf1 = float(f1_score(labels[val_idx], vp, average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": total / max(n_b, 1), "val_macro_f1": vf1})
        print(f"  [ep{ep:2d}] loss={total/max(n_b,1):.4f}  val_F1={vf1:.4f}", flush=True)
        if vf1 > best_vf1:
            best_vf1 = vf1; best_sd = {k: v.clone() for k, v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= hp["patience"]: print(f"  EarlyStop ep{ep}"); break

    if best_sd: model.load_state_dict(best_sd)

    sc_te, _, te_emb = eval_batch(model, te_idx, lbl_t, loss_fn, hp["batch"], return_emb=True)
    sc_val2, _ = eval_batch(model, val_idx, lbl_t, loss_fn, hp["batch"])
    thr     = find_threshold(sc_val2, labels[val_idx], fw=hp["fw"])
    te_pred = (sc_te >= thr).astype(int)
    te_lbl  = labels[te_idx]

    metrics = compute_full_metrics(te_lbl, te_pred, sc_te)
    metrics.update({"dataset": nice_name, "seed": seed, "model": "eresgat_sup",
                    "best_val_macro_f1": float(best_vf1), "threshold": float(thr), "hp": hp,
                    "method_family": "E-ResGAT",
                    "fairness_mode": "unsw_style_edge_supervised",
                    "adaptation": "Official E-ResGAT with task-specific final classifier, residual edge attention, and train-only neighbor lists."})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    out_dir = RESULTS_DIR / grp / ds_short / "eresgat" / f"seed{seed}"
    save_all_artifacts(
        out_dir=out_dir, seed=seed, method="eresgat", dataset=nice_name,
        y_pred=te_pred, y_true=te_lbl, y_score=sc_te,
        embeddings=te_emb, logits=None,
        metrics_dict=metrics, extra_meta={"class_names": CLASS_NAMES},
        history=history, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_sd, "seed": seed, "hp": hp}, str(out_dir / "checkpoint.pt"))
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
    from models.eresgat import EResGAT
    print(f"[EResGAT] importe depuis {eresgat_path}")

    requested_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
        print("[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU")
        requested_device = "cpu"
    device = torch.device(requested_device)
    print(f"[device] {device}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        print(f"\n{'#'*65}\n  {nice_name}\n{'#'*65}")
        print("  Chargement TemporalData...", flush=True)
        (edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev,
         tr_idx, val_idx, te_idx) = load_for_eresgat_egraphsage(ds_key)
        edge_feat = edge_feat.to(device)
        lbl_t = lbl_t.to(device)
        cpu_dev = device
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, device,
                        edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev,
                        tr_idx, val_idx, te_idx, EResGAT)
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
