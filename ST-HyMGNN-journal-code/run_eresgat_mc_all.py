# -*- coding: utf-8 -*-
"""
run_eresgat_mc_all.py
======================
E-ResGAT multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Changement clé : num_features_per_layer[-1] = n_cls, argmax au lieu de threshold.
Si le modèle a une tête interne binaire codée en dur, on utilise node_emb +
EdgeClassifier externe (phase 2) comme fallback.
cic_v3 : 15 classes → 7 groupes via load_for_eresgat_egraphsage_mc.

Usage:
    python run_eresgat_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                                 --seeds 42 43 47 45 46
    # Sur Narval:
    python run_eresgat_mc_all.py --data-root /path/to/data
                                 --eresgat-path /path/to/external/E-ResGAT-master
"""
from __future__ import annotations
import argparse, json, os, sys, warnings
from copy import deepcopy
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
from eval_utils import compute_mc_metrics_full, save_loss_curve
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   load_for_eresgat_egraphsage_mc, BENIGN_ATK)

SCRIPT_DIR  = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"

ERESGAT_HP = dict(num_of_layers=3, num_heads_per_layer=[4, 4, 4],
                  feat_dim_per_layer=8, lr=0.007, epochs=30, patience=7,
                  batch=200,
                  add_skip_connection=False, residual=True, dropout=0.2,
                  clf_lr=5e-4, clf_epochs=100, clf_patience=15, clf_batch=4096)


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


class EdgeClassifier(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        h = max(64, in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h, n_cls))
    def forward(self, x): return self.net(x)


@torch.no_grad()
def _collect_emb(model, edge_idx, batch_size):
    """Collecte les node_emb de EResGAT pour chaque arête."""
    model.eval(); all_emb = []
    for i in range(0, len(edge_idx), batch_size):
        batch = list(edge_idx[i: i + batch_size])
        if not batch: continue
        out = model(batch)
        (_, scores, _, idx), node_emb = out
        batch_emb = node_emb.index_select(0, idx)
        all_emb.append(batch_emb.cpu().numpy())
    return np.concatenate(all_emb) if all_emb else np.zeros((0, 1))


def run_one(ds_key, nice_name, seed, n_cls,
            edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_device,
            tr_idx, val_idx, te_idx, EResGAT):
    print(f"\n{'='*60}")
    print(f"  E-ResGAT MC — {nice_name}  (seed={seed})  n_cls={n_cls}")
    print(f"{'='*60}")
    set_seed(seed)
    ben_cls = BENIGN_ATK[ds_key] if ds_key != "cic_v3" else 0

    ft = edge_feat.shape[1]
    hp = ERESGAT_HP
    config = {
        "num_of_layers":          hp["num_of_layers"],
        "num_heads_per_layer":    hp["num_heads_per_layer"],
        # Dernière dim = n_cls : si EResGAT utilise cette dim comme output → MC direct
        # Sinon node_emb sera utilisé pour la Phase 2 externe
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
    lin_in = patch_final_classifier(model, ft, hp, n_cls, cpu_device)
    print(f"  Final layer patched: Linear({lin_in}, {n_cls})")

    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], n_cls).to(cpu_device))
    opt     = Adam(model.parameters(), lr=hp["lr"], weight_decay=1e-4)

    best_vf1 = -1.0; best_sd = None; no_imp = 0; history = []
    print(f"  Phase 1: EResGAT ({hp['epochs']} ep)...")
    for ep in range(1, hp["epochs"] + 1):
        model.train(); total = 0.0; n_b = 0
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), hp["batch"]):
            batch = list(perm[i: i + hp["batch"]])
            opt.zero_grad()
            out = model(batch)
            (_, scores, _, idx), _ = out
            out_sel = scores.index_select(0, idx)
            if out_sel.size(1) != n_cls:
                raise RuntimeError(f"E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}")
            loss = loss_fn(out_sel, lbl_t_mc[batch])
            loss.backward(); opt.step()
            total += loss.item(); n_b += 1

        # Validation MC
        model.eval()
        all_pred = []; all_true = []
        with torch.no_grad():
            for i in range(0, len(val_idx), hp["batch"]):
                batch = list(val_idx[i: i + hp["batch"]])
                if not batch: continue
                out = model(batch)
                (_, scores, _, idx), _ = out
                out_sel = scores.index_select(0, idx)
                if out_sel.size(1) != n_cls:
                    raise RuntimeError(f"E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}")
                all_pred.append(out_sel.argmax(1).cpu().numpy())
                all_true.append(lbl_t_mc[batch].cpu().numpy())
        vp  = np.concatenate(all_pred); vl = np.concatenate(all_true)
        vf1 = float(f1_score(vl, vp, average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": total / max(n_b, 1), "val_macro_f1": vf1})
        print(f"  [ep{ep:2d}] loss={total/max(n_b,1):.4f}  val_F1={vf1:.4f}", flush=True)
        if vf1 > best_vf1:
            best_vf1 = vf1; best_sd = {k: v.clone() for k, v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= hp["patience"]: print(f"  EarlyStop ep{ep}"); break

    if best_sd: model.load_state_dict(best_sd)

    # Essai direct : output de EResGAT comme logits MC
    model.eval()
    te_logits_list = []; te_lbl_list = []; te_emb_list = []
    with torch.no_grad():
        for i in range(0, len(te_idx), hp["batch"]):
            batch = list(te_idx[i: i + hp["batch"]])
            if not batch: continue
            out = model(batch)
            (_, scores, _, idx), node_emb = out
            out_sel = scores.index_select(0, idx)
            if out_sel.size(1) != n_cls:
                raise RuntimeError(f"E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}")
            te_logits_list.append(out_sel.cpu())
            te_lbl_list.append(lbl_t_mc[batch].cpu())
            te_emb_list.append(node_emb.index_select(0, idx).cpu().numpy())

    te_logits = torch.cat(te_logits_list)
    te_lbl    = torch.cat(te_lbl_list).numpy()
    te_emb    = np.concatenate(te_emb_list) if te_emb_list else None

    te_proba = torch.softmax(te_logits, dim=-1).numpy()
    te_pred  = te_logits.argmax(1).numpy()

    # Si le score dim != n_cls (tête binaire interne codée en dur), Phase 2 externe
    if te_proba.shape[1] != n_cls:
        print(f"  WARN: output dim={te_proba.shape[1]} ≠ n_cls={n_cls} → Phase 2 externe")
        tr_emb = _collect_emb(model, tr_idx, hp["batch"])
        va_emb = _collect_emb(model, val_idx, hp["batch"])
        te_emb = _collect_emb(model, te_idx, hp["batch"])
        emb_dim = tr_emb.shape[1]
        _w  = compute_class_weight("balanced", classes=np.arange(n_cls),
                                   y=lbl_t_mc[tr_idx].detach().cpu().numpy())
        cw  = torch.FloatTensor(_w.astype(np.float32))
        clf = EdgeClassifier(emb_dim, n_cls)
        clf_opt  = Adam(clf.parameters(), lr=hp["clf_lr"], weight_decay=1e-4)
        clf_loss = nn.CrossEntropyLoss(weight=cw)
        X_tr = torch.FloatTensor(tr_emb); Y_tr = lbl_t_mc[tr_idx].detach().cpu()
        X_va = torch.FloatTensor(va_emb)
        best_vf1_clf = -1.0; best_clf_sd = None; no_imp_clf = 0
        for ep in range(1, hp["clf_epochs"] + 1):
            clf.train(); ep_loss = 0.0; nb = 0
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr), hp["clf_batch"]):
                bidx = perm[i: i+hp["clf_batch"]]
                clf_opt.zero_grad()
                loss = clf_loss(clf(X_tr[bidx]), Y_tr[bidx])
                loss.backward(); clf_opt.step()
                ep_loss += loss.item(); nb += 1
            clf.eval()
            with torch.no_grad():
                vp_clf = clf(X_va).argmax(1).numpy()
            vf1_clf = float(f1_score(labels[val_idx], vp_clf, average="macro", zero_division=0))
            if vf1_clf > best_vf1_clf:
                best_vf1_clf = vf1_clf; best_clf_sd = deepcopy(clf.state_dict()); no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= hp["clf_patience"]: break
        if best_clf_sd: clf.load_state_dict(best_clf_sd)
        clf.eval()
        with torch.no_grad():
            te_logits2 = clf(torch.FloatTensor(te_emb))
            te_proba   = torch.softmax(te_logits2, dim=-1).numpy()
            te_pred    = te_logits2.argmax(1).numpy()
        te_lbl = labels[te_idx]
        best_vf1 = best_vf1_clf

    metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": "eresgat_mc",
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "best_val_macro_f1": float(best_vf1), "hp": hp,
                    "method_family": "E-ResGAT",
                    "fairness_mode": "unsw_style_edge_supervised",
                    "adaptation": "Official E-ResGAT with task-specific final classifier, residual edge attention, and train-only neighbor lists."})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    out_dir = RESULTS_DIR / grp / ds_short / "eresgat_mc" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    np.savez_compressed(str(out_dir / "predictions.npz"),
                        y_pred=te_pred, y_true=te_lbl, y_score=te_proba,
                        embeddings=te_emb if te_emb is not None else np.zeros(0))
    torch.save({"model": best_sd, "seed": seed, "hp": hp}, str(out_dir / "checkpoint.pt"))
    save_loss_curve(history, str(out_dir / "loss.png"),
                    val_key="val_macro_f1", title=f"EResGAT-mc {nice_name} s={seed}")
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
        print(f"\n{'#'*65}\n  {nice_name} [MC]\n{'#'*65}")
        (edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev,
         tr_idx, val_idx, te_idx, n_cls) = load_for_eresgat_egraphsage_mc(ds_key)
        edge_feat = edge_feat.to(device)
        lbl_t_mc = lbl_t_mc.to(device)
        cpu_dev = device
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, n_cls,
                        edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev,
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
