# -*- coding: utf-8 -*-
"""
run_graphids_mc_all.py
=======================
GraphIDS multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW

Phase 1 : MAE benign-only (inchangé).
Phase 2 : EdgeClassifier(ae_embedding_dim, n_cls) + E2E fine-tuning facultatif.
cic_v3  : CIC_V3_GROUPING (15 → 7 groupes).
ton_v3  : benign_cls = 1.
unsw_v3 : benign_cls = 2.

Résultats → results/{v2|v3}/{ds}/graphids_mc/seed{N}/

Usage:
    python run_graphids_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                                  --seeds 42 43 47 45 46
    # Sur Narval:
    python run_graphids_mc_all.py --data-root /path/to/data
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
import torch.nn.functional as F
from sklearn.metrics import f1_score, average_precision_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Data as PyGData

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
GRAPHIDS_LIB = SCRIPT_DIR / "graphids"
sys.path.insert(0, str(GRAPHIDS_LIB))

from models.graphids import GraphIDS
from utils.dataloaders_presplit import SequentialDataset, collate_fn
from utils.trainers import calculate_errors

from eval_utils import compute_mc_metrics_full
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   BENIGN_ATK, N_CLASSES_MC, CIC_V3_GROUPING)
from dids_setup import ADDITIONAL_V2, V3_DATASETS
_ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}

RESULTS_DIR = SCRIPT_DIR / "results"
CKPT_DIR    = SCRIPT_DIR / "checkpoints_graphids_mc"

P1_HP = dict(
    num_epochs=100, patience=20,
    learning_rate=1.1e-5, weight_decay=0.6, ae_weight_decay=4.5e-2,
    edim_out=72, ae_embedding_dim=48,
    num_heads=4, num_layers=1,
    window_size=512, dropout=0.75, ae_dropout=0.0,
    positional_encoding=False, agg_type="mean", mask_ratio=0.15,
    step_percent=1.0, batch_size=32768, ae_batch_size=64,
)
P2_HP = dict(
    clf_lr=1e-3, clf_epochs=200, clf_patience=30, clf_batch=4096,
    focal_gamma=2.0,
    e2e_epochs=30, e2e_lr_clf=5e-4, e2e_lr_enc=5e-6, e2e_patience=10,
)


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ── Construction des graphes statiques depuis nos snapshots ────────────────────

def _build_static_graphs(graph_dir: Path, ds_key: str, n_cls: int, ben_cls: int):
    """
    Charge {split}_graphs.pt et construit un seul grand graphe PyGData par split.
    edge_labels = attack type (MC), avec CIC_V3_GROUPING si cic_v3.
    """
    result = {}
    for split in ("train", "val", "test"):
        pt = graph_dir / f"{split}_graphs.pt"
        assert pt.exists(), f"Manquant: {pt}"
        snapshots = torch.load(pt, weights_only=False, map_location="cpu")
        all_ei = []; all_ea = []; all_y = []; offset = 0
        for g in snapshots:
            if g.edge_index.size(1) == 0: continue
            ei = g.edge_index; ea = g.edge_attr
            y  = g.y.clone().long()
            # CIC_V3_GROUPING
            if ds_key == "cic_v3":
                y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()],
                                   dtype=torch.long)
            y[y < 0] = ben_cls  # fond non étiqueté → benin
            all_ei.append(ei + offset)
            all_ea.append(ea); all_y.append(y)
            offset += g.num_nodes
        if not all_ei:
            result[split] = None; continue
        big_ei   = torch.cat(all_ei, dim=1)
        big_ea   = torch.cat(all_ea, dim=0)
        big_y    = torch.cat(all_y, dim=0)
        num_nodes = int(big_ei.max().item()) + 1
        result[split] = PyGData(edge_index=big_ei, edge_attr=big_ea,
                                 edge_labels=big_y, num_nodes=num_nodes)
        n_e = big_ei.shape[1]
        print(f"  [{split}] {n_e:,} edges  nodes={num_nodes:,}", flush=True)
    return result


def _make_loader(g: PyGData, batch_size: int, shuffle: bool = False):
    n = g.edge_index.size(1)
    perm = torch.randperm(n) if shuffle else torch.arange(n)
    batches = []
    for s in range(0, n, batch_size):
        idx = perm[s: s + batch_size]
        batches.append(PyGData(
            edge_index       = g.edge_index,
            edge_attr        = g.edge_attr,
            num_nodes        = g.num_nodes,
            edge_label_index = g.edge_index[:, idx],
            edge_label       = g.edge_labels[idx],
        ))
    return batches


def _filter_benign(g: PyGData, ben_cls: int) -> PyGData:
    mask = g.edge_labels == ben_cls
    return PyGData(edge_index=g.edge_index[:, mask], edge_attr=g.edge_attr[mask],
                   edge_labels=g.edge_labels[mask], num_nodes=g.num_nodes)


def _make_model(edim_in: int, hp: dict, device):
    model = GraphIDS(
        ndim_in=1, edim_in=edim_in,
        edim_out=hp["edim_out"], embed_dim=hp["ae_embedding_dim"],
        num_heads=hp["num_heads"], num_layers=hp["num_layers"],
        window_size=hp["window_size"], dropout=hp["dropout"],
        ae_dropout=hp["ae_dropout"], positional_encoding=hp["positional_encoding"],
        agg_type=hp["agg_type"], mask_ratio=hp["mask_ratio"],
    ).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(),     "weight_decay": hp["weight_decay"]},
        {"params": model.transformer.parameters(), "weight_decay": hp["ae_weight_decay"]},
    ], lr=hp["learning_rate"])
    return model, optimizer


@torch.no_grad()
def _collect_mae_errors(model, loader, hp, device, ben_cls):
    model.eval(); all_emb, all_lbl_bin, all_err = [], [], []
    for batch in loader:
        batch.batch_edge_couples = batch.edge_label_index.t()
        batch = batch.to(device)
        emb = model.encoder(batch.edge_index, batch.edge_attr,
                            batch.batch_edge_couples, batch.num_nodes)
        all_emb.append(emb.cpu().numpy())
        lbl = batch.edge_label.cpu().numpy()
        all_lbl_bin.append((lbl != ben_cls).astype(int))
        ae_ds  = SequentialDataset(emb, hp["window_size"], device, step=hp["window_size"])
        ae_ldr = TorchDataLoader(ae_ds, batch_size=hp["ae_batch_size"], collate_fn=collate_fn)
        errs = []
        for ab, mask in ae_ldr:
            out = model.transformer(ab, mask)
            errs.append(calculate_errors(out, ab, mask).cpu().numpy())
        all_err.append(np.concatenate(errs) if errs else np.zeros(len(lbl)))
    return (np.concatenate(all_emb) if all_emb else np.zeros((0, hp["ae_embedding_dim"])),
            np.concatenate(all_lbl_bin) if all_lbl_bin else np.zeros(0, int),
            np.concatenate(all_err) if all_err else np.zeros(0))


@torch.no_grad()
def collect_encoder_embeddings(model, loader, device):
    model.eval(); all_emb, all_lbl = [], []
    for batch in loader:
        batch.batch_edge_couples = batch.edge_label_index.t()
        batch = batch.to(device)
        emb = model.encoder(batch.edge_index, batch.edge_attr,
                            batch.batch_edge_couples, batch.num_nodes)
        all_emb.append(emb.cpu().numpy())
        all_lbl.append(batch.edge_label.cpu().numpy())
    return (np.concatenate(all_emb) if all_emb else np.zeros((0, 1)),
            np.concatenate(all_lbl) if all_lbl else np.zeros(0, int))


# ── Phase 1 : benign-only MAE ─────────────────────────────────────────────────

def run_phase1(model, optimizer, train_ldr_ben, val_ldr, hp, ckpt_path, device, ben_cls):
    criterion = nn.MSELoss(reduction="none")
    best_pr = -float("inf"); cnt_wait = 0

    if ckpt_path.exists():
        print(f"  Phase1 checkpoint trouvé : {ckpt_path.name}")
        chk = torch.load(str(ckpt_path), weights_only=True)
        model.load_state_dict(chk["model_state_dict"])
        return model

    for epoch in range(1, hp["num_epochs"] + 1):
        model.train(); total = 0.0; n_b = 0
        for batch in train_ldr_ben:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr,
                                batch.batch_edge_couples, batch.num_nodes)
            ae_ds  = SequentialDataset(emb, hp["window_size"], device,
                                       step=int(hp["window_size"] * hp["step_percent"]))
            ae_ldr = TorchDataLoader(ae_ds, batch_size=hp["ae_batch_size"],
                                     collate_fn=collate_fn)
            acc = torch.tensor(0.0, device=device); n_seq = 0
            for ab, mask in ae_ldr:
                out  = model.transformer(ab, mask)
                loss = criterion(out, ab)
                loss = torch.sum(loss * mask) / torch.sum(mask)
                acc += loss; n_seq += 1
            if n_seq > 0:
                loss = acc / n_seq; total += loss.item(); n_b += 1
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); optimizer.zero_grad()

        _, val_lbl_bin, val_errs = _collect_mae_errors(model, val_ldr, hp, device, ben_cls)
        try:
            val_pr = float(average_precision_score(val_lbl_bin, val_errs))
        except Exception:
            val_pr = 0.0
        print(f"  [P1 ep{epoch:3d}] loss={total/max(n_b,1):.4f}  val_AUPRC={val_pr:.4f}",
              flush=True)
        if val_pr >= best_pr:
            model.save_checkpoint(str(ckpt_path), optimizer=optimizer,
                                   epoch=epoch, threshold=None)
        if val_pr > best_pr: best_pr = val_pr; cnt_wait = 0
        else:
            cnt_wait += 1
            if cnt_wait >= hp["patience"]:
                print(f"  Phase1 EarlyStop ep{epoch}"); break

    chk = torch.load(str(ckpt_path), weights_only=True)
    model.load_state_dict(chk["model_state_dict"])
    return model


# ── Phase 2 : EdgeClassifier MC ───────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma; self.weight = weight
    def forward(self, logits, targets):
        ce  = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class EdgeClassifier(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        h = max(128, in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h // 2, n_cls),
        )
    def forward(self, x): return self.net(x)


def run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, n_cls, hp, device):
    _w  = compute_class_weight("balanced", classes=np.arange(n_cls), y=tr_lbl)
    w_min = _w.min()
    if w_min > 0: _w = np.clip(_w / w_min, 1.0, 5.0)
    cw  = torch.FloatTensor(_w.astype(np.float32)).to(device)
    clf = EdgeClassifier(tr_emb.shape[1], n_cls).to(device)
    focal = FocalLoss(weight=cw, gamma=hp["focal_gamma"])
    opt = torch.optim.Adam(clf.parameters(), lr=hp["clf_lr"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                      patience=15, min_lr=1e-6)
    X_tr = torch.FloatTensor(tr_emb); Y_tr = torch.LongTensor(tr_lbl)
    X_va = torch.FloatTensor(va_emb).to(device)
    best_vf1 = -1.0; best_sd = None; no_imp = 0
    for ep in range(1, hp["clf_epochs"] + 1):
        clf.train(); perm = torch.randperm(len(X_tr)); ep_loss = 0.0; nb = 0
        for i in range(0, len(X_tr), hp["clf_batch"]):
            xb = X_tr[perm[i:i+hp["clf_batch"]]].to(device)
            yb = Y_tr[perm[i:i+hp["clf_batch"]]].to(device)
            if len(xb) < 2: continue
            opt.zero_grad(); loss = focal(clf(xb), yb); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        clf.eval()
        with torch.no_grad():
            vp = clf(X_va).argmax(1).cpu().numpy()
        vf1 = float(f1_score(va_lbl, vp, average="macro", zero_division=0))
        sch.step(vf1)
        if vf1 > best_vf1: best_vf1 = vf1; best_sd = deepcopy(clf.state_dict()); no_imp = 0
        else: no_imp += 1
        if ep % 20 == 0 or ep == 1:
            print(f"  [P2 ep{ep:3d}] loss={ep_loss/max(nb,1):.4f}  val_F1={vf1:.4f}", flush=True)
        if no_imp >= hp["clf_patience"]: print(f"  P2 EarlyStop ep{ep}"); break
    if best_sd: clf.load_state_dict(best_sd)
    return clf, best_vf1


def run_phase2b(model, clf, train_ldr_full, val_ldr, n_cls, tr_lbl, hp, device, ben_cls):
    """Fine-tuning E2E léger (optionnel)."""
    print("\n  Phase 2b — E2E fine-tuning ...")
    _w  = compute_class_weight("balanced", classes=np.arange(n_cls), y=tr_lbl)
    _w  = np.clip(_w / _w.min(), 1.0, 5.0) if _w.min() > 0 else _w
    cw  = torch.FloatTensor(_w.astype(np.float32)).to(device)
    focal = FocalLoss(weight=cw, gamma=hp["focal_gamma"])
    opt = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": hp["e2e_lr_enc"]},
        {"params": clf.parameters(),           "lr": hp["e2e_lr_clf"]},
    ])
    best_vf1 = -1.0; best_clf_sd = None; best_enc_sd = None; no_imp = 0
    for ep in range(1, hp["e2e_epochs"] + 1):
        model.train(); clf.train(); ep_loss = 0.0; nb = 0
        for batch in train_ldr_full:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr,
                                batch.batch_edge_couples, batch.num_nodes)
            loss = focal(clf(emb), batch.edge_label.long())
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        model.eval(); clf.eval()
        va_pred, va_lbl_arr = [], []
        with torch.no_grad():
            for batch in val_ldr:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                emb = model.encoder(batch.edge_index, batch.edge_attr,
                                    batch.batch_edge_couples, batch.num_nodes)
                va_pred.append(clf(emb).argmax(1).cpu().numpy())
                va_lbl_arr.append(batch.edge_label.cpu().numpy())
        vp = np.concatenate(va_pred); vl = np.concatenate(va_lbl_arr)
        vf1 = float(f1_score(vl, vp, average="macro", zero_division=0))
        if vf1 > best_vf1:
            best_vf1 = vf1; no_imp = 0
            best_clf_sd = deepcopy(clf.state_dict())
            best_enc_sd = deepcopy(model.encoder.state_dict())
        else: no_imp += 1
        print(f"  [P2b ep{ep:2d}] loss={ep_loss/max(nb,1):.4f}  val_F1={vf1:.4f}", flush=True)
        if no_imp >= hp["e2e_patience"]: print(f"  P2b EarlyStop ep{ep}"); break
    if best_clf_sd: clf.load_state_dict(best_clf_sd)
    if best_enc_sd: model.encoder.load_state_dict(best_enc_sd)
    return best_vf1


# ── Runner principal ───────────────────────────────────────────────────────────

def run_one(ds_key: str, nice_name: str, seed: int, device: str, graphs: dict):
    print(f"\n{'='*60}")
    print(f"  GraphIDS MC — {nice_name}  (seed={seed})")
    print(f"{'='*60}")
    set_seed(seed)

    n_cls   = N_CLASSES_MC[ds_key]
    ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != "cic_v3" else 0
    hp      = P1_HP

    train_g = graphs["train"]; val_g = graphs["val"]; test_g = graphs["test"]
    if train_g is None or val_g is None or test_g is None:
        print("  SKIP: graphe manquant"); return None

    edim_in = train_g.edge_attr.size(1)
    train_g_ben = _filter_benign(train_g, ben_cls)
    n_ben = train_g_ben.edge_index.size(1)
    print(f"  edim_in={edim_in}  n_cls={n_cls}  ben_cls={ben_cls}")
    print(f"  Phase1 train: {n_ben:,} benign edges (sur {train_g.edge_index.size(1):,} total)")

    tr_ldr_ben  = _make_loader(train_g_ben, hp["batch_size"], shuffle=True)
    tr_ldr_full = _make_loader(train_g,     hp["batch_size"], shuffle=False)
    va_ldr      = _make_loader(val_g,       hp["batch_size"])
    te_ldr      = _make_loader(test_g,      hp["batch_size"])

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    ckpt_p1 = CKPT_DIR / ds_key / f"seed{seed}_phase1.pt"
    ckpt_p1.parent.mkdir(parents=True, exist_ok=True)

    model, optimizer = _make_model(edim_in, hp, device)
    model = run_phase1(model, optimizer, tr_ldr_ben, va_ldr, hp, ckpt_p1, device, ben_cls)

    print("\n  Collecte embeddings encodeur ...")
    tr_emb, tr_lbl = collect_encoder_embeddings(model, tr_ldr_full, device)
    va_emb, va_lbl = collect_encoder_embeddings(model, va_ldr,       device)
    te_emb, te_lbl = collect_encoder_embeddings(model, te_ldr,       device)
    print(f"  Train={tr_emb.shape}  Val={va_emb.shape}  Test={te_emb.shape}")

    print("\n  Phase 2 — EdgeClassifier MC ...")
    clf, best_vf1_p2 = run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, n_cls, P2_HP, device)

    best_vf1_e2e = run_phase2b(model, clf, tr_ldr_full, va_ldr,
                                n_cls, tr_lbl, P2_HP, device, ben_cls)

    te_emb2, te_lbl2 = collect_encoder_embeddings(model, te_ldr, device)
    clf.eval()
    X_te = torch.FloatTensor(te_emb2).to(device)
    with torch.no_grad():
        te_logits = clf(X_te)
        te_proba  = torch.softmax(te_logits, dim=-1).cpu().numpy()
        te_pred   = te_logits.argmax(1).cpu().numpy()

    metrics = compute_mc_metrics_full(te_lbl2, te_pred, te_proba, benign_cls=ben_cls)
    metrics.update({
        "dataset": nice_name, "seed": seed, "model": "graphids_mc",
        "n_classes": n_cls, "benign_cls": ben_cls,
        "best_val_f1_p2": float(best_vf1_p2),
        "best_val_f1_e2e": float(best_vf1_e2e),
        "n_benign_train": int(n_ben),
        "method_family": "GraphIDS",
        "fairness_mode": "graphids_phase1_benign_plus_adapted_mc_head",
        "adaptation": "Phase 1 follows GraphIDS benign-only MAE training; multiclass uses a downstream edge classifier on learned flow embeddings.",
    })
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    out_dir = RESULTS_DIR / grp / ds_short / "graphids_mc" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    np.savez_compressed(str(out_dir / "predictions.npz"),
                        y_pred=te_pred, y_true=te_lbl2,
                        y_score=te_proba, embeddings=te_emb2)
    torch.save({"clf": clf.state_dict(), "seed": seed,
                "p1_ckpt": str(ckpt_p1)}, str(out_dir / "checkpoint.pt"))
    return metrics


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--datasets", nargs="+",
                    default=["bot_v2", "ton_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                    choices=list(REGISTRY))
    pa.add_argument("--seeds",     nargs="+", type=int, default=[42, 43, 47, 45, 46])
    pa.add_argument("--device",    default=None)
    pa.add_argument("--data-root", default=None)
    args = pa.parse_args()

    if args.data_root:
        override_registry_root(args.data_root)
        _dr = Path(args.data_root)
        ADDITIONAL_V2["bot_v2"]["our_graphs"] = _dr / "v2" / "BoT_IoT"      / "graphs_v2_701515"
        ADDITIONAL_V2["ton_v2"]["our_graphs"] = _dr / "v2" / "ToN_IoT"      / "graphs_v2_701515"
        V3_DATASETS["bot_v3"]["our_graphs"]   = _dr / "v3" / "NF_BoT_IoT"   / "graphs_v3_unified"
        V3_DATASETS["cic_v3"]["our_graphs"]   = _dr / "v3" / "NF_CICIDS2018"/ "graphs_v3_unified"
        V3_DATASETS["ton_v3"]["our_graphs"]   = _dr / "v3" / "NF_ToN_IoT"   / "graphs_v3_unified"
        V3_DATASETS["unsw_v3"]["our_graphs"]  = _dr / "v3" / "NF_UNSW"      / "graphs_v3_unified"
        print(f"[data-root] {args.data_root}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        graph_dir = Path(_ALL_DS[ds_key]["our_graphs"])
        n_cls   = N_CLASSES_MC[ds_key]
        ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != "cic_v3" else 0
        print(f"\n{'#'*65}\n  {nice_name} [GraphIDS MC]\n{'#'*65}")
        print(f"  Chargement depuis {graph_dir} ...")
        try:
            graphs = _build_static_graphs(graph_dir, ds_key, n_cls, ben_cls)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  SKIP {ds_key} (build failed): {e}"); continue
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, device, graphs)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  ERROR {ds_key} seed={seed}: {e}")
        import gc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
