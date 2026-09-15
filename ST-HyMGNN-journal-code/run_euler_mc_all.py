# -*- coding: utf-8 -*-
"""
run_euler_mc_all.py
====================
EULER multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Phase 1 : EulerGCN link prediction (inchange, benign-only via label binaire).
Phase 2 : EdgeClassifier(z_dim, n_cls) avec labels td.attack.
cic_v3 : 15 classes → 7 groupes (CIC_V3_GROUPING).

Usage:
    python run_euler_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                               --seeds 42 43 47 45 46
    # Sur Narval:
    python run_euler_mc_all.py --data-root /path/to/data
                               --euler-path /path/to/external/Euler-main/benchmarks
"""
from __future__ import annotations
import argparse, importlib, json, os, sys, time, warnings
from copy import deepcopy
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(__file__))
from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
from adapt.load_our_split import (REGISTRY, override_registry_root,
                                   load_for_euler_mc, BENIGN_ATK, N_CLASSES_MC)

SCRIPT_DIR  = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results"

EULER_HP = dict(
    h_dim=32, z_dim=16, lr=0.01, nratio=1.0, window=60000, chunk=5,
    epochs=200, patience=10,
    clf_lr=5e-4, clf_epochs=100, clf_patience=15, batch=4096,
)
HEAD_INPUT = "node_only"


def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def _import_euler(ext_path):
    sys.path.insert(0, ext_path)
    return importlib.import_module("models.euler_serial").EulerGCN


# ── SnapMC : label = attack type, ben_src/ben_dst depuis label binaire ─────────

class SnapMC:
    __slots__ = ["src", "dst", "msg", "label", "ben_src", "ben_dst"]

    def __init__(self, src, dst, msg, atk_lbl, bin_lbl):
        self.src = src; self.dst = dst
        self.msg = msg if isinstance(msg, torch.Tensor) else torch.FloatTensor(msg)
        self.label = atk_lbl if isinstance(atk_lbl, np.ndarray) else atk_lbl
        b = bin_lbl == 0  # benign depuis label binaire
        self.ben_src = src[b]; self.ben_dst = dst[b]

    def ei_all(self):
        return torch.tensor(np.stack([self.src, self.dst]), dtype=torch.long)

    def ei_enc(self):
        if len(self.ben_src):
            return torch.tensor(np.stack([self.ben_src, self.ben_dst]), dtype=torch.long)
        return self.ei_all()

    def x(self, N):
        fd = self.msg.shape[1]
        acc = torch.zeros(N, fd); cnt = torch.zeros(N, 1)
        for arr in [self.src, self.dst]:
            t = torch.as_tensor(arr, dtype=torch.long)
            acc.scatter_add_(0, t.unsqueeze(1).expand(-1, fd), self.msg)
            cnt.scatter_add_(0, t.unsqueeze(1), torch.ones(len(t), 1))
        return acc / cnt.clamp(min=1)


def snaps_from_raw(raw_snaps):
    return [SnapMC(s, d, m, atk, bn) for (s, d, m, atk, bn) in raw_snaps]


def cap_snaps(snaps, max_snaps: int):
    if max_snaps and max_snaps > 0:
        return snaps[:max_snaps]
    return snaps


def neg_sample(ei, n, N):
    s = np.random.randint(0, N, n * 3); d = np.random.randint(0, N, n * 3)
    m = s != d; s, d = s[m], d[m]
    return torch.tensor(np.stack([s[:n], d[:n]]), dtype=torch.long)


def train_epoch(model, opt, snaps, N, nratio, chunk):
    model.train(); h0 = None; total = 0.0; cnt = 0
    for start in range(0, len(snaps), chunk):
        opt.zero_grad()
        batch = snaps[start: start + chunk]
        c_xs  = [s.x(N) for s in batch]
        c_enc = [s.ei_enc() for s in batch]
        mask_fn = lambda t, c=c_enc: c[t]
        zs, h_new = model(c_xs, c_enc, mask_fn, h_0=h0, include_h=True)
        h0 = h_new.detach()
        ts_list, fs_list = [], []
        for i, enc in enumerate(c_enc):
            n_pos = enc.shape[1]
            if n_pos == 0: continue
            neg = neg_sample(enc, max(1, int(n_pos * nratio)), N)
            ts_list.append((enc[0], enc[1])); fs_list.append((neg[0], neg[1]))
        if ts_list:
            valid_z = [zs[i] for i in range(len(c_enc)) if c_enc[i].shape[1] > 0]
            loss = model.loss_fn(ts_list, fs_list, valid_z)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step(); total += loss.item(); cnt += 1
    return total / max(cnt, 1)


@torch.no_grad()
def collect_embeddings_mc(model, snaps, N, h0, chunk, head_input="node_only"):
    model.eval(); all_emb = []; all_lbl = []; h = h0
    for start in range(0, len(snaps), chunk):
        batch = snaps[start: start + chunk]
        c_xs  = [s.x(N) for s in batch]
        c_enc = [s.ei_enc() for s in batch]
        mask_fn = lambda t, c=c_enc: c[t]
        zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
        for t, snap in enumerate(batch):
            ei  = snap.ei_all()
            z   = zs[t].detach()
            edge_ctx = z[ei[0]] * z[ei[1]]
            if head_input == "node_flow":
                emb = torch.cat([edge_ctx, snap.msg], dim=-1).numpy()
            else:
                emb = edge_ctx.numpy()
            all_emb.append(emb)
            all_lbl.append(snap.label)
    out_dim = EULER_HP["z_dim"]
    if head_input == "node_flow":
        out_dim += (snaps[0].msg.shape[1] if snaps else 0)
    return (np.concatenate(all_emb) if all_emb else np.zeros((0, out_dim)),
            np.concatenate(all_lbl) if all_lbl else np.zeros(0, dtype=np.int64),
            h)


@torch.no_grad()
def score_snaps_link(model, snaps, N, h0, chunk):
    model.eval(); all_sc = []; h = h0
    for start in range(0, len(snaps), chunk):
        batch = snaps[start: start + chunk]
        c_xs  = [s.x(N) for s in batch]
        c_enc = [s.ei_enc() for s in batch]
        mask_fn = lambda t, c=c_enc: c[t]
        zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
        for t, snap in enumerate(batch):
            ei = snap.ei_all()
            all_sc.append(model.decode(ei[0], ei[1], zs[t]))
    return all_sc, h


class EdgeClassifier(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        hidden = max(16, in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_cls))

    def forward(self, z):
        return self.net(z)


def run_one(ds_key, nice_name, seed, tr_snaps, val_snaps, te_snaps, N, n_cls, EulerGCN):
    print(f"\n{'='*60}")
    print(f"  EULER MC — {nice_name}  (seed={seed})  n_cls={n_cls}")
    print(f"{'='*60}")
    set_seed(seed)
    ben_cls = BENIGN_ATK[ds_key] if ds_key != "cic_v3" else 0

    x_dim = tr_snaps[0].msg.shape[1] if tr_snaps else 41
    model = EulerGCN(x_dim=x_dim, h_dim=EULER_HP["h_dim"], z_dim=EULER_HP["z_dim"],
                     gru_hidden_units=1, dynamic_feats=True, use_w=True)
    opt   = Adam(model.parameters(), lr=EULER_HP["lr"], weight_decay=1e-5)
    chunk = EULER_HP["chunk"]

    # Phase 1 : link prediction (inchange)
    print(f"  Phase 1: EULER link prediction ({EULER_HP['epochs']} ep)...")
    best_auc = -1.0; best_state = None; no_imp = 0

    for ep in range(1, EULER_HP["epochs"] + 1):
        loss = train_epoch(model, opt, tr_snaps, N, EULER_HP["nratio"], chunk)
        if ep % 10 == 0 or ep == 1:
            va_sc, _ = score_snaps_link(model, val_snaps, N, None, chunk)
            # utilise label binaire implicite (ben_src/ben_dst) pour AUC
            va_bin = np.concatenate([s.label != ben_cls for s in val_snaps]).astype(int)
            sc_cat = np.concatenate([s.numpy() for s in va_sc])
            try:
                val_auc = roc_auc_score(va_bin, 1.0 - sc_cat)
                if val_auc < 0.5: val_auc = 1.0 - val_auc
            except: val_auc = 0.0
            if val_auc > best_auc:
                best_auc = val_auc; best_state = deepcopy(model.state_dict()); no_imp = 0
            else:
                no_imp += 1
            print(f"  [p1 ep{ep:3d}] loss={loss:.4f}  val_AUC={val_auc:.4f}", flush=True)
            if no_imp >= EULER_HP["patience"]: break

    model.load_state_dict(best_state or deepcopy(model.state_dict()))
    model.eval()

    print("  Collecting embeddings (MC labels)...")
    tr_emb, tr_lbl, h_tr  = collect_embeddings_mc(model, tr_snaps, N, None, chunk, HEAD_INPUT)
    val_emb, val_lbl, h_val = collect_embeddings_mc(model, val_snaps, N, h_tr, chunk, HEAD_INPUT)

    # Phase 2 : EdgeClassifier MC
    print(f"\n  Phase 2: EdgeClassifier MC ({n_cls} classes)...")
    _w  = compute_class_weight("balanced", classes=np.arange(n_cls), y=tr_lbl)
    cw  = torch.FloatTensor(_w.astype(np.float32))

    clf      = EdgeClassifier(tr_emb.shape[1], n_cls)
    clf_opt  = Adam(clf.parameters(), lr=EULER_HP["clf_lr"], weight_decay=1e-4)
    clf_loss = nn.CrossEntropyLoss(weight=cw)

    tr_emb_t  = torch.FloatTensor(tr_emb)
    tr_lbl_t  = torch.LongTensor(tr_lbl)
    val_emb_t = torch.FloatTensor(val_emb)

    best_vf1 = -1.0; best_clf_sd = None; clf_history = []; no_imp_clf = 0

    for ep in range(1, EULER_HP["clf_epochs"] + 1):
        clf.train(); ep_loss = 0.0; n_b = 0
        perm = torch.randperm(len(tr_emb))
        for i in range(0, len(tr_emb), EULER_HP["batch"]):
            bidx = perm[i: i + EULER_HP["batch"]]
            clf_opt.zero_grad()
            loss = clf_loss(clf(tr_emb_t[bidx]), tr_lbl_t[bidx])
            loss.backward(); clf_opt.step()
            ep_loss += loss.item(); n_b += 1
        clf.eval()
        with torch.no_grad():
            vp = clf(val_emb_t).argmax(1).numpy()
        vf1 = float(f1_score(val_lbl, vp, average="macro", zero_division=0))
        clf_history.append({"epoch": ep, "loss": ep_loss / max(n_b, 1), "val_macro_f1": vf1})
        if vf1 > best_vf1:
            best_vf1 = vf1; best_clf_sd = deepcopy(clf.state_dict()); no_imp_clf = 0
        else:
            no_imp_clf += 1
            if no_imp_clf >= EULER_HP["clf_patience"]: break
        if ep % 10 == 0 or ep == 1:
            print(f"  [clf ep{ep:3d}] loss={ep_loss/max(n_b,1):.4f}  val_F1={vf1:.4f}", flush=True)

    clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
    clf.eval()

    te_emb, te_lbl, _ = collect_embeddings_mc(model, te_snaps, N, h_val, chunk, HEAD_INPUT)
    te_emb_t = torch.FloatTensor(te_emb)
    with torch.no_grad():
        te_logits = clf(te_emb_t)
        te_proba  = torch.softmax(te_logits, dim=-1).numpy()
        te_pred   = te_logits.argmax(1).numpy()

    metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": "euler_mc",
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "best_val_macro_f1": float(best_vf1), "hp": EULER_HP,
                    "method_family": "Euler",
                    "fairness_mode": f"adapted_temporal_{HEAD_INPUT}",
                    "head_input": HEAD_INPUT,
                    "adaptation": ("Euler temporal endpoint context is evaluated with a downstream edge classifier using [z_src * z_dst] only."
                                   if HEAD_INPUT == "node_only" else
                                   "Euler temporal endpoint context is evaluated with a downstream edge classifier using [z_src * z_dst, flow_features].")})
    print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1',0):.4f}")

    grp = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    out_dir = RESULTS_DIR / grp / ds_short / "euler_mc" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    np.savez_compressed(str(out_dir / "predictions.npz"),
                        y_pred=te_pred, y_true=te_lbl,
                        y_score=te_proba, embeddings=te_emb)
    torch.save({"euler_model": best_state, "clf_model": best_clf_sd,
                "seed": seed, "hp": EULER_HP}, str(out_dir / "checkpoint.pt"))
    save_loss_curve(clf_history, str(out_dir / "clf_loss.png"),
                    val_key="val_macro_f1", title=f"EULER-mc {nice_name} seed={seed}")
    return metrics


def main():
    global HEAD_INPUT
    pa = argparse.ArgumentParser()
    pa.add_argument("--datasets", nargs="+",
                    default=["bot_v2", "ton_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                    choices=list(REGISTRY))
    pa.add_argument("--seeds",       nargs="+", type=int, default=[42, 43, 47, 45, 46])
    pa.add_argument("--device",      default=None)
    pa.add_argument("--data-root",   default=None)
    pa.add_argument("--euler-path",  default=None)
    pa.add_argument("--window-ms", type=int, default=60000,
                    help="Temporal slicing window. V2 row-order timestamps use 1000 ms per flow; 60000 ~= 60 flows/snapshot.")
    pa.add_argument("--epochs", type=int, default=None)
    pa.add_argument("--patience", type=int, default=None)
    pa.add_argument("--clf-epochs", type=int, default=None)
    pa.add_argument("--clf-patience", type=int, default=None)
    pa.add_argument("--chunk", type=int, default=None)
    pa.add_argument("--max-train-snapshots", type=int, default=0)
    pa.add_argument("--max-val-snapshots", type=int, default=0)
    pa.add_argument("--max-test-snapshots", type=int, default=0)
    pa.add_argument("--head-input", choices=["node_only", "node_flow"], default="node_only",
                    help="node_only is the fair protocol; node_flow reproduces the stronger edge-aware adaptation.")
    args = pa.parse_args()

    HEAD_INPUT = args.head_input
    if args.data_root:
        override_registry_root(args.data_root)
    EULER_HP["window"] = int(args.window_ms)
    if args.epochs is not None: EULER_HP["epochs"] = int(args.epochs)
    if args.patience is not None: EULER_HP["patience"] = int(args.patience)
    if args.clf_epochs is not None: EULER_HP["clf_epochs"] = int(args.clf_epochs)
    if args.clf_patience is not None: EULER_HP["clf_patience"] = int(args.clf_patience)
    if args.chunk is not None: EULER_HP["chunk"] = int(args.chunk)

    euler_path = args.euler_path or os.environ.get(
        "EULER_PATH", "external/Euler-main/benchmarks")
    EulerGCN = _import_euler(euler_path)
    print(f"[Euler] importe depuis {euler_path}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        print(f"\n{'#'*65}\n  {nice_name} [MC]\n{'#'*65}")
        raw_snaps_tr, raw_snaps_va, raw_snaps_te, N, n_cls = load_for_euler_mc(ds_key, window=args.window_ms)
        tr_snaps  = snaps_from_raw(raw_snaps_tr)
        val_snaps = snaps_from_raw(raw_snaps_va)
        te_snaps  = snaps_from_raw(raw_snaps_te)
        tr_snaps = cap_snaps(tr_snaps, args.max_train_snapshots)
        val_snaps = cap_snaps(val_snaps, args.max_val_snapshots)
        te_snaps = cap_snaps(te_snaps, args.max_test_snapshots)
        print(f"  N={N:,}  snaps train={len(tr_snaps)} val={len(val_snaps)} test={len(te_snaps)}")
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed,
                        tr_snaps, val_snaps, te_snaps, N, n_cls, EulerGCN)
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
