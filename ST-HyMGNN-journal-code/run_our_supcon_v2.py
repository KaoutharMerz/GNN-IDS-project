# -*- coding: utf-8 -*-
"""
run_our_supcon_v2.py
Lance notre modele SupCon sur les 4 datasets NF v2 (split 80/5/15).
Meme architecture que run_our_supcon_v3.py, paths v2.

Usage:
    python run_our_supcon_v2.py [--datasets bot cic ton unsw] [--seed 42]
"""
import argparse, json, os, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "our_model"))
from ours_model import OursModel, SupConHNM, augment_edge_attr

_DATA_ROOT = os.environ.get("GRAPHIDS_DATA_ROOT", os.path.join(os.path.dirname(__file__), "data"))
GRAPH_DIRS = {
    "bot":  os.path.join(_DATA_ROOT, "v2", "BoT_IoT", "graphs_v2_701515"),
    "cic":  os.path.join(_DATA_ROOT, "v2", "CICIDS", "graphs_v2_701515"),
    "ton":  os.path.join(_DATA_ROOT, "v2", "ToN_IoT", "graphs_v2_701515"),
    "unsw": os.path.join(_DATA_ROOT, "v2", "UNSW", "graphs_v2_701515"),
}
NICE = {
    "bot":  "NF-BoT-IoT-v2",
    "cic":  "NF-CICIDS-v2",
    "ton":  "NF-ToN-IoT-v2",
    "unsw": "NF-UNSW-NB15-v2",
}
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CKPT_DIR    = os.path.join(os.path.dirname(__file__), "checkpoints_supcon_v2")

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


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def load_graphs(graph_dir, split):
    path = os.path.join(graph_dir, f"{split}_graphs.pt")
    return torch.load(path, weights_only=False, map_location="cpu")


def limit_graphs_for_smoke(graphs, max_graphs, seed, split_name):
    if max_graphs is None or max_graphs <= 0 or max_graphs >= len(graphs):
        return graphs
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(graphs), size=max_graphs, replace=False).tolist())
    print(f"  [local cap] {split_name}: using {len(idx)}/{len(graphs)} graphs")
    return [graphs[i] for i in idx]


def run_one(ds_key, args, device):
    graph_dir = GRAPH_DIRS[ds_key]
    method = args.out_method or ("our_supcon" if args.ablation == "full" else f"our_supcon_ablate_{args.ablation}")
    model_ablation = "full" if args.ablation == "no_hnm" else args.ablation
    hard_neg_topk = 0 if args.ablation == "no_hnm" else args.hard_neg_topk
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_name = f"supcon_{ds_key}_seed{args.seed}.pt" if method == "our_supcon" and args.ablation == "full" else f"supcon_{ds_key}_{method}_seed{args.seed}.pt"
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

    print(f"\n{'='*60}")
    print(f"  SupCon on {NICE[ds_key]}  (seed={args.seed})")
    print(f"  method={method}  ablation={args.ablation}")
    print(f"{'='*60}")
    set_seed(args.seed)

    print("  Loading graphs...", flush=True)
    train_graphs = load_graphs(graph_dir, "train")
    val_graphs   = load_graphs(graph_dir, "val")
    test_graphs  = load_graphs(graph_dir, "test")
    train_graphs = limit_graphs_for_smoke(train_graphs, args.max_train_graphs, args.seed + 1000, "train")
    val_graphs   = limit_graphs_for_smoke(val_graphs,   args.max_val_graphs,   args.seed + 2000, "val")
    test_graphs  = limit_graphs_for_smoke(test_graphs,  args.max_test_graphs,  args.seed + 3000, "test")
    print(f"  Train: {len(train_graphs)} | Val: {len(val_graphs)} | Test: {len(test_graphs)}")

    edge_dim = train_graphs[0].edge_attr.shape[1]   # 41 for v2
    print(f"  edge_dim={edge_dim}")

    model = OursModel(msg_dim=edge_dim, hidden=args.hidden, mode="ssl", ablation=model_ablation).to(device)
    supcon_loss = SupConHNM(temperature=args.temperature, hard_neg_topk=hard_neg_topk)

    # ── Pretraining ────────────────────────────────────────────────────
    start_epoch = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        model.load_state_dict(ck["model"])
        start_epoch = ck.get("epoch", args.pretrain_epochs)
        print(f"  Loaded checkpoint epoch {start_epoch}")

    _t_pretrain_start = time.perf_counter()
    if start_epoch < args.pretrain_epochs:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.pretrain_epochs, eta_min=1e-5)
        for _ in range(start_epoch):
            scheduler.step()

        best_loss = float("inf"); patience_cnt = 0
        print(f"  Pretraining {args.pretrain_epochs} epochs...")
        for epoch in range(start_epoch + 1, args.pretrain_epochs + 1):
            model.train(); total_loss = 0.0; n_batches = 0
            for i in torch.randperm(len(train_graphs)):
                g = train_graphs[i.item()].to(device)
                if g.edge_index.size(1) < 4: continue
                try:
                    model.reset_memory()
                    _, z1 = model(g)
                    g2 = g.clone()
                    g2.edge_attr = augment_edge_attr(g.edge_attr, mask_ratio=0.15)
                    model.detach_memory()
                    _, z2 = model(g2)
                    # Exclure y=-1 et binariser comme v3
                    valid_mask = (g.y >= 0).to(device)
                    if valid_mask.sum() < 4: continue
                    labels_g = (g.y[valid_mask] > 0).long().to(device)
                    loss = supcon_loss(z1[valid_mask], z2[valid_mask], labels_g)
                    if torch.isnan(loss): continue
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); total_loss += loss.item(); n_batches += 1
                    model.detach_memory()
                except Exception: model.reset_memory(); continue
            scheduler.step()
            avg = total_loss / max(n_batches, 1)
            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>3}/{args.pretrain_epochs}  loss={avg:.4f}  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
            if epoch % 10 == 0:
                torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
            if avg < best_loss: best_loss = avg; patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= args.pretrain_patience:
                    print(f"  Early stop epoch {epoch}")
                    break
        torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
        print("  Pretraining done.")
    else:
        print("  Skipping pretraining (checkpoint found).")
    args._pretrain_time_s = time.perf_counter() - _t_pretrain_start

    # ── Extract embeddings ─────────────────────────────────────────────
    model.eval()
    print("  Extracting embeddings...")

    def extract(graphs):
        embs, ys = [], []
        model.reset_memory()
        with torch.no_grad():
            for g in graphs:
                g = g.to(device)
                if g.edge_index.size(1) < 2: continue
                emb, _ = model(g)
                embs.append(emb.cpu()); ys.append(g.y.cpu())
                model.detach_memory()
        return torch.cat(embs), torch.cat(ys)

    X_tr, y_tr = extract(train_graphs)
    X_va, y_va = extract(val_graphs)
    X_te, y_te = extract(test_graphs)
    # Exclure background (y=-1) puis binariser — meme 700K flows que GraphIDS/DIDS
    tr_m = (y_tr >= 0); X_tr, y_tr = X_tr[tr_m], (y_tr[tr_m] > 0).long()
    va_m = (y_va >= 0); X_va, y_va = X_va[va_m], (y_va[va_m] > 0).long()
    te_m = (y_te >= 0); X_te, y_te = X_te[te_m], (y_te[te_m] > 0).long()
    print(f"  Emb shapes: train={X_tr.shape} val={X_va.shape} test={X_te.shape}")

    # ── Binary head ────────────────────────────────────────────────────
    head = nn.Sequential(
        nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(args.hidden // 2, 2),
    ).to(device)
    head_opt = torch.optim.Adam(head.parameters(), lr=args.head_lr, weight_decay=1e-4)
    n_pos = y_tr.sum().item(); n_neg = len(y_tr) - n_pos
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, n_neg / max(n_pos, 1)], device=device))
    loader = DataLoader(torch.utils.data.TensorDataset(X_tr, y_tr), batch_size=4096, shuffle=True)
    best_vf1 = 0.0; best_sd = None; patience_h = 0
    print(f"  Training head {args.head_epochs} epochs...")
    for ep in range(1, args.head_epochs + 1):
        head.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            head_opt.zero_grad(); criterion(head(xb), yb).backward(); head_opt.step()
        head.eval()
        with torch.no_grad():
            vp = head(X_va.to(device)).argmax(1).cpu()
        vf1 = f1_score(y_va, vp, average="macro", zero_division=0)
        if vf1 > best_vf1: best_vf1 = vf1; best_sd = {k: v.clone() for k, v in head.state_dict().items()}; patience_h = 0
        else:
            patience_h += 1
            if patience_h >= args.head_patience:
                print(f"  Head early stop ep {ep}  best_vf1={best_vf1:.4f}"); break
    if best_sd: head.load_state_dict(best_sd)

    # ── Evaluation ─────────────────────────────────────────────────────
    print("  Evaluating...")
    head.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = head(X_te.to(device))
        proba  = torch.softmax(logits, 1)[:, 1].cpu().numpy()
        preds  = logits.argmax(1).cpu().numpy()
    pred_time = time.perf_counter() - t0
    y_np = y_te.numpy()
    f1m  = f1_score(y_np, preds, average="macro",    zero_division=0)
    f1b  = f1_score(y_np, preds, average="binary",   zero_division=0)
    f1w  = f1_score(y_np, preds, average="weighted", zero_division=0)
    pr   = average_precision_score(y_np, proba)
    try:    roc = roc_auc_score(y_np, proba)
    except: roc = float("nan")
    from sklearn.metrics import (precision_recall_fscore_support, matthews_corrcoef,
                                  accuracy_score, confusion_matrix)
    import math
    p0, r0, f0, _ = precision_recall_fscore_support(y_np, preds, labels=[0], zero_division=0)
    p1, r1, f1c, _ = precision_recall_fscore_support(y_np, preds, labels=[1], zero_division=0)
    acc = accuracy_score(y_np, preds)
    tn, fp, fn, tp = confusion_matrix(y_np, preds, labels=[0, 1]).ravel()
    far   = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    sens  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec  = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    gmean = math.sqrt(sens * spec)
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    emb_np = X_te.numpy()
    try:    sil = float(silhouette_score(emb_np[:5000], y_np[:5000]))
    except: sil = float("nan")
    try:    dbi = float(davies_bouldin_score(emb_np, y_np))
    except: dbi = float("nan")
    try:    chi = float(calinski_harabasz_score(emb_np, y_np))
    except: chi = float("nan")

    metrics = {
        "dataset": NICE[ds_key], "seed": args.seed, "model": method,
        "ablation": args.ablation,
        "split": "70/15/15", "version": "v2",
        "accuracy": float(acc),
        "f1_macro": float(f1m), "f1_binary": float(f1b), "f1_weighted": float(f1w),
        "macro_f1": float(f1m), "weighted_f1": float(f1w),
        "mcc": float(matthews_corrcoef(y_np, preds)),
        "auprc_global": float(pr), "auprc": float(pr), "roc_auc": float(roc),
        "far": float(far), "gmean": float(gmean),
        "pred_time_s": float(pred_time),
        "pretrain_time_s": float(getattr(args, "_pretrain_time_s", 0.0)),
        "n_test": int(len(y_np)), "n_attack": int(y_np.sum()),
        "n_benign": int(len(y_np) - y_np.sum()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "silhouette": sil, "dbi": dbi, "chi": chi,
        "per_class": {
            "0": {"precision": float(p0[0]), "recall": float(r0[0]), "f1": float(f0[0])},
            "1": {"precision": float(p1[0]), "recall": float(r1[0]), "f1": float(f1c[0])},
        },
    }
    struct_dir = os.path.join(RESULTS_DIR, "v2", ds_key, method, f"seed{args.seed}")
    os.makedirs(struct_dir, exist_ok=True)
    with open(os.path.join(struct_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    # Predictions + embeddings + logits
    np.savez_compressed(os.path.join(struct_dir, "predictions.npz"),
                        y_true=y_np, y_pred=preds, y_proba=proba,
                        logits=logits.cpu().numpy(), embeddings=emb_np)
    # Checkpoint
    import shutil as _sh
    if os.path.exists(ckpt_path):
        _sh.copy2(ckpt_path, os.path.join(struct_dir, "checkpoint.pt"))
    # Plots
    from utils.plots import save_all_plots
    save_all_plots(os.path.join(struct_dir, "plots"), y_np, preds,
                   np.stack([1-proba, proba], axis=1),
                   embeddings=emb_np,
                   title_prefix=f"{NICE[ds_key]} {method} seed{args.seed}",
                   do_tsne=True)
    print(f"\n  Results {NICE[ds_key]}:")
    print(f"    F1-macro={f1m:.4f}  F1-binary={f1b:.4f}  PR-AUC={pr:.4f}  ROC-AUC={roc:.4f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Our SupCon model on NF v2 (split 70/15/15)")
    parser.add_argument("--datasets", nargs="+", default=["bot", "ton"],
                        choices=["bot", "cic", "ton", "unsw"])
    parser.add_argument("--seed",              type=int,   default=42)
    parser.add_argument("--data-root",         type=str,   default=None,
                        help="Path to the prepared data root.")
    parser.add_argument("--hidden",            type=int,   default=128)
    parser.add_argument("--pretrain-epochs",   type=int,   default=50)
    parser.add_argument("--pretrain-patience", type=int,   default=15)
    parser.add_argument("--pretrain-lr",       type=float, default=3e-4)
    parser.add_argument("--temperature",       type=float, default=0.1)
    parser.add_argument("--hard-neg-topk",     type=int,   default=256)
    parser.add_argument("--ablation",          choices=ABLATION_CHOICES, default="full")
    parser.add_argument("--out-method",        type=str, default=None,
                        help="Results subfolder/model name. Defaults to our_supcon or our_supcon_ablate_<ablation>.")
    parser.add_argument("--head-epochs",       type=int,   default=100)
    parser.add_argument("--head-patience",     type=int,   default=20)
    parser.add_argument("--head-lr",           type=float, default=5e-4)
    parser.add_argument("--device",            type=str,   default=None)
    parser.add_argument("--max-train-graphs",  type=int, default=None,
                        help="Local ablation/smoke: cap train snapshots; default uses all graphs.")
    parser.add_argument("--max-val-graphs",    type=int, default=None,
                        help="Local ablation/smoke: cap val snapshots; default uses all graphs.")
    parser.add_argument("--max-test-graphs",   type=int, default=None,
                        help="Local ablation/smoke: cap test snapshots; default uses all graphs.")
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    if args.data_root:
        global GRAPH_DIRS
        GRAPH_DIRS = {
            "bot":  os.path.join(args.data_root, "v2", "BoT_IoT", "graphs_v2_701515"),
            "ton":  os.path.join(args.data_root, "v2", "ToN_IoT", "graphs_v2_701515"),
            "cic":  os.path.join(args.data_root, "v2", "CICIDS",  "graphs_v2_701515"),
            "unsw": os.path.join(args.data_root, "v2", "UNSW",    "graphs_v2_701515"),
        }
        print(f"[data-root] {args.data_root}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}
    had_errors = False
    for ds_key in args.datasets:
        try:
            all_results[ds_key] = run_one(ds_key, args, device)
        except Exception as e:
            import traceback; traceback.print_exc()
            all_results[ds_key] = {"error": str(e)}
            had_errors = True
    summary_method = args.out_method or ("our_supcon" if args.ablation == "full" else f"our_supcon_ablate_{args.ablation}")
    out = os.path.join(RESULTS_DIR, f"{summary_method}_v2_seed{args.seed}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nSaved -> {out}")
    print("\n" + "="*65)
    print(f"{'Dataset':<22} {'F1-macro':>10} {'PR-AUC':>10} {'ROC-AUC':>10}")
    print("="*65)
    for k, m in all_results.items():
        if "error" in m: print(f"  {NICE.get(k,k):<20}  ERROR")
        else: print(f"  {m['dataset']:<20}  {m['f1_macro']:>10.4f}  {m['auprc_global']:>10.4f}  {m['roc_auc']:>10.4f}")
    print("="*65)
    if had_errors:
        raise SystemExit("SupCon v2 finished with at least one failed dataset; see the log above.")

if __name__ == "__main__":
    main()
