# -*- coding: utf-8 -*-
"""
run_our_supcon_v3.py
Lance notre modele SupCon (DualChannelSpatialGNN + THAM-Lite + SupConHNM)
sur les 4 datasets NF v3, meme split chronologique 70/15/15 que GraphIDS.

Pipeline :
  1. Charge les snapshots 60s (train_graphs.pt / val_graphs.pt / test_graphs.pt)
  2. Pretraining SupCon (OursModel + SupConHNM, avec labels supervises)
  3. Head supervisee binaire (backbone gele)
  4. Evaluation complète : F1-macro/weighted, MCC, AUPRC, ROC-AUC, FDR,
     Silhouette, DBI, CHI, IDR, confusion matrix, rapport de classification
  5. Sauvegarde logits (.npz), metriques (.json), plots (PNG), rapport texte

Structure de sortie :
  results/v3/{dataset}/our_supcon/seed{seed}/
    metrics.json
    predictions.npz   # logits, probas, preds, y_true
    plots/
      confusion_matrix.png
      roc_curve.png
      pr_curve.png
      clf_report.txt

Usage:
    python run_our_supcon_v3.py [--datasets bot cic ton unsw] [--seed 42]
    python run_our_supcon_v3.py --datasets cic --pretrain-epochs 30
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

# ── nos modules ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "our_model"))
sys.path.insert(0, SCRIPT_DIR)

from ours_model import OursModel, SupConHNM, augment_edge_attr
from utils.metrics_full import (
    compute_all_metrics, compute_embedding_metrics,
    save_predictions, save_metrics_json, print_metrics_summary,
)
from utils.plots import save_all_plots

# ── chemins datasets ─────────────────────────────────────────────────────────
_DATA_ROOT = os.environ.get("GRAPHIDS_DATA_ROOT", os.path.join(SCRIPT_DIR, "data"))
GRAPH_DIRS = {
    "bot":  os.path.join(_DATA_ROOT, "v3", "NF_BoT_IoT", "graphs_v3_unified"),
    "cic":  os.path.join(_DATA_ROOT, "v3", "NF_CICIDS2018", "graphs_v3_unified"),
    "ton":  os.path.join(_DATA_ROOT, "v3", "NF_ToN_IoT", "graphs_v3_unified"),
    "unsw": os.path.join(_DATA_ROOT, "v3", "NF_UNSW_NB15", "graphs_v3_unified"),
}
NICE = {
    "bot": "NF-BoT-IoT-v3", "cic": "NF-CICIDS2018-v3",
    "ton": "NF-ToN-IoT-v3", "unsw": "NF-UNSW-NB15-v3",
}
CKPT_DIR = os.path.join(SCRIPT_DIR, "checkpoints_supcon_v3")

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


def make_out_dir(ds_key, seed, method="our_supcon"):
    d = os.path.join(SCRIPT_DIR, "results", "v3", ds_key, method, f"seed{seed}")
    os.makedirs(os.path.join(d, "plots"), exist_ok=True)
    return d


def compact_graph(g):
    """Supprime les noeuds isoles (pas dans edge_index) pour accelerer le GNN.
    CIC a 20914 noeuds/graph mais seulement ~241 edges → sans ca, 571x plus lent que bot.
    """
    if g.edge_index.size(1) == 0:
        return g
    unique_nodes, new_edge_index = g.edge_index.unique(return_inverse=False), None
    # remap edge_index to contiguous node indices
    unique_nodes = g.edge_index.reshape(-1).unique()
    n_new = unique_nodes.size(0)
    if n_new >= g.num_nodes:
        return g  # deja compact
    mapping = torch.full((g.num_nodes,), -1, dtype=torch.long)
    mapping[unique_nodes] = torch.arange(n_new)
    g2 = g.__copy__()
    g2.edge_index = mapping[g.edge_index]
    g2.num_nodes = n_new
    return g2


def load_graphs(graph_dir, split):
    path = os.path.join(graph_dir, f"{split}_graphs.pt")
    graphs = torch.load(path, weights_only=False, map_location="cpu")
    return [compact_graph(g) for g in graphs]


def limit_graphs_for_smoke(graphs, max_graphs, seed, split_name):
    if max_graphs is None or max_graphs <= 0 or max_graphs >= len(graphs):
        return graphs
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(graphs), size=max_graphs, replace=False).tolist())
    print(f"  [local cap] {split_name}: using {len(idx)}/{len(graphs)} graphs")
    return [graphs[i] for i in idx]


def extract_embeddings(model, graphs, device):
    """Passe tous les snapshots en inference, retourne emb + labels."""
    embs, ys = [], []
    model.eval()
    model.reset_memory()
    with torch.no_grad():
        for g in graphs:
            g = g.to(device)
            if g.edge_index.size(1) < 2:
                continue
            emb, _ = model(g)
            embs.append(emb.cpu())
            ys.append(g.y.cpu())
            model.detach_memory()
    if not embs:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    return torch.cat(embs), torch.cat(ys)


def run_one(ds_key, args, device, train_graphs=None, val_graphs=None, test_graphs=None):
    """
    train/val/test_graphs peuvent etre passes pre-charges (evite reload pour chaque seed).
    Si None, ils sont charges depuis disque.
    """
    graph_dir = GRAPH_DIRS[ds_key]
    method = args.out_method or ("our_supcon" if args.ablation == "full" else f"our_supcon_ablate_{args.ablation}")
    model_ablation = "full" if args.ablation == "no_hnm" else args.ablation
    hard_neg_topk = 0 if args.ablation == "no_hnm" else args.hard_neg_topk
    out_dir   = make_out_dir(ds_key, args.seed, method)
    ckpt_name = f"supcon_{ds_key}_seed{args.seed}.pt" if method == "our_supcon" and args.ablation == "full" else f"supcon_{ds_key}_{method}_seed{args.seed}.pt"
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Notre Modele SupCon  |  {NICE[ds_key]}  |  seed={args.seed}")
    print(f"  method={method}  ablation={args.ablation}")
    print(f"{'='*65}")
    set_seed(args.seed)

    if train_graphs is None:
        print("  Chargement des graphs...", flush=True)
        train_graphs = load_graphs(graph_dir, "train")
        val_graphs   = load_graphs(graph_dir, "val")
        test_graphs  = load_graphs(graph_dir, "test")
    print(f"  Train={len(train_graphs)}  Val={len(val_graphs)}  Test={len(test_graphs)}")

    edge_dim = train_graphs[0].edge_attr.shape[1]
    print(f"  edge_dim={edge_dim}  hidden={args.hidden}")

    # ── Modele ──────────────────────────────────────────────────────────────
    model = OursModel(
        msg_dim=edge_dim,
        hidden=args.hidden,
        mode="ssl",
        ablation=model_ablation,
    ).to(device)

    supcon_loss = SupConHNM(
        temperature=args.temperature,
        hard_neg_topk=hard_neg_topk,
    )

    # ── Phase 1 : Pretraining SupCon ────────────────────────────────────────
    t_train_start = time.perf_counter()
    pretrain_log  = []
    start_epoch = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        model.load_state_dict(ck["model"])
        start_epoch = ck.get("epoch", args.pretrain_epochs)
        print(f"  Checkpoint trouve : epoch {start_epoch}", flush=True)

    if start_epoch < args.pretrain_epochs:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.pretrain_epochs, eta_min=1e-5)
        for _ in range(start_epoch):
            scheduler.step()

        best_val_loss = float("inf")
        patience_cnt  = 0

        print(f"  Pretraining SupCon ({args.pretrain_epochs} epochs)...")
        for epoch in range(start_epoch + 1, args.pretrain_epochs + 1):
            model.train()
            total_loss, n_batches = 0.0, 0
            idx = torch.randperm(len(train_graphs))
            for i in idx:
                g = train_graphs[i.item()].to(device)
                if g.edge_index.size(1) < 4:
                    continue
                try:
                    model.reset_memory()
                    _, z1 = model(g)
                    g2 = g.clone()
                    g2.edge_attr = augment_edge_attr(g.edge_attr, mask_ratio=0.15)
                    model.detach_memory()
                    _, z2 = model(g2)

                    # Exclure les edges avec y=-1 (background non-etiquete)
                    valid_mask = (g.y >= 0).to(device)
                    labels_g = (g.y > 0).long().to(device)  # binaire 0/1
                    if valid_mask.sum() < 4:
                        continue
                    z1v = z1[valid_mask]
                    z2v = z2[valid_mask]
                    lg  = labels_g[valid_mask]

                    # Sous-echantillon stratifie (evite [2N×2N] OOM et garde les 2 classes)
                    N = z1v.size(0)
                    if N > args.max_supcon_n:
                        pos_idx = (lg == 1).nonzero(as_tuple=True)[0]
                        neg_idx = (lg == 0).nonzero(as_tuple=True)[0]
                        n_pos = min(len(pos_idx), args.max_supcon_n // 2)
                        n_neg = args.max_supcon_n - n_pos
                        if n_pos > 0 and len(neg_idx) > 0:
                            sp = pos_idx[torch.randperm(len(pos_idx), device=device)[:n_pos]]
                            sn = neg_idx[torch.randperm(len(neg_idx), device=device)[:n_neg]]
                            perm = torch.cat([sp, sn])
                        else:
                            perm = torch.randperm(N, device=device)[:args.max_supcon_n]
                        z1s, z2s, ls = z1v[perm], z2v[perm], lg[perm]
                    else:
                        z1s, z2s, ls = z1v, z2v, lg
                    loss = supcon_loss(z1s, z2s, ls)
                    if torch.isnan(loss):
                        continue
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches  += 1
                    model.detach_memory()
                except Exception:
                    model.reset_memory()
                    continue

            scheduler.step()
            avg_loss = total_loss / max(n_batches, 1)

            pretrain_log.append({"epoch": epoch, "loss": float(avg_loss)})
            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>3}/{args.pretrain_epochs}  "
                      f"loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
            if epoch % 10 == 0:
                torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)

            if avg_loss < best_val_loss:
                best_val_loss = avg_loss; patience_cnt = 0
            else:
                patience_cnt += 1
            if patience_cnt >= args.pretrain_patience:
                print(f"  Early stopping epoch {epoch}")
                break

        torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
        print("  Pretraining termine.")
    else:
        print("  Pretraining ignore (checkpoint present).")
    pretrain_time_s = time.perf_counter() - t_train_start

    # ── Phase 2 : Extraction des embeddings (backbone gele) ─────────────────
    print("  Extraction des embeddings...", flush=True)
    X_train, y_train = extract_embeddings(model, train_graphs, device)
    X_val,   y_val   = extract_embeddings(model, val_graphs,   device)
    X_test,  y_test  = extract_embeddings(model, test_graphs,  device)
    # Exclure background (y=-1) puis binariser — meme 700K flows que GraphIDS/DIDS
    tr_m = (y_train >= 0); X_train, y_train = X_train[tr_m], (y_train[tr_m] > 0).long()
    va_m = (y_val   >= 0); X_val,   y_val   = X_val[va_m],   (y_val[va_m]   > 0).long()
    te_m = (y_test  >= 0); X_test,  y_test  = X_test[te_m],  (y_test[te_m]  > 0).long()
    print(f"  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}")

    # ── Phase 3 : Head binaire supervisee ───────────────────────────────────
    head = nn.Sequential(
        nn.Linear(args.hidden, args.hidden // 2),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(args.hidden // 2, 2),
    ).to(device)

    n_pos = y_train.sum().item()
    n_neg = len(y_train) - n_pos
    pos_w = n_neg / max(n_pos, 1)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_w], device=device, dtype=torch.float32))
    head_opt = torch.optim.Adam(head.parameters(), lr=args.head_lr, weight_decay=1e-4)
    loader   = DataLoader(torch.utils.data.TensorDataset(X_train, y_train),
                          batch_size=4096, shuffle=True)

    best_val_f1  = 0.0
    best_head_sd = None
    patience_h   = 0

    print(f"  Head training ({args.head_epochs} epochs)...", flush=True)
    for ep in range(1, args.head_epochs + 1):
        head.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(head(xb), yb)
            head_opt.zero_grad(); loss.backward(); head_opt.step()
        head.eval()
        with torch.no_grad():
            vp = head(X_val.to(device)).argmax(1).cpu()
        vf1 = f1_score(y_val, vp, average="macro", zero_division=0)
        if vf1 > best_val_f1:
            best_val_f1  = vf1
            best_head_sd = {k: v.clone() for k, v in head.state_dict().items()}
            patience_h   = 0
        else:
            patience_h += 1
        if patience_h >= args.head_patience:
            print(f"  Head early stop ep={ep}  best_val_f1={best_val_f1:.4f}")
            break

    if best_head_sd:
        head.load_state_dict(best_head_sd)

    # ── Phase 4 : Evaluation complete ───────────────────────────────────────
    print("  Evaluation test...", flush=True)
    head.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        test_logits = head(X_test.to(device)).cpu()
        test_proba  = torch.softmax(test_logits, dim=1).numpy()
        test_preds  = test_logits.argmax(1).numpy()
    pred_time = time.perf_counter() - t0

    y_np = y_test.numpy()
    emb_np = X_test.numpy()

    # Toutes les metriques (y compris FDR, silhouette, DBI, CHI, IDR)
    metrics = compute_all_metrics(
        y_true     = y_np,
        y_pred     = test_preds,
        y_proba    = test_proba,
        embeddings = emb_np,
    )
    # Confusion matrix explicite tp/tn/fp/fn
    from sklearn.metrics import confusion_matrix as _cm
    _cmx = _cm(y_np, test_preds, labels=[0, 1])
    tn, fp, fn, tp = int(_cmx[0,0]), int(_cmx[0,1]), int(_cmx[1,0]), int(_cmx[1,1])

    metrics["dataset"]          = NICE[ds_key]
    metrics["seed"]             = int(args.seed)
    metrics["pred_time_s"]      = float(pred_time)
    metrics["pretrain_time_s"]  = float(pretrain_time_s)
    metrics["n_test"]           = int(len(y_np))
    metrics["n_attack"]         = int(y_np.sum())
    metrics["n_benign"]         = int(len(y_np) - y_np.sum())
    metrics["tp"]               = tp
    metrics["tn"]               = tn
    metrics["fp"]               = fp
    metrics["fn"]               = fn
    metrics["model"]            = method
    metrics["ablation"]         = args.ablation
    metrics["split"]            = "70/15/15"
    metrics["version"]          = "v3"

    # ── Sauvegarde ──────────────────────────────────────────────────────────
    save_metrics_json(metrics, os.path.join(out_dir, "metrics.json"))

    # Logits + predictions + embeddings
    np.savez_compressed(
        os.path.join(out_dir, "predictions.npz"),
        y_true     = y_np,
        y_pred     = test_preds,
        y_proba    = test_proba,
        logits     = test_logits.numpy(),
        embeddings = emb_np,
    )

    # Checkpoint backbone dans results/
    import shutil
    if os.path.exists(ckpt_path):
        shutil.copy2(ckpt_path, os.path.join(out_dir, "checkpoint.pt"))

    # Train log (loss history)
    import json as _json
    with open(os.path.join(out_dir, "train_log.json"), "w") as _f:
        _json.dump({"pretrain": pretrain_log}, _f, indent=2)

    # Plots (tsne toujours active)
    save_all_plots(
        out_dir      = os.path.join(out_dir, "plots"),
        y_true       = y_np,
        y_pred       = test_preds,
        y_proba      = test_proba,
        embeddings   = emb_np,
        title_prefix = f"{NICE[ds_key]} SupCon seed{args.seed}",
        do_tsne      = True,
    )

    print_metrics_summary(metrics, method_name=f"SupCon {NICE[ds_key]} seed{args.seed}")
    print(f"  --> Resultats : {out_dir}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Notre SupCon sur NF v3 (split 70/15/15)")
    parser.add_argument("--datasets",        nargs="+", default=["bot", "cic", "ton", "unsw"],
                        choices=["bot", "cic", "ton", "unsw"])
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--seeds",           nargs="+",  type=int, default=None,
                        help="Lancer sur plusieurs seeds (overrides --seed)")
    parser.add_argument("--hidden",          type=int,   default=128)
    parser.add_argument("--pretrain-epochs", type=int,   default=50)
    parser.add_argument("--pretrain-patience",type=int,  default=15)
    parser.add_argument("--pretrain-lr",     type=float, default=3e-4)
    parser.add_argument("--temperature",     type=float, default=0.5,
                        help="Temp SupConHNM (0.5 evite NaN a init, 0.1 apres warmup)")
    parser.add_argument("--hard-neg-topk",   type=int,   default=256)
    parser.add_argument("--ablation",        choices=ABLATION_CHOICES, default="full")
    parser.add_argument("--out-method",      type=str, default=None,
                        help="Results subfolder/model name. Defaults to our_supcon or our_supcon_ablate_<ablation>.")
    parser.add_argument("--max-supcon-n",    type=int,   default=2000,
                        help="Max edges per snapshot for SupCon loss (avoids [2N×2N] OOM)")
    parser.add_argument("--head-epochs",     type=int,   default=100)
    parser.add_argument("--head-patience",   type=int,   default=20)
    parser.add_argument("--head-lr",         type=float, default=5e-4)
    parser.add_argument("--device",          type=str,   default=None)
    parser.add_argument("--data-root",       type=str,   default=None,
                        help="Path to the prepared data root.")
    parser.add_argument("--tsne",            action="store_true",
                        help="Generer plots t-SNE (lent, ~5min par dataset)")
    parser.add_argument("--max-train-graphs", type=int, default=None,
                        help="Local ablation/smoke: cap train snapshots; default uses all graphs.")
    parser.add_argument("--max-val-graphs", type=int, default=None,
                        help="Local ablation/smoke: cap val snapshots; default uses all graphs.")
    parser.add_argument("--max-test-graphs", type=int, default=None,
                        help="Local ablation/smoke: cap test snapshots; default uses all graphs.")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}  |  GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'N/A'}")

    if args.data_root:
        global GRAPH_DIRS
        GRAPH_DIRS = {
            "bot":  os.path.join(args.data_root, "v3", "NF_BoT_IoT",    "graphs_v3_unified"),
            "cic":  os.path.join(args.data_root, "v3", "NF_CICIDS2018", "graphs_v3_unified"),
            "ton":  os.path.join(args.data_root, "v3", "NF_ToN_IoT",    "graphs_v3_unified"),
            "unsw": os.path.join(args.data_root, "v3", "NF_UNSW",       "graphs_v3_unified"),
        }
        print(f"[data-root] {args.data_root}")

    seeds = args.seeds if args.seeds else [args.seed]
    summary = {}

    for ds_key in args.datasets:
        # Charger les graphs UNE FOIS par dataset (pas par seed)
        graph_dir = GRAPH_DIRS[ds_key]
        print(f"\n[Chargement {NICE[ds_key]}...]", flush=True)
        t0_load = time.perf_counter()
        train_g = load_graphs(graph_dir, "train")
        val_g   = load_graphs(graph_dir, "val")
        test_g  = load_graphs(graph_dir, "test")
        train_g = limit_graphs_for_smoke(train_g, args.max_train_graphs, 1000 + len(ds_key), "train")
        val_g   = limit_graphs_for_smoke(val_g,   args.max_val_graphs,   2000 + len(ds_key), "val")
        test_g  = limit_graphs_for_smoke(test_g,  args.max_test_graphs,  3000 + len(ds_key), "test")
        print(f"  Chargement OK en {time.perf_counter()-t0_load:.1f}s  "
              f"Train={len(train_g)} Val={len(val_g)} Test={len(test_g)}", flush=True)

        for seed in seeds:
            args.seed = seed
            key = f"{ds_key}_seed{seed}"
            try:
                m = run_one(ds_key, args, device,
                            train_graphs=train_g, val_graphs=val_g, test_graphs=test_g)
                summary[key] = m
            except Exception as e:
                import traceback
                print(f"\nERROR [{key}]: {e}")
                traceback.print_exc()
                summary[key] = {"error": str(e)}

        # Liberer la memoire des graphs avant de passer au dataset suivant
        del train_g, val_g, test_g
        import gc; gc.collect()

    # Tableau recapitulatif
    print(f"\n{'='*85}")
    print(f"{'Dataset':<22} {'Seed':>4} {'F1-macro':>10} {'F1-w':>8} {'MCC':>8} "
          f"{'ROC-AUC':>9} {'AUPRC':>8} {'Silhouette':>11}")
    print("="*85)
    for key, m in summary.items():
        if "error" in m:
            print(f"  {key:<30}  ERROR: {m['error'][:40]}")
        else:
            print(f"  {m.get('dataset','?'):<20} {m.get('seed',0):>4}  "
                  f"{m.get('f1_macro',0):>10.4f}  {m.get('f1_weighted',0):>8.4f}  "
                  f"{m.get('mcc',0):>8.4f}  {m.get('roc_auc',0):>9.4f}  "
                  f"{m.get('auprc_global',0):>8.4f}  {m.get('silhouette',0):>11.4f}")
    print("="*85)

    # Sauvegarde du summary global
    summary_method = args.out_method or ("our_supcon" if args.ablation == "full" else f"our_supcon_ablate_{args.ablation}")
    out_summary = os.path.join(SCRIPT_DIR, "results", "v3",
                               f"summary_{summary_method}_seeds{'_'.join(str(s) for s in seeds)}.json")
    os.makedirs(os.path.dirname(out_summary), exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSummary sauvegarde -> {out_summary}")


if __name__ == "__main__":
    main()
