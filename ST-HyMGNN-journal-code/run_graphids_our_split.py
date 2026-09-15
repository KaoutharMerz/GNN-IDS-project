# -*- coding: utf-8 -*-
"""
run_graphids_our_split.py
Lance GraphIDS (E-GraphSAGE + Transformer MAE) sur les 4 datasets NF v3
en utilisant notre split chronologique 70/15/15 (train_rows.csv etc.).

Evaluation complete : F1-macro/weighted, MCC, AUPRC, ROC-AUC, FDR,
                      Silhouette, DBI, CHI, IDR, confusion matrix,
                      classification report, plots (ROC, PR, CM).

Structure de sortie :
  results/v3/{dataset}/graphids/seed{seed}/
    metrics.json
    predictions.npz   # scores, preds, y_true, threshold
    plots/
      confusion_matrix.png
      roc_curve.png
      pr_curve.png
      clf_report.txt

Usage:
    python run_graphids_our_split.py [--datasets bot cic ton unsw] [--seed 42]
    python run_graphids_our_split.py --datasets cic --force-reload
"""
import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data as PyGData
from torch_geometric.loader import LinkNeighborLoader

# ── local imports ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPHIDS_DIR = os.path.join(SCRIPT_DIR, "graphids")

# GraphIDS imports first (graphids/utils must be resolved before our utils/)
sys.path.insert(0, GRAPHIDS_DIR)

from models.graphids import GraphIDS
import utils.dataloaders_presplit as _gids_dl
PreSplitNetFlowDataset = _gids_dl.PreSplitNetFlowDataset
SequentialDataset      = _gids_dl.SequentialDataset
collate_fn             = _gids_dl.collate_fn
import utils.trainers as _gids_tr
find_threshold          = _gids_tr.find_threshold
_collect_errors_and_labels = _gids_tr._collect_errors_and_labels

# Now add SCRIPT_DIR for our own utils (comes AFTER graphids/ to avoid shadowing)
sys.path.insert(0, SCRIPT_DIR)
import importlib, types
# Re-import our metrics_full using explicit path to avoid collision with graphids/utils
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("metrics_full",
    os.path.join(SCRIPT_DIR, "utils", "metrics_full.py"))
_mmod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mmod)
compute_all_metrics    = _mmod.compute_all_metrics
save_metrics_json      = _mmod.save_metrics_json
print_metrics_summary  = _mmod.print_metrics_summary

_spec2 = _ilu.spec_from_file_location("plots",
    os.path.join(SCRIPT_DIR, "utils", "plots.py"))
_pmod = _ilu.module_from_spec(_spec2); _spec2.loader.exec_module(_pmod)
save_all_plots = _pmod.save_all_plots

# ── Chemins datasets v3 ────────────────────────────────────────────────────
_DATA_ROOT = os.environ.get("GRAPHIDS_DATA_ROOT", os.path.join(SCRIPT_DIR, "data"))
SPLIT_DIRS = {
    "bot":  os.path.join(_DATA_ROOT, "v3", "NF_BoT_IoT", "graphs_v3_unified"),
    "cic":  os.path.join(_DATA_ROOT, "v3", "NF_CICIDS2018", "graphs_v3_unified"),
    "ton":  os.path.join(_DATA_ROOT, "v3", "NF_ToN_IoT", "graphs_v3_unified"),
    "unsw": os.path.join(_DATA_ROOT, "v3", "NF_UNSW_NB15", "graphs_v3_unified"),
}
NICE_NAMES = {
    "bot":  "NF-BoT-IoT-v3", "cic": "NF-CICIDS2018-v3",
    "ton":  "NF-ToN-IoT-v3", "unsw": "NF-UNBW-v3",
}

# ── Hyperparametres GraphIDS (Table 5 paper) ────────────────────────────────
DEFAULT_CFG = dict(
    num_epochs       = 100,
    patience         = 30,
    learning_rate    = 1e-4,
    weight_decay     = 0.6,
    ae_weight_decay  = 1e-2,
    edim_out         = 96,
    ae_embedding_dim = 64,
    num_heads        = 4,
    num_layers       = 1,
    dropout          = 0.0,
    ae_dropout       = 0.1,
    mask_ratio       = 0.15,
    positional_encoding = "None",
    agg_type         = "mean",
    window_size      = 512,
    step_percent     = 1.0,
    fanout           = 32768,
    batch_size       = 16384,
    ae_batch_size    = 64,
    data_type        = "benign",
    loader           = "neighbor",
)
OFFICIAL_CFG = dict(
    # Official GraphIDS hyperparameters reported by the reference code/setup.
    patience         = 20,
    ae_weight_decay  = 4e-2,
    ae_embedding_dim = 48,
    dropout          = 0.6,
    ae_dropout       = 0.0,
    # Narval lacks pyg-lib/torch-sparse on some nodes, so avoid LinkNeighborLoader.
    loader           = "fullbatch",
)
DATASET_CFG_OVERRIDES = {
    "cic": dict(edim_out=64, ae_embedding_dim=32, dropout=0.5, ae_dropout=0.2),
}

CKPT_DIR   = os.path.join(SCRIPT_DIR, "checkpoints_graphids")
CACHE_DIR  = os.path.join(SCRIPT_DIR, "graphids_cache")


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def make_out_dir(ds_key, seed, out_method="graphids"):
    d = os.path.join(SCRIPT_DIR, "results", "v3", ds_key, out_method, f"seed{seed}")
    os.makedirs(os.path.join(d, "plots"), exist_ok=True)
    return d


def make_full_edge_loader(graph, batch_size, shuffle=False, drop_last=False):
    """Dependency-free edge batching; avoids LinkNeighborLoader/torch-sparse on Narval."""
    n_edges = int(graph.edge_index.size(1))
    if n_edges == 0:
        return []
    perm = torch.randperm(n_edges) if shuffle else torch.arange(n_edges)
    batches = []
    for start in range(0, n_edges, batch_size):
        idx = perm[start:start + batch_size]
        if drop_last and idx.numel() < batch_size:
            continue
        batches.append(PyGData(
            edge_index       = graph.edge_index,
            edge_attr        = graph.edge_attr,
            edge_label_index = graph.edge_index[:, idx],
            edge_label       = graph.edge_labels[idx],
            edge_labels      = graph.edge_labels[idx],
            num_nodes        = graph.num_nodes,
        ))
    if drop_last and not batches:
        idx = perm
        batches.append(PyGData(
            edge_index       = graph.edge_index,
            edge_attr        = graph.edge_attr,
            edge_label_index = graph.edge_index[:, idx],
            edge_label       = graph.edge_labels[idx],
            edge_labels      = graph.edge_labels[idx],
            num_nodes        = graph.num_nodes,
        ))
    return batches


def run_one(ds_key, cfg, seed, device, force_reload=False, out_method="graphids"):
    split_dir     = SPLIT_DIRS[ds_key]
    processed_dir = os.path.join(CACHE_DIR, f"{ds_key}_seed{seed}")
    safe_method   = out_method.replace("/", "_").replace("\\", "_")
    ckpt_path     = os.path.join(CKPT_DIR,  f"{safe_method}_{ds_key}_seed{seed}.ckpt")
    out_dir       = make_out_dir(ds_key, seed, out_method)
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  GraphIDS  |  {NICE_NAMES[ds_key]}  |  seed={seed}  |  method={out_method}")
    print(f"{'='*65}")
    set_seed(seed)

    dataset = PreSplitNetFlowDataset(
        split_dir=split_dir,
        processed_dir=processed_dir,
        data_type=cfg["data_type"],
        force_reload=force_reload,
    )
    ndim_in = dataset.num_node_features
    edim_in = dataset.num_edge_features
    print(f"  node_feat={ndim_in}  edge_feat={edim_in}")

    model = GraphIDS(
        ndim_in=ndim_in, edim_in=edim_in,
        edim_out=cfg["edim_out"],
        embed_dim=cfg["ae_embedding_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        window_size=cfg["window_size"],
        dropout=cfg["dropout"],
        ae_dropout=cfg["ae_dropout"],
        positional_encoding=cfg["positional_encoding"],
        agg_type=cfg["agg_type"],
        mask_ratio=cfg["mask_ratio"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(),     "weight_decay": cfg["weight_decay"]},
            {"params": model.transformer.parameters(), "weight_decay": cfg["ae_weight_decay"]},
        ],
        lr=cfg["learning_rate"],
    )

    start_epoch = 0
    threshold   = None
    if os.path.exists(ckpt_path):
        print(f"  Checkpoint : {ckpt_path}")
        start_epoch, threshold = model.load_checkpoint(ckpt_path, optimizer)
        print(f"  Reprise epoch {start_epoch}")

    fanout_list = [cfg["fanout"]] if cfg["fanout"] != -1 else [-1]
    n_workers   = min(os.cpu_count() or 0, 4)

    def make_loader(graph, shuffle=False, drop_last=False):
        if cfg.get("loader") == "fullbatch":
            return make_full_edge_loader(
                graph=graph,
                batch_size=cfg["batch_size"],
                shuffle=shuffle,
                drop_last=drop_last,
            )
        return LinkNeighborLoader(
            data=graph,
            num_neighbors=fanout_list,
            edge_label_index=graph.edge_index,
            edge_label=graph.edge_labels,
            batch_size=cfg["batch_size"],
            shuffle=shuffle,
            num_workers=n_workers,
            pin_memory=(device == "cuda"),
            persistent_workers=(n_workers > 0),
            drop_last=drop_last,
        )

    train_loader = make_loader(dataset.train_graph,
                               shuffle=(cfg["positional_encoding"] == "None"),
                               drop_last=True)
    val_loader   = make_loader(dataset.val_graph)
    test_loader  = make_loader(dataset.test_graph)

    # ── Entrainement ────────────────────────────────────────────────────────
    from tqdm import tqdm
    criterion   = nn.MSELoss(reduction="none")
    best_pr_auc = -float("inf")
    cnt_wait    = 0

    if start_epoch < cfg["num_epochs"]:
        from sklearn.metrics import average_precision_score as ap_score
        print(f"  Entrainement {cfg['num_epochs']} epochs (patience={cfg['patience']})...")
        for epoch in tqdm(range(start_epoch + 1, cfg["num_epochs"] + 1), desc="Epochs"):
            model.train()
            total_train_loss = 0.0
            for batch in train_loader:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                train_emb = model.encoder(
                    batch.edge_index, batch.edge_attr,
                    batch.batch_edge_couples, batch.num_nodes,
                )
                ae_loader = DataLoader(
                    SequentialDataset(
                        train_emb,
                        window=cfg["window_size"],
                        step=int(cfg["window_size"] * cfg["step_percent"]),
                        device=device,
                    ),
                    batch_size=cfg["ae_batch_size"],
                    collate_fn=collate_fn,
                )
                acc_loss = torch.tensor(0.0, device=device)
                n_seq = 0
                for ae_batch, mask in ae_loader:
                    out  = model.transformer(ae_batch, mask)
                    loss = criterion(out, ae_batch)
                    loss = torch.sum(loss * mask) / torch.sum(mask)
                    acc_loss += loss; n_seq += 1
                if n_seq > 0:
                    loss = acc_loss / n_seq
                    total_train_loss += loss.item()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            total_train_loss /= max(len(train_loader), 1)

            _, val_errors, val_labels = _collect_errors_and_labels(
                model, val_loader, cfg["ae_batch_size"], cfg["window_size"], device)
            val_pr_auc = ap_score(val_labels.cpu(), val_errors.cpu())
            threshold  = find_threshold(val_errors, val_labels, method="supervised")

            if val_pr_auc >= best_pr_auc:
                model.save_checkpoint(ckpt_path, optimizer=optimizer,
                                      epoch=epoch, threshold=threshold)
            if val_pr_auc > best_pr_auc:
                best_pr_auc = val_pr_auc; cnt_wait = 0
            else:
                cnt_wait += 1
            if cnt_wait >= cfg["patience"]:
                print(f"  Early stopping epoch {epoch}")
                break

        chk = torch.load(ckpt_path, weights_only=True)
        model.load_state_dict(chk["model_state_dict"])
        threshold = chk["threshold"]
    else:
        print("  Deja entraine, passage a l'evaluation.")

    # ── Evaluation ──────────────────────────────────────────────────────────
    print("  Evaluation test...", flush=True)
    if device == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, errors, labels = _collect_errors_and_labels(
        model, test_loader, cfg["ae_batch_size"], cfg["window_size"], device)
    if device == "cuda": torch.cuda.synchronize()
    pred_time = time.perf_counter() - t0

    if threshold is None:
        threshold = float(errors.mean().item())

    y_np     = labels.cpu().numpy().astype(int)
    scores   = errors.cpu().numpy()
    preds    = (scores > threshold).astype(int)

    # Normalise les scores d'anomalie en pseudo-probabilites [0,1]
    sc_min, sc_max = scores.min(), scores.max()
    proba_pos = (scores - sc_min) / (sc_max - sc_min + 1e-9)
    y_proba_2d = np.stack([1 - proba_pos, proba_pos], axis=1)

    # Toutes les metriques
    metrics = compute_all_metrics(
        y_true  = y_np,
        y_pred  = preds,
        y_proba = y_proba_2d,
    )
    metrics["dataset"]      = NICE_NAMES[ds_key]
    metrics["seed"]         = int(seed)
    metrics["threshold"]    = float(threshold)
    metrics["pred_time_s"]  = float(pred_time)
    metrics["n_test"]       = int(len(y_np))
    metrics["n_attack"]     = int(y_np.sum())
    metrics["model"]        = out_method
    metrics["split"]        = "70/15/15"
    metrics["version"]      = "v3"
    metrics["graphids_profile"] = cfg.get("profile", "adapted")
    metrics["hp"] = {
        k: cfg[k] for k in [
            "num_epochs", "patience", "learning_rate", "weight_decay",
            "ae_weight_decay", "edim_out", "ae_embedding_dim", "num_heads",
            "num_layers", "dropout", "ae_dropout", "mask_ratio",
            "batch_size", "ae_batch_size", "loader",
        ] if k in cfg
    }
    metrics["fairness_mode"] = "official_graphids_binary" if cfg.get("profile") == "official" else "adapted_graphids_binary"
    metrics["adaptation"] = (
        "GraphIDS binary with official hyperparameters; full-edge batching is used "
        "to avoid the LinkNeighborLoader torch-sparse/pyg-lib dependency on Narval."
        if cfg.get("profile") == "official" else
        "GraphIDS binary adaptation using the repository default hyperparameters."
    )

    # ── Sauvegarde ──────────────────────────────────────────────────────────
    save_metrics_json(metrics, os.path.join(out_dir, "metrics.json"))

    np.savez_compressed(
        os.path.join(out_dir, "predictions.npz"),
        y_true    = y_np,
        y_pred    = preds,
        y_proba   = y_proba_2d,
        scores    = scores,
        threshold = np.array([threshold]),
    )

    save_all_plots(
        out_dir      = os.path.join(out_dir, "plots"),
        y_true       = y_np,
        y_pred       = preds,
        y_proba      = y_proba_2d,
        title_prefix = f"{NICE_NAMES[ds_key]} GraphIDS seed{seed}",
    )

    print_metrics_summary(metrics, method_name=f"GraphIDS {NICE_NAMES[ds_key]} seed{seed}")
    print(f"  --> Resultats : {out_dir}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="GraphIDS sur NF v3 (split 70/15/15)")
    parser.add_argument("--datasets",    nargs="+", default=["bot", "cic", "ton", "unsw"],
                        choices=["bot", "cic", "ton", "unsw"])
    parser.add_argument("--seed",        type=int,  default=42)
    parser.add_argument("--seeds",       nargs="+", type=int, default=None)
    parser.add_argument("--force-reload",action="store_true")
    parser.add_argument("--device",      type=str,  default=None)
    parser.add_argument("--data-root",   type=str,  default=None,
                        help="Path to the prepared data root.")
    parser.add_argument("--profile", choices=["adapted", "official"], default="adapted",
                        help="official = GraphIDS reference hyperparameters")
    parser.add_argument("--out-method", default=None,
                        help="Output method folder, e.g. graphids_official")
    parser.add_argument("--loader", choices=["neighbor", "fullbatch"], default=None,
                        help="fullbatch avoids Narval torch-sparse/pyg-lib dependency")
    parser.add_argument("--no-dataset-overrides", action="store_true",
                        help="Disable local per-dataset GraphIDS overrides")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--ae-dropout", type=float, default=None)
    parser.add_argument("--ae-embedding-dim", type=int, default=None)
    parser.add_argument("--ae-weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}  |  GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'N/A'}")

    if args.data_root:
        global SPLIT_DIRS
        SPLIT_DIRS = {
            "bot":  os.path.join(args.data_root, "v3", "NF_BoT_IoT",    "graphs_v3_unified"),
            "cic":  os.path.join(args.data_root, "v3", "NF_CICIDS2018", "graphs_v3_unified"),
            "ton":  os.path.join(args.data_root, "v3", "NF_ToN_IoT",    "graphs_v3_unified"),
            "unsw": os.path.join(args.data_root, "v3", "NF_UNSW",       "graphs_v3_unified"),
        }
        print(f"[data-root] {args.data_root}")

    seeds   = args.seeds if args.seeds else [args.seed]
    summary = {}
    out_method = args.out_method or ("graphids_official" if args.profile == "official" else "graphids")

    base_cfg = dict(DEFAULT_CFG)
    if args.profile == "official":
        base_cfg.update(OFFICIAL_CFG)
    base_cfg["profile"] = args.profile
    if args.loader is not None:
        base_cfg["loader"] = args.loader
    for arg_name, cfg_name in [
        ("dropout", "dropout"),
        ("ae_dropout", "ae_dropout"),
        ("ae_embedding_dim", "ae_embedding_dim"),
        ("ae_weight_decay", "ae_weight_decay"),
        ("patience", "patience"),
    ]:
        val = getattr(args, arg_name)
        if val is not None:
            base_cfg[cfg_name] = val
    print(f"[profile] {args.profile}  [out-method] {out_method}  [loader] {base_cfg['loader']}")
    print("[GraphIDS HP] " + json.dumps({
        k: base_cfg[k] for k in [
            "dropout", "ae_dropout", "ae_embedding_dim",
            "ae_weight_decay", "patience", "loader",
        ]
    }))

    for seed in seeds:
        for ds_key in args.datasets:
            key = f"{ds_key}_seed{seed}"
            cfg = dict(base_cfg)
            if not args.no_dataset_overrides and args.profile != "official":
                cfg.update(DATASET_CFG_OVERRIDES.get(ds_key, {}))
            try:
                m = run_one(ds_key, cfg, seed, device, args.force_reload, out_method=out_method)
                summary[key] = m
            except Exception as e:
                import traceback
                print(f"\nERROR [{key}]: {e}")
                traceback.print_exc()
                summary[key] = {"error": str(e)}

    print(f"\n{'='*85}")
    print(f"{'Dataset':<22} {'Seed':>4} {'F1-macro':>10} {'F1-w':>8} {'MCC':>8} "
          f"{'ROC-AUC':>9} {'AUPRC':>8}")
    print("="*85)
    for key, m in summary.items():
        if "error" in m:
            print(f"  {key:<30}  ERROR: {m['error'][:40]}")
        else:
            print(f"  {m.get('dataset','?'):<20} {m.get('seed',0):>4}  "
                  f"{m.get('f1_macro',0):>10.4f}  {m.get('f1_weighted',0):>8.4f}  "
                  f"{m.get('mcc',0):>8.4f}  {m.get('roc_auc',0):>9.4f}  "
                  f"{m.get('auprc_global',0):>8.4f}")
    print("="*85)

    out_summary = os.path.join(SCRIPT_DIR, "results", "v3",
                               f"summary_graphids_seeds{'_'.join(str(s) for s in seeds)}.json")
    os.makedirs(os.path.dirname(out_summary), exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSummary sauvegarde -> {out_summary}")


if __name__ == "__main__":
    main()
