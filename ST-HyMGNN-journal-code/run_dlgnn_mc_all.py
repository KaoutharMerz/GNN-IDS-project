# -*- coding: utf-8 -*-
"""
run_dlgnn_mc_all.py
====================
DLGNN (GCNII + GRU) multiclasse — v2 BOT+TON / v3 BOT+CIC+TON+UNSW
Utilise build_linegraphs_from_snapshots_mc (conserve g.y original)
et compute_mc_metrics_full.

Cache séparé : adapt_cache/linegraphs_mc/{dataset}/
cic_v3 : CIC_V3_GROUPING appliqué dans build_linegraphs_from_snapshots_mc.

Usage:
    python run_dlgnn_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3
                               --seeds 42 43 47 45 46
    # Sur Narval:
    python run_dlgnn_mc_all.py --data-root /path/to/data
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, sys, time
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(__file__))
from dids_setup import (DLGNN_HP, DLGNN_SCRIPT, ADDITIONAL_V2, V3_DATASETS, WORKSPACE)
from adapt.build_linegraphs import build_linegraphs_from_snapshots_mc, save_linegraphs
from adapt.load_our_split import REGISTRY, override_registry_root, BENIGN_ATK, N_CLASSES_MC
from eval_utils import compute_mc_metrics_full

RESULTS_DIR = WORKSPACE / "results"
LG_MC_CACHE = WORKSPACE / "adapt_cache" / "linegraphs_mc"
_ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}   # ds_key → cfg dict (avec "our_graphs")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def load_dlgnn():
    spec = importlib.util.spec_from_file_location("dlgnn_module", str(DLGNN_SCRIPT))
    mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.DLGNN, mod.semisupervised_loss


def add_labels_mask(graphs: List[Data], ratio: float) -> List[Data]:
    out = []
    for g in graphs:
        n = g.x.size(0); mask = torch.zeros(n, dtype=torch.bool)
        k = max(1, int(n * ratio)); mask[torch.randperm(n)[:k]] = True
        gc = g.clone(); gc.is_labeled = mask; out.append(gc)
    return out


def compute_train_class_weights(train_graphs: List[Data], n_cls: int, device: str,
                                max_ratio: float = 5.0) -> torch.Tensor:
    """Same DLGNN-CW fix used in the UNSW multiclass rerun."""
    labels = [g.y.detach().cpu().numpy() for g in train_graphs if g.y.numel() > 0]
    if not labels:
        return torch.ones(n_cls, dtype=torch.float32, device=device)
    all_labels = np.concatenate(labels).astype(np.int64)
    counts = np.bincount(all_labels, minlength=n_cls).astype(np.float32).clip(min=1.0)
    weights = counts.sum() / (n_cls * counts)
    weights = weights / max(float(weights.min()), 1e-12)
    weights = np.clip(weights, 1.0, max_ratio).astype(np.float32)
    print(f"  class_weights capped {max_ratio:g}x: "
          f"{ {i: round(float(weights[i]), 3) for i in range(n_cls)} }", flush=True)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_sequences(graphs: List[Data], seq_len: int, overlap: float):
    step = max(1, int(seq_len * (1 - overlap))); seqs = []
    for i in range(0, max(1, len(graphs) - seq_len + 1), step):
        seqs.append(graphs[i: i + seq_len])
    if not seqs: seqs = [graphs]
    return seqs


def get_or_build_lg_mc(ds_key: str, graph_dir: Path, rebuild: bool) -> dict:
    cache = LG_MC_CACHE / ds_key
    paths = {s: cache / f"{s}_linegraphs.pt" for s in ("train", "val", "test")}
    if not rebuild and all(p.exists() for p in paths.values()):
        print(f"  LG-MC cache: {cache}", flush=True)
        return {s: torch.load(p, weights_only=False) for s, p in paths.items()}
    print(f"  Construction line-graphs MC pour {ds_key} ...", flush=True)
    lg = build_linegraphs_from_snapshots_mc(graph_dir, ds_key=ds_key)
    save_linegraphs(lg, cache)
    return lg


def run_one(ds_key: str, nice_name: str, seed: int, device: str,
            lg: dict, rebuild: bool = False,
            label_ratio: float | None = None, method_name: str | None = None):
    print(f"\n{'='*60}")
    print(f"  DLGNN MC — {nice_name}  (seed={seed})")
    print(f"{'='*60}")
    set_seed(seed)

    ben_cls = BENIGN_ATK.get(ds_key, 0)
    train_raw = lg["train"]; val_raw = lg["val"]; test_raw = lg["test"]
    if not train_raw:
        print("  WARN: 0 snapshots train — skip"); return None

    in_dim = train_raw[0].x.size(1)
    n_cls  = int(max(g.y.max().item() for g in train_raw if g.y.numel() > 0)) + 1
    n_cls  = max(n_cls, N_CLASSES_MC.get(ds_key, n_cls))
    print(f"  Snaps train:{len(train_raw)} val:{len(val_raw)} test:{len(test_raw)}"
          f"  in_dim={in_dim}  n_cls={n_cls}")

    label_ratio = DLGNN_HP["label_ratio"] if label_ratio is None else float(label_ratio)
    is_supervised = label_ratio >= 0.999
    method_name = method_name or ("dlgnn_sup_mc" if is_supervised else "dlgnn_mc")
    print(f"  label_ratio={label_ratio:.2f} method={method_name}")
    train_labeled = add_labels_mask(train_raw, label_ratio)
    class_weights = compute_train_class_weights(train_raw, n_cls, device)
    seq_len  = DLGNN_HP["seq_len"]; overlap = DLGNN_HP["overlap"]
    train_seqs = make_sequences(train_labeled, seq_len, overlap)
    val_seqs   = make_sequences(val_raw,       seq_len, overlap)
    test_seqs  = make_sequences(test_raw,      seq_len, overlap)

    DLGNNClass, semisup_loss = load_dlgnn()
    model = DLGNNClass(
        in_dim=in_dim, num_classes=n_cls,
        hidden=DLGNN_HP["hidden_dim"], gcnii_layers=DLGNN_HP["num_layers"],
        gru_layers=2, alpha=DLGNN_HP["alpha"], theta=DLGNN_HP["theta"],
        dropout=DLGNN_HP["dropout"], drop_edge=DLGNN_HP["drop_edge"],
    ).to(device)

    from torch.optim import Adam
    optimizer = Adam(model.parameters(), lr=DLGNN_HP["lr"], weight_decay=DLGNN_HP["weight_decay"])

    grp_str  = "v3" if "v3" in ds_key else "v2"
    ds_short = ds_key.replace("_v2", "").replace("_v3", "")
    out_dir  = RESULTS_DIR / grp_str / ds_short / method_name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = WORKSPACE / f"checkpoints_{method_name}" / grp_str / ds_key / f"seed{seed}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    from sklearn.metrics import f1_score as sk_f1

    best_vf1 = 0.0; patience_cnt = 0; best_sd = None; train_log = []

    def move(seq): return [g.to(device) for g in seq]

    def train_epoch():
        model.train(); total = 0.0
        perm = torch.randperm(len(train_seqs))
        for idx in perm:
            seq  = move(train_seqs[idx.item()])
            outs = model(seq)
            loss = semisup_loss(outs, seq, class_weights=class_weights)
            optimizer.zero_grad()
            if loss.requires_grad:
                loss.backward(); optimizer.step()
            total += float(loss)
        return total / max(len(train_seqs), 1)

    @torch.no_grad()
    def evaluate(seqs, return_logits=False):
        model.eval(); all_p, all_t, all_logits = [], [], []
        for seq in seqs:
            seq = move(seq); outs = model(seq)
            for logits_t, g in zip(outs, seq):
                pred = logits_t.argmax(1).cpu().numpy()
                true = g.y.cpu().numpy()
                all_p.extend(pred); all_t.extend(true)
                if return_logits: all_logits.append(logits_t.cpu())
        preds = np.array(all_p); trues = np.array(all_t)
        if return_logits:
            return preds, trues, torch.cat(all_logits).numpy()
        return preds, trues

    for epoch in range(1, DLGNN_HP["epochs"] + 1):
        loss = train_epoch()
        vp, vt = evaluate(val_seqs)
        vf1 = sk_f1(vt, vp, average="macro", zero_division=0)
        train_log.append({"epoch": epoch, "train_loss": float(loss), "val_f1_macro": float(vf1)})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  E{epoch:02d} loss={loss:.4f} val_F1={vf1:.4f}", flush=True)
        if vf1 > best_vf1:
            best_vf1 = vf1; patience_cnt = 0
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save({"model": best_sd, "epoch": epoch, "val_f1": vf1,
                        "hp": DLGNN_HP}, str(ckpt_path))
        else:
            patience_cnt += 1
            if patience_cnt >= DLGNN_HP["patience"]:
                print(f"  EarlyStop ep{epoch}"); break

    if best_sd: model.load_state_dict(best_sd)

    t0 = time.perf_counter()
    tp, tt, test_logits = evaluate(test_seqs, return_logits=True)
    pred_time = time.perf_counter() - t0

    test_proba = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
    metrics = compute_mc_metrics_full(tt, tp, test_proba, benign_cls=ben_cls)
    metrics.update({"dataset": nice_name, "seed": seed, "model": method_name,
                    "n_classes": n_cls, "benign_cls": ben_cls,
                    "pred_time_s": float(pred_time), "n_test": int(len(tt)),
                    "method_family": "DLGNN",
                    "fairness_mode": "supervised_linegraph" if is_supervised else "paper_aligned_linegraph",
                    "adaptation": ("Line-graph snapshots: each flow becomes a node; supervised loss uses all train labels."
                                   if is_supervised else
                                   "Line-graph snapshots: each flow becomes a node; semi-supervised loss uses 30% labeled train nodes; variable-size snapshots reset recurrent state because placeholders are not reproduced."),
                    "train_label_ratio": float(label_ratio),
                    "class_weighted_loss": True,
                    "class_weights": {str(i): float(class_weights[i].detach().cpu()) for i in range(n_cls)}})
    print(f"  MacroF1={metrics.get('macro_f1',0):.4f}  MCC={metrics.get('mcc',0):.4f}")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(out_dir / "train_log.json", "w") as f:
        json.dump(train_log, f, indent=2)
    np.savez_compressed(str(out_dir / "predictions.npz"),
                        y_true=tt, y_pred=tp, y_score=test_proba, logits=test_logits)
    (out_dir / "checkpoint_path.txt").write_text(str(ckpt_path))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+",
                   default=["bot_v2", "ton_v2", "bot_v3", "cic_v3", "ton_v3", "unsw_v3"],
                   choices=list(REGISTRY))
    p.add_argument("--seeds",    nargs="*", type=int, default=[42, 43, 47, 45, 46])
    p.add_argument("--device",   default=None)
    p.add_argument("--supervised", action="store_true",
                   help="DLGNN supervised variant: mark 100%% train nodes as labeled.")
    p.add_argument("--label-ratio", type=float, default=None,
                   help="Override DLGNN train label ratio. Default: paper-like 0.30, or 1.0 with --supervised.")
    p.add_argument("--data-root", default=None)
    p.add_argument("--rebuild-linegraphs", action="store_true")
    args = p.parse_args()

    if args.data_root:
        override_registry_root(args.data_root)
        _dr = Path(args.data_root)
        ADDITIONAL_V2["bot_v2"]["our_graphs"] = _dr / "v2" / "BoT_IoT"     / "graphs_v2_701515"
        ADDITIONAL_V2["ton_v2"]["our_graphs"] = _dr / "v2" / "ToN_IoT"     / "graphs_v2_701515"
        V3_DATASETS["bot_v3"]["our_graphs"]   = _dr / "v3" / "NF_BoT_IoT"  / "graphs_v3_unified"
        V3_DATASETS["cic_v3"]["our_graphs"]   = _dr / "v3" / "NF_CICIDS2018" / "graphs_v3_unified"
        V3_DATASETS["ton_v3"]["our_graphs"]   = _dr / "v3" / "NF_ToN_IoT"  / "graphs_v3_unified"
        V3_DATASETS["unsw_v3"]["our_graphs"]  = _dr / "v3" / "NF_UNSW"     / "graphs_v3_unified"
        print(f"[data-root] {args.data_root}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU")
        device = "cpu"
    print(f"[device] {device}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for ds_key in args.datasets:
        nice_name = REGISTRY[ds_key][0]
        graph_dir = Path(_ALL_DS[ds_key]["our_graphs"])
        print(f"\n{'#'*65}\n  {nice_name} [MC]\n{'#'*65}")
        try:
            lg = get_or_build_lg_mc(ds_key, graph_dir, args.rebuild_linegraphs)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  SKIP {ds_key} (LG build failed): {e}"); continue
        label_ratio = 1.0 if args.supervised else (
            args.label_ratio if args.label_ratio is not None else DLGNN_HP["label_ratio"])
        method_name = "dlgnn_sup_mc" if label_ratio >= 0.999 else "dlgnn_mc"
        for seed in args.seeds:
            try:
                run_one(ds_key, nice_name, seed, device, lg, args.rebuild_linegraphs,
                        label_ratio=label_ratio, method_name=method_name)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  ERROR {ds_key} seed={seed}: {e}")


if __name__ == "__main__":
    main()
