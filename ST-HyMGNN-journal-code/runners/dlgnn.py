from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse, importlib.util, json, os, random, sys, time
    from pathlib import Path
    from typing import List
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, matthews_corrcoef, accuracy_score, confusion_matrix, precision_recall_fscore_support
    from torch_geometric.data import Data
    sys.path.insert(0, str(RELEASE_ROOT))
    from dids_setup import DLGNN_HP, DLGNN_SCRIPT, DIDS_COMPAT, ADDITIONAL_V2, V3_DATASETS, RESULTS_DIR, WORKSPACE
    from adapt.build_linegraphs import build_linegraphs_from_pt, build_linegraphs_from_snapshots, save_linegraphs
    LG_CACHE = WORKSPACE / 'adapt_cache' / 'linegraphs'

    def set_seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def load_dlgnn():
        spec = importlib.util.spec_from_file_location('dlgnn_module', str(DLGNN_SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod.DLGNN, mod.semisupervised_loss)

    def add_labels_mask(graphs: List[Data], ratio: float) -> List[Data]:
        out = []
        for g in graphs:
            n = g.x.size(0)
            mask = torch.zeros(n, dtype=torch.bool)
            k = max(1, int(n * ratio))
            mask[torch.randperm(n)[:k]] = True
            gc = g.clone()
            gc.is_labeled = mask
            out.append(gc)
        return out

    def compute_train_class_weights(train_graphs: List[Data], n_cls: int, device: str, max_ratio: float=5.0) -> torch.Tensor:
        labels = [g.y.detach().cpu().numpy() for g in train_graphs if g.y.numel() > 0]
        if not labels:
            return torch.ones(n_cls, dtype=torch.float32, device=device)
        all_labels = np.concatenate(labels).astype(np.int64)
        counts = np.bincount(all_labels, minlength=n_cls).astype(np.float32).clip(min=1.0)
        weights = counts.sum() / (n_cls * counts)
        weights = weights / max(float(weights.min()), 1e-12)
        weights = np.clip(weights, 1.0, max_ratio).astype(np.float32)
        print(f'  class_weights capped {max_ratio:g}x: { {i: round(float(weights[i]), 3) for i in range(n_cls)}}', flush=True)
        return torch.tensor(weights, dtype=torch.float32, device=device)

    def make_sequences(graphs: List[Data], seq_len: int, overlap: float):
        step = max(1, int(seq_len * (1 - overlap)))
        seqs = []
        for i in range(0, max(1, len(graphs) - seq_len + 1), step):
            seqs.append(graphs[i:i + seq_len])
        if not seqs:
            seqs = [graphs]
        return seqs

    def masked_sequence_loss(logits_list, snapshots, class_weights=None, loss_type: str='focal', focal_gamma: float=2.0):
        all_logits, all_targets = ([], [])
        for logits, s in zip(logits_list, snapshots):
            mask = s.is_labeled
            if mask.any():
                all_logits.append(logits[mask])
                all_targets.append(s.y[mask])
        if not all_logits:
            return torch.tensor(0.0, requires_grad=True, device=logits_list[0].device)
        logits = torch.cat(all_logits, dim=0)
        targets = torch.cat(all_targets, dim=0)
        if loss_type == 'ce':
            return F.cross_entropy(logits, targets, weight=class_weights)
        ce = F.cross_entropy(logits, targets, weight=class_weights, reduction='none')
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.view(-1, 1)).squeeze(1).clamp_min(1e-08)
        return ((1.0 - pt) ** focal_gamma * ce).mean()

    def scores_from_logits(logits: np.ndarray) -> np.ndarray:
        return torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()[:, 1]

    def best_threshold_for_macro_f1(y_true: np.ndarray, scores: np.ndarray):
        if scores.size == 0:
            return (0.5, 0.0)
        candidates = np.unique(np.concatenate([np.array([0.5], dtype=np.float32), np.quantile(scores, np.linspace(0.0, 1.0, 401))]))
        best_thr, best_f1 = (0.5, -1.0)
        for thr in candidates:
            pred = (scores >= thr).astype(np.int64)
            f1 = f1_score(y_true, pred, average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_thr = float(thr)
        return (best_thr, best_f1)

    def get_or_build_lg(key: str, cfg: dict, rebuild: bool, linegraph_max_neighbors: int=0) -> dict:
        cache_key = key if linegraph_max_neighbors <= 0 else f'{key}_k{linegraph_max_neighbors}'
        cache = LG_CACHE / cache_key
        paths = {s: cache / f'{s}_linegraphs.pt' for s in ('train', 'val', 'test')}
        if not rebuild and all((p.exists() for p in paths.values())):
            print(f'  LG cache: {cache}', flush=True)
            return {s: torch.load(p, weights_only=False) for s, p in paths.items()}
        print(f'  Construction line-graphs pour {key} ...', flush=True)
        if cfg.get('pt') is not None:
            lg = build_linegraphs_from_pt(cfg['pt'], max_per_ip=linegraph_max_neighbors)
        else:
            lg = build_linegraphs_from_snapshots(cfg['our_graphs'], max_neighbors_per_ip=linegraph_max_neighbors)
        save_linegraphs(lg, cache)
        return lg

    def run_one(key: str, cfg: dict, seed: int, device: str, rebuild: bool=False, label_ratio: float | None=None, method_name: str | None=None, loss_type: str='focal', focal_gamma: float=2.0, class_weight_max: float=5.0, max_train_snapshots: int=0, max_val_snapshots: int=0, max_test_snapshots: int=0, epochs: int | None=None, patience: int | None=None, linegraph_max_neighbors: int=0):
        print(f"\n{'=' * 60}")
        print(f"  DLGNN â€” {cfg['nice']}  (seed={seed})")
        print(f"{'=' * 60}")
        set_seed(seed)
        lg = get_or_build_lg(key, cfg, rebuild, linegraph_max_neighbors=linegraph_max_neighbors)
        train_raw = lg['train']
        val_raw = lg['val']
        test_raw = lg['test']
        if max_train_snapshots and max_train_snapshots > 0:
            train_raw = train_raw[:max_train_snapshots]
        if max_val_snapshots and max_val_snapshots > 0:
            val_raw = val_raw[:max_val_snapshots]
        if max_test_snapshots and max_test_snapshots > 0:
            test_raw = test_raw[:max_test_snapshots]
        if not train_raw:
            print('  WARN: 0 snapshots train â€” skip')
            return None
        in_dim = train_raw[0].x.size(1)
        n_cls = 2
        print(f'  Snaps train:{len(train_raw)} val:{len(val_raw)} test:{len(test_raw)}  in_dim={in_dim}')
        label_ratio = DLGNN_HP['label_ratio'] if label_ratio is None else float(label_ratio)
        is_supervised = label_ratio >= 0.999
        method_name = method_name or ('dlgnn_sup' if is_supervised else 'dlgnn')
        print(f'  label_ratio={label_ratio:.2f} method={method_name}')
        train_labeled = add_labels_mask(train_raw, label_ratio)
        class_weights = compute_train_class_weights(train_raw, n_cls, device, max_ratio=class_weight_max)
        seq_len = DLGNN_HP['seq_len']
        overlap = DLGNN_HP['overlap']
        train_seqs = make_sequences(train_labeled, seq_len, overlap)
        val_seqs = make_sequences(val_raw, seq_len, overlap)
        test_seqs = make_sequences(test_raw, seq_len, overlap)
        DLGNNClass, _semisup_loss = load_dlgnn()
        model = DLGNNClass(in_dim=in_dim, num_classes=n_cls, hidden=DLGNN_HP['hidden_dim'], gcnii_layers=DLGNN_HP['num_layers'], gru_layers=2, alpha=DLGNN_HP['alpha'], theta=DLGNN_HP['theta'], dropout=DLGNN_HP['dropout'], drop_edge=DLGNN_HP['drop_edge']).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=DLGNN_HP['lr'], weight_decay=DLGNN_HP['weight_decay'])
        grp_str = 'v3' if 'v3' in key else 'v2'
        ckpt_dir = WORKSPACE / f'checkpoints_{method_name}' / grp_str / key
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f'seed{seed}.pt'
        best_vf1 = 0.0
        patience_cnt = 0
        best_sd = None
        train_log = []

        def move(seq):
            return [g.to(device) for g in seq]

        def train_epoch():
            model.train()
            total = 0.0
            perm = torch.randperm(len(train_seqs))
            for idx in perm:
                seq = move(train_seqs[idx.item()])
                outs = model(seq)
                loss = masked_sequence_loss(outs, seq, class_weights=class_weights, loss_type=loss_type, focal_gamma=focal_gamma)
                optimizer.zero_grad()
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach())
            return total / max(len(train_seqs), 1)

        @torch.no_grad()
        def evaluate(seqs, return_logits=False):
            model.eval()
            all_p, all_t, all_logits = ([], [], [])
            for seq in seqs:
                seq = move(seq)
                outs = model(seq)
                for logits_t, g in zip(outs, seq):
                    pred = logits_t.argmax(1).cpu().numpy()
                    true = g.y.cpu().numpy()
                    all_p.extend(pred)
                    all_t.extend(true)
                    if return_logits:
                        all_logits.append(logits_t.cpu())
            preds = np.array(all_p)
            trues = np.array(all_t)
            if return_logits:
                return (preds, trues, torch.cat(all_logits).numpy())
            return (preds, trues)
        run_epochs = int(epochs) if epochs is not None and epochs > 0 else DLGNN_HP['epochs']
        run_patience = int(patience) if patience is not None and patience > 0 else DLGNN_HP['patience']
        for epoch in range(1, run_epochs + 1):
            loss = train_epoch()
            _, vt, val_logits = evaluate(val_seqs, return_logits=True)
            val_scores = scores_from_logits(val_logits)
            val_thr, vf1 = best_threshold_for_macro_f1(vt, val_scores)
            log_entry = {'epoch': epoch, 'train_loss': float(loss), 'val_f1_macro': float(vf1), 'val_threshold': float(val_thr)}
            train_log.append(log_entry)
            if epoch % 10 == 0 or epoch == 1:
                print(f'  E{epoch:02d} loss={loss:.4f} val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                patience_cnt = 0
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save({'model': best_sd, 'epoch': epoch, 'val_f1': vf1, 'hp': DLGNN_HP}, str(ckpt_path))
            else:
                patience_cnt += 1
                if patience_cnt >= run_patience:
                    print(f'  EarlyStop ep{epoch}')
                    break
        if best_sd:
            model.load_state_dict(best_sd)
        t0 = time.perf_counter()
        _, vt, val_logits = evaluate(val_seqs, return_logits=True)
        val_scores = scores_from_logits(val_logits)
        best_threshold, best_threshold_f1 = best_threshold_for_macro_f1(vt, val_scores)
        _, tt, test_logits = evaluate(test_seqs, return_logits=True)
        test_scores = scores_from_logits(test_logits)
        tp = (test_scores >= best_threshold).astype(np.int64)
        pred_time = time.perf_counter() - t0
        f1m = f1_score(tt, tp, average='macro', zero_division=0)
        f1w = f1_score(tt, tp, average='weighted', zero_division=0)
        mcc = matthews_corrcoef(tt, tp)
        acc = accuracy_score(tt, tp)
        try:
            roc = roc_auc_score(tt, test_scores)
        except:
            roc = float('nan')
        try:
            pr = average_precision_score(tt, test_scores)
        except:
            pr = float('nan')
        tn, fp, fn, tpos = confusion_matrix(tt, tp, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if fp + tn > 0 else 0.0
        sens = tpos / (tpos + fn) if tpos + fn > 0 else 0.0
        spec = tn / (tn + fp) if tn + fp > 0 else 0.0
        gmn = float(np.sqrt(sens * spec))
        bacc = (sens + spec) / 2
        p0, r0, f0, _ = precision_recall_fscore_support(tt, tp, labels=[0], zero_division=0)
        p1, r1, f1c, _ = precision_recall_fscore_support(tt, tp, labels=[1], zero_division=0)
        metrics = dict(dataset=cfg['nice'], seed=seed, model=method_name, method_family='DLGNN', fairness_mode='supervised_linegraph' if is_supervised else 'paper_aligned_linegraph', adaptation='Line-graph snapshots: each flow becomes a node; supervised loss uses all train labels.' if is_supervised else 'Line-graph snapshots: each flow becomes a node; semi-supervised loss uses 30% labeled train nodes; variable-size snapshots reset recurrent state because placeholders are not reproduced.', train_label_ratio=float(label_ratio), class_weighted_loss=True, class_weights={str(i): float(class_weights[i].detach().cpu()) for i in range(n_cls)}, loss_type=loss_type, focal_gamma=float(focal_gamma), max_train_snapshots=int(max_train_snapshots), max_val_snapshots=int(max_val_snapshots), max_test_snapshots=int(max_test_snapshots), linegraph_max_neighbors=int(linegraph_max_neighbors), epochs=int(run_epochs), patience=int(run_patience), threshold_mode='validation_macro_f1', threshold=float(best_threshold), threshold_val_macro_f1=float(best_threshold_f1), accuracy=float(acc), f1_macro=float(f1m), f1_weighted=float(f1w), mcc=float(mcc), roc_auc=float(roc), auprc_global=float(pr), far=float(far), gmean=float(gmn), bal_acc=float(bacc), pred_time_s=float(pred_time), n_test=int(len(tt)), n_attack=int((tt == 1).sum()), per_class={'0': dict(precision=float(p0[0]), recall=float(r0[0]), f1=float(f0[0])), '1': dict(precision=float(p1[0]), recall=float(r1[0]), f1=float(f1c[0]))})
        grp = 'v3' if 'v3' in key else 'v2'
        ds_short = key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / method_name / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, default=float)
        with open(out_dir / 'train_log.json', 'w', encoding='utf-8') as f:
            json.dump(train_log, f, indent=2)
        test_proba = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_true=tt, y_pred=tp, y_score=test_scores, y_proba=test_proba, logits=test_logits)
        (out_dir / 'checkpoint_path.txt').write_text(str(ckpt_path), encoding='utf-8')
        print(f'  F1-macro={f1m:.4f} MCC={mcc:.4f} FAR={far:.4f} G-mean={gmn:.4f}')
        print(f'  Saved -> {out_dir}')
        return metrics

    def main():
        p = argparse.ArgumentParser()
        p.add_argument('--group', choices=['A', 'B', 'C', 'all'], default=_settings['cli']['--group'])
        p.add_argument('--datasets', nargs='*')
        p.add_argument('--seeds', nargs='*', type=int)
        p.add_argument('--device', default=_settings['cli']['--device'])
        p.add_argument('--supervised', action='store_true', help='DLGNN supervised variant: mark 100%% train nodes as labeled.')
        p.add_argument('--label-ratio', type=float, default=_settings['cli']['--label-ratio'], help='Override DLGNN train label ratio. Default: paper-like 0.30 (30%%), or 1.0 with --supervised.')
        p.add_argument('--rebuild-linegraphs', action='store_true')
        p.add_argument('--data-root', default=_settings['cli']['--data-root'], help='Sur Narval: /path/to/data')
        p.add_argument('--loss-type', choices=['ce', 'focal'], default=_settings['cli']['--loss-type'], help='Binary DLGNN loss. Focal is safer for imbalanced BoT-v2.')
        p.add_argument('--focal-gamma', type=float, default=_settings['cli']['--focal-gamma'])
        p.add_argument('--class-weight-max', type=float, default=_settings['cli']['--class-weight-max'])
        p.add_argument('--linegraph-max-neighbors', type=int, default=_settings['cli']['--linegraph-max-neighbors'], help='0 keeps full line-graph cliques; positive values keep only k temporal neighbors per IP.')
        p.add_argument('--max-train-snapshots', type=int, default=_settings['cli']['--max-train-snapshots'], help='Smoke/debug only: cap train snapshots; 0 means full split.')
        p.add_argument('--max-val-snapshots', type=int, default=_settings['cli']['--max-val-snapshots'], help='Smoke/debug only: cap validation snapshots; 0 means full split.')
        p.add_argument('--max-test-snapshots', type=int, default=_settings['cli']['--max-test-snapshots'], help='Smoke/debug only: cap test snapshots; 0 means full split.')
        p.add_argument('--epochs', type=int, default=_settings['cli']['--epochs'], help='Smoke/debug only: override number of epochs.')
        p.add_argument('--patience', type=int, default=_settings['cli']['--patience'], help='Smoke/debug only: override early-stopping patience.')
        args = p.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if str(device).startswith('cuda') and (not torch.cuda.is_available()):
            print('[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU')
            device = 'cpu'
        print(f'[device] {device}')
        if args.data_root:
            from pathlib import Path as _P
            _dr = _P(args.data_root)
            ADDITIONAL_V2['bot_v2']['our_graphs'] = _dr / 'v2' / 'BoT_IoT' / 'graphs_v2_701515'
            ADDITIONAL_V2['ton_v2']['our_graphs'] = _dr / 'v2' / 'ToN_IoT' / 'graphs_v2_701515'
            V3_DATASETS['bot_v3']['our_graphs'] = _dr / 'v3' / 'NF_BoT_IoT' / 'graphs_v3_unified'
            V3_DATASETS['cic_v3']['our_graphs'] = _dr / 'v3' / 'NF_CICIDS2018' / 'graphs_v3_unified'
            V3_DATASETS['ton_v3']['our_graphs'] = _dr / 'v3' / 'NF_ToN_IoT' / 'graphs_v3_unified'
            V3_DATASETS['unsw_v3']['our_graphs'] = _dr / 'v3' / 'NF_UNSW' / 'graphs_v3_unified'
            print(f'[data-root] {args.data_root}')
        g_map = {'A': DIDS_COMPAT, 'B': ADDITIONAL_V2, 'C': V3_DATASETS}
        pool = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS} if args.group == 'all' else g_map[args.group]
        if args.datasets:
            pool = {k: v for k, v in pool.items() if k in args.datasets}
        label_ratio = 1.0 if args.supervised else args.label_ratio if args.label_ratio is not None else DLGNN_HP['label_ratio']
        method_name = 'dlgnn_sup' if label_ratio >= 0.999 else 'dlgnn'
        for key, cfg in pool.items():
            seeds = args.seeds or cfg['seeds']
            for seed in seeds:
                try:
                    run_one(key, cfg, seed, device, rebuild=args.rebuild_linegraphs, label_ratio=label_ratio, method_name=method_name, loss_type=args.loss_type, focal_gamma=args.focal_gamma, class_weight_max=args.class_weight_max, max_train_snapshots=args.max_train_snapshots, max_val_snapshots=args.max_val_snapshots, max_test_snapshots=args.max_test_snapshots, epochs=args.epochs, patience=args.patience, linegraph_max_neighbors=args.linegraph_max_neighbors)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {key} seed{seed}: {e}')
    return main

def _multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, importlib.util, json, os, random, sys, time
    from pathlib import Path
    from typing import List
    import numpy as np
    import torch
    from torch_geometric.data import Data
    sys.path.insert(0, str(RELEASE_ROOT))
    from dids_setup import DLGNN_HP, DLGNN_SCRIPT, ADDITIONAL_V2, V3_DATASETS, WORKSPACE
    from adapt.build_linegraphs import build_linegraphs_from_snapshots_mc, save_linegraphs
    from adapt.load_our_split import REGISTRY, override_registry_root, BENIGN_ATK, N_CLASSES_MC
    from eval_utils import compute_mc_metrics_full
    RESULTS_DIR = WORKSPACE / 'results'
    LG_MC_CACHE = WORKSPACE / 'adapt_cache' / 'linegraphs_mc'
    _ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}

    def set_seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def load_dlgnn():
        spec = importlib.util.spec_from_file_location('dlgnn_module', str(DLGNN_SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod.DLGNN, mod.semisupervised_loss)

    def add_labels_mask(graphs: List[Data], ratio: float) -> List[Data]:
        out = []
        for g in graphs:
            n = g.x.size(0)
            mask = torch.zeros(n, dtype=torch.bool)
            k = max(1, int(n * ratio))
            mask[torch.randperm(n)[:k]] = True
            gc = g.clone()
            gc.is_labeled = mask
            out.append(gc)
        return out

    def compute_train_class_weights(train_graphs: List[Data], n_cls: int, device: str, max_ratio: float=5.0) -> torch.Tensor:
        labels = [g.y.detach().cpu().numpy() for g in train_graphs if g.y.numel() > 0]
        if not labels:
            return torch.ones(n_cls, dtype=torch.float32, device=device)
        all_labels = np.concatenate(labels).astype(np.int64)
        counts = np.bincount(all_labels, minlength=n_cls).astype(np.float32).clip(min=1.0)
        weights = counts.sum() / (n_cls * counts)
        weights = weights / max(float(weights.min()), 1e-12)
        weights = np.clip(weights, 1.0, max_ratio).astype(np.float32)
        print(f'  class_weights capped {max_ratio:g}x: { {i: round(float(weights[i]), 3) for i in range(n_cls)}}', flush=True)
        return torch.tensor(weights, dtype=torch.float32, device=device)

    def make_sequences(graphs: List[Data], seq_len: int, overlap: float):
        step = max(1, int(seq_len * (1 - overlap)))
        seqs = []
        for i in range(0, max(1, len(graphs) - seq_len + 1), step):
            seqs.append(graphs[i:i + seq_len])
        if not seqs:
            seqs = [graphs]
        return seqs

    def get_or_build_lg_mc(ds_key: str, graph_dir: Path, rebuild: bool) -> dict:
        cache = LG_MC_CACHE / ds_key
        paths = {s: cache / f'{s}_linegraphs.pt' for s in ('train', 'val', 'test')}
        if not rebuild and all((p.exists() for p in paths.values())):
            print(f'  LG-MC cache: {cache}', flush=True)
            return {s: torch.load(p, weights_only=False) for s, p in paths.items()}
        print(f'  Construction line-graphs MC pour {ds_key} ...', flush=True)
        lg = build_linegraphs_from_snapshots_mc(graph_dir, ds_key=ds_key)
        save_linegraphs(lg, cache)
        return lg

    def run_one(ds_key: str, nice_name: str, seed: int, device: str, lg: dict, rebuild: bool=False, label_ratio: float | None=None, method_name: str | None=None):
        print(f"\n{'=' * 60}")
        print(f'  DLGNN MC — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        ben_cls = BENIGN_ATK.get(ds_key, 0)
        train_raw = lg['train']
        val_raw = lg['val']
        test_raw = lg['test']
        if not train_raw:
            print('  WARN: 0 snapshots train — skip')
            return None
        in_dim = train_raw[0].x.size(1)
        n_cls = int(max((g.y.max().item() for g in train_raw if g.y.numel() > 0))) + 1
        n_cls = max(n_cls, N_CLASSES_MC.get(ds_key, n_cls))
        print(f'  Snaps train:{len(train_raw)} val:{len(val_raw)} test:{len(test_raw)}  in_dim={in_dim}  n_cls={n_cls}')
        label_ratio = DLGNN_HP['label_ratio'] if label_ratio is None else float(label_ratio)
        is_supervised = label_ratio >= 0.999
        method_name = method_name or ('dlgnn_sup_mc' if is_supervised else 'dlgnn_mc')
        print(f'  label_ratio={label_ratio:.2f} method={method_name}')
        train_labeled = add_labels_mask(train_raw, label_ratio)
        class_weights = compute_train_class_weights(train_raw, n_cls, device)
        seq_len = DLGNN_HP['seq_len']
        overlap = DLGNN_HP['overlap']
        train_seqs = make_sequences(train_labeled, seq_len, overlap)
        val_seqs = make_sequences(val_raw, seq_len, overlap)
        test_seqs = make_sequences(test_raw, seq_len, overlap)
        DLGNNClass, semisup_loss = load_dlgnn()
        model = DLGNNClass(in_dim=in_dim, num_classes=n_cls, hidden=DLGNN_HP['hidden_dim'], gcnii_layers=DLGNN_HP['num_layers'], gru_layers=2, alpha=DLGNN_HP['alpha'], theta=DLGNN_HP['theta'], dropout=DLGNN_HP['dropout'], drop_edge=DLGNN_HP['drop_edge']).to(device)
        from torch.optim import Adam
        optimizer = Adam(model.parameters(), lr=DLGNN_HP['lr'], weight_decay=DLGNN_HP['weight_decay'])
        grp_str = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp_str / ds_short / method_name / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = WORKSPACE / f'checkpoints_{method_name}' / grp_str / ds_key / f'seed{seed}.pt'
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        from sklearn.metrics import f1_score as sk_f1
        best_vf1 = 0.0
        patience_cnt = 0
        best_sd = None
        train_log = []

        def move(seq):
            return [g.to(device) for g in seq]

        def train_epoch():
            model.train()
            total = 0.0
            perm = torch.randperm(len(train_seqs))
            for idx in perm:
                seq = move(train_seqs[idx.item()])
                outs = model(seq)
                loss = semisup_loss(outs, seq, class_weights=class_weights)
                optimizer.zero_grad()
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()
                total += float(loss)
            return total / max(len(train_seqs), 1)

        @torch.no_grad()
        def evaluate(seqs, return_logits=False):
            model.eval()
            all_p, all_t, all_logits = ([], [], [])
            for seq in seqs:
                seq = move(seq)
                outs = model(seq)
                for logits_t, g in zip(outs, seq):
                    pred = logits_t.argmax(1).cpu().numpy()
                    true = g.y.cpu().numpy()
                    all_p.extend(pred)
                    all_t.extend(true)
                    if return_logits:
                        all_logits.append(logits_t.cpu())
            preds = np.array(all_p)
            trues = np.array(all_t)
            if return_logits:
                return (preds, trues, torch.cat(all_logits).numpy())
            return (preds, trues)
        for epoch in range(1, DLGNN_HP['epochs'] + 1):
            loss = train_epoch()
            vp, vt = evaluate(val_seqs)
            vf1 = sk_f1(vt, vp, average='macro', zero_division=0)
            train_log.append({'epoch': epoch, 'train_loss': float(loss), 'val_f1_macro': float(vf1)})
            if epoch % 10 == 0 or epoch == 1:
                print(f'  E{epoch:02d} loss={loss:.4f} val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                patience_cnt = 0
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save({'model': best_sd, 'epoch': epoch, 'val_f1': vf1, 'hp': DLGNN_HP}, str(ckpt_path))
            else:
                patience_cnt += 1
                if patience_cnt >= DLGNN_HP['patience']:
                    print(f'  EarlyStop ep{epoch}')
                    break
        if best_sd:
            model.load_state_dict(best_sd)
        t0 = time.perf_counter()
        tp, tt, test_logits = evaluate(test_seqs, return_logits=True)
        pred_time = time.perf_counter() - t0
        test_proba = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
        metrics = compute_mc_metrics_full(tt, tp, test_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': method_name, 'n_classes': n_cls, 'benign_cls': ben_cls, 'pred_time_s': float(pred_time), 'n_test': int(len(tt)), 'method_family': 'DLGNN', 'fairness_mode': 'supervised_linegraph' if is_supervised else 'paper_aligned_linegraph', 'adaptation': 'Line-graph snapshots: each flow becomes a node; supervised loss uses all train labels.' if is_supervised else 'Line-graph snapshots: each flow becomes a node; semi-supervised loss uses 30% labeled train nodes; variable-size snapshots reset recurrent state because placeholders are not reproduced.', 'train_label_ratio': float(label_ratio), 'class_weighted_loss': True, 'class_weights': {str(i): float(class_weights[i].detach().cpu()) for i in range(n_cls)}})
        print(f"  MacroF1={metrics.get('macro_f1', 0):.4f}  MCC={metrics.get('mcc', 0):.4f}")
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        with open(out_dir / 'train_log.json', 'w') as f:
            json.dump(train_log, f, indent=2)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_true=tt, y_pred=tp, y_score=test_proba, logits=test_logits)
        (out_dir / 'checkpoint_path.txt').write_text(str(ckpt_path))
        return metrics

    def main():
        p = argparse.ArgumentParser()
        p.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        p.add_argument('--seeds', nargs='*', type=int, default=_settings['cli']['--seeds'])
        p.add_argument('--device', default=_settings['cli']['--device'])
        p.add_argument('--supervised', action='store_true', help='DLGNN supervised variant: mark 100%% train nodes as labeled.')
        p.add_argument('--label-ratio', type=float, default=_settings['cli']['--label-ratio'], help='Override DLGNN train label ratio. Default: paper-like 0.30, or 1.0 with --supervised.')
        p.add_argument('--data-root', default=_settings['cli']['--data-root'])
        p.add_argument('--rebuild-linegraphs', action='store_true')
        args = p.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
            _dr = Path(args.data_root)
            ADDITIONAL_V2['bot_v2']['our_graphs'] = _dr / 'v2' / 'BoT_IoT' / 'graphs_v2_701515'
            ADDITIONAL_V2['ton_v2']['our_graphs'] = _dr / 'v2' / 'ToN_IoT' / 'graphs_v2_701515'
            V3_DATASETS['bot_v3']['our_graphs'] = _dr / 'v3' / 'NF_BoT_IoT' / 'graphs_v3_unified'
            V3_DATASETS['cic_v3']['our_graphs'] = _dr / 'v3' / 'NF_CICIDS2018' / 'graphs_v3_unified'
            V3_DATASETS['ton_v3']['our_graphs'] = _dr / 'v3' / 'NF_ToN_IoT' / 'graphs_v3_unified'
            V3_DATASETS['unsw_v3']['our_graphs'] = _dr / 'v3' / 'NF_UNSW' / 'graphs_v3_unified'
            print(f'[data-root] {args.data_root}')
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if str(device).startswith('cuda') and (not torch.cuda.is_available()):
            print('[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU')
            device = 'cpu'
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            graph_dir = Path(_ALL_DS[ds_key]['our_graphs'])
            print(f"\n{'#' * 65}\n  {nice_name} [MC]\n{'#' * 65}")
            try:
                lg = get_or_build_lg_mc(ds_key, graph_dir, args.rebuild_linegraphs)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'  SKIP {ds_key} (LG build failed): {e}')
                continue
            label_ratio = 1.0 if args.supervised else args.label_ratio if args.label_ratio is not None else DLGNN_HP['label_ratio']
            method_name = 'dlgnn_sup_mc' if label_ratio >= 0.999 else 'dlgnn_mc'
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, lg, args.rebuild_linegraphs, label_ratio=label_ratio, method_name=method_name)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
    return main

def _cse_multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, importlib.util, json, os, random, sys, time
    from collections import defaultdict
    from pathlib import Path
    from typing import List
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import f1_score
    from torch_geometric.data import Data
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_clustering_metrics, save_loss_curve, save_checkpoint, compute_mc_metrics_full, save_all_artifacts
    DIDS_PATH = Path(str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt')))))
    DLGNN_SCRIPT = Path(str(RELEASE_ROOT / 'src' / 'dlgnn.py'))
    RESULTS_DIR = Path(str(RELEASE_ROOT)) / 'results' / 'v2' / 'cse' / 'dlgnn_mc_cw'
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    DLGNN_HP = _copy_settings(_settings['values']['DLGNN_HP'])
    TRAIN_FRAC = _copy_settings(_settings['values']['TRAIN_FRAC'])
    VAL_FRAC = _copy_settings(_settings['values']['VAL_FRAC'])

    def set_seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def load_dlgnn():
        spec = importlib.util.spec_from_file_location('dlgnn_module', str(DLGNN_SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod.DLGNN, mod.semisupervised_loss)

    def _build_line_graph(src_ids, dst_ids, features, labels):
        n = features.size(0)
        if n == 0:
            return Data(x=torch.zeros(0, features.size(1)), edge_index=torch.zeros(2, 0, dtype=torch.long), y=torch.zeros(0, dtype=torch.long))
        ip_to_flows: dict[int, list[int]] = defaultdict(list)
        for i, (s, d) in enumerate(zip(src_ids.tolist(), dst_ids.tolist())):
            ip_to_flows[s].append(i)
            ip_to_flows[d].append(i)
        eu, ev = ([], [])
        for flows in ip_to_flows.values():
            for a in range(len(flows)):
                for b in range(a + 1, len(flows)):
                    u, v = (flows[a], flows[b])
                    eu.extend([u, v])
                    ev.extend([v, u])
        ei = torch.tensor([eu, ev], dtype=torch.long) if eu else torch.zeros(2, 0, dtype=torch.long)
        return Data(x=features.float(), edge_index=ei, y=labels.long())

    def build_linegraphs_mc(pt_path: Path, window: int=200):
        td = torch.load(pt_path, weights_only=False, map_location='cpu')
        n = td.num_events
        n_tr = int(n * TRAIN_FRAC)
        n_va = int(n * VAL_FRAC)
        ranges = {'train': (0, n_tr), 'val': (n_tr, n_tr + n_va), 'test': (n_tr + n_va, n)}
        result: dict[str, List[Data]] = {}
        for split, (lo, hi) in ranges.items():
            graphs = []
            for start in range(lo, hi, window):
                end = min(start + window, hi)
                idx = torch.arange(start, end)
                lg = _build_line_graph(td.src[idx], td.dst[idx], td.msg[idx].float(), td.attack[idx])
                graphs.append(lg)
            result[split] = graphs
            print(f'  [{split}] {len(graphs)} snapshots', flush=True)
        return result

    def compute_train_class_weights(train_graphs: List[Data], device: str) -> torch.Tensor:
        all_labels = np.concatenate([g.y.numpy() for g in train_graphs if g.y.numel() > 0])
        present = np.unique(all_labels)
        weights_arr = compute_class_weight('balanced', classes=present, y=all_labels)
        w = np.ones(NUM_CLASSES, dtype=np.float32)
        for i, cls in enumerate(present):
            w[int(cls)] = weights_arr[i]
        w_min = w.min()
        if w_min > 0:
            w = np.clip(w / w_min, 1.0, 5.0)
        print(f'  Class weights (capped 5x): { {CLASS_NAMES[i]: round(float(w[i]), 2) for i in range(NUM_CLASSES)}}', flush=True)
        return torch.tensor(w, dtype=torch.float32, device=device)

    def add_labels_mask(graphs: List[Data], ratio: float) -> List[Data]:
        out = []
        for g in graphs:
            n = g.x.size(0)
            mask = torch.zeros(n, dtype=torch.bool)
            k = max(1, int(n * ratio))
            mask[torch.randperm(n)[:k]] = True
            gc = g.clone()
            gc.is_labeled = mask
            out.append(gc)
        return out

    def make_sequences(graphs: List[Data], seq_len: int, overlap: float):
        step = max(1, int(seq_len * (1 - overlap)))
        seqs = []
        for i in range(0, max(1, len(graphs) - seq_len + 1), step):
            seqs.append(graphs[i:i + seq_len])
        return seqs if seqs else [graphs]

    def run_one(seed: int, device: str, lg_cache_dir: Path):
        print(f"\n{'=' * 60}")
        print(f'  DLGNN MC (class_weights) -- NF-CSE-CIC-IDS2018-v2  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        lg_paths = {s: lg_cache_dir / f'{s}_linegraphs_mc.pt' for s in ('train', 'val', 'test')}
        if all((p.exists() for p in lg_paths.values())):
            print(f'  Chargement LG cache: {lg_cache_dir}')
            lg = {s: torch.load(p, weights_only=False) for s, p in lg_paths.items()}
        else:
            print('  Construction line-graphs multiclasse...')
            lg = build_linegraphs_mc(DIDS_PATH)
            lg_cache_dir.mkdir(parents=True, exist_ok=True)
            for s, graphs in lg.items():
                torch.save(graphs, lg_paths[s])
                print(f'  Saved {lg_paths[s].name} ({len(graphs)} snapshots)')
        train_raw = lg['train']
        val_raw = lg['val']
        test_raw = lg['test']
        if not train_raw:
            print('  WARN: 0 train snapshots -- abort')
            return None
        in_dim = train_raw[0].x.size(1)
        print(f'  Snaps train:{len(train_raw)} val:{len(val_raw)} test:{len(test_raw)}  in_dim={in_dim}  n_cls={NUM_CLASSES}', flush=True)
        class_weights = compute_train_class_weights(train_raw, device)
        train_labeled = add_labels_mask(train_raw, DLGNN_HP['label_ratio'])
        seq_len = DLGNN_HP['seq_len']
        overlap = DLGNN_HP['overlap']
        train_seqs = make_sequences(train_labeled, seq_len, overlap)
        val_seqs = make_sequences(val_raw, seq_len, overlap)
        test_seqs = make_sequences(test_raw, seq_len, overlap)
        DLGNNClass, semisup_loss = load_dlgnn()
        model = DLGNNClass(in_dim=in_dim, num_classes=NUM_CLASSES, hidden=DLGNN_HP['hidden_dim'], gcnii_layers=DLGNN_HP['num_layers'], gru_layers=2, alpha=DLGNN_HP['alpha'], theta=DLGNN_HP['theta'], dropout=DLGNN_HP['dropout'], drop_edge=DLGNN_HP['drop_edge']).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=DLGNN_HP['lr'], weight_decay=DLGNN_HP['weight_decay'])

        def move(seq):
            return [g.to(device) for g in seq]

        def train_epoch():
            model.train()
            total = 0.0
            perm = torch.randperm(len(train_seqs))
            for idx in perm:
                seq = move(train_seqs[idx.item()])
                outs = model(seq)
                loss = semisup_loss(outs, seq, class_weights=class_weights)
                optimizer.zero_grad()
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()
                total += loss.detach().item()
            return total / max(len(train_seqs), 1)

        @torch.no_grad()
        def evaluate(seqs, return_logits=False):
            model.eval()
            all_p, all_t, all_logits = ([], [], [])
            for seq in seqs:
                seq = move(seq)
                outs = model(seq)
                for logits_t, g in zip(outs, seq):
                    pred = logits_t.argmax(1).cpu().numpy()
                    true = g.y.cpu().numpy()
                    all_p.extend(pred)
                    all_t.extend(true)
                    if return_logits:
                        all_logits.append(logits_t.cpu())
            preds = np.array(all_p)
            trues = np.array(all_t)
            if return_logits:
                return (preds, trues, torch.cat(all_logits).numpy())
            return (preds, trues)
        best_vf1 = 0.0
        patience_cnt = 0
        best_sd = None
        train_log = []
        print(f"\nTraining ({DLGNN_HP['epochs']} epochs)...")
        for epoch in range(1, DLGNN_HP['epochs'] + 1):
            loss_val = train_epoch()
            vp, vt = evaluate(val_seqs)
            vf1 = float(f1_score(vt, vp, average='macro', zero_division=0))
            train_log.append({'epoch': epoch, 'train_loss': float(loss_val), 'val_macro_f1': float(vf1)})
            if epoch % 10 == 0 or epoch == 1:
                print(f'  E{epoch:02d} loss={loss_val:.4f} val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                patience_cnt = 0
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_cnt += 1
                if patience_cnt >= DLGNN_HP['patience']:
                    print(f'  EarlyStop ep{epoch}')
                    break
        if best_sd:
            model.load_state_dict(best_sd)
        t0 = time.perf_counter()
        tp, tt, test_logits = evaluate(test_seqs, return_logits=True)
        pred_time = time.perf_counter() - t0
        test_proba = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
        metrics = compute_mc_metrics_full(tt, tp, test_proba, benign_cls=BENIGN_CLS, class_names=CLASS_NAMES)
        metrics['pred_time_s'] = float(pred_time)
        clust = compute_clustering_metrics(test_logits, tt)
        metrics.update(clust)
        print(f'\n  Resultats seed={seed} :')
        print(f"    MacroF1  = {metrics['macro_f1']:.4f}")
        print(f"    WeightF1 = {metrics['weighted_f1']:.4f}")
        print(f"    MCC      = {metrics['mcc']:.4f}")
        print(f"    AUPRC    = {metrics.get('auprc_macro', float('nan')):.4f}")
        print(f"    Sil={metrics.get('silhouette', float('nan')):.3f}  DBI={metrics.get('dbi', float('nan')):.3f}  IDR={metrics.get('idr', float('nan')):.3f}")
        print(f"    FAR={metrics['far']:.4f}  IDR_det={metrics.get('idr', float('nan')):.4f}  Gmean={metrics['gmean']:.4f}", flush=True)
        out_dir = RESULTS_DIR / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method='dlgnn_mc_cw', dataset='NF-CSE-CIC-IDS2018-v2', y_pred=tp, y_true=tt, y_score=test_proba, embeddings=test_logits, logits=test_logits, metrics_dict=metrics, extra_meta={'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES, 'hp': DLGNN_HP, 'best_val_macro_f1': float(best_vf1), 'class_weights': {CLASS_NAMES[i]: float(class_weights[i]) for i in range(NUM_CLASSES)}}, history=train_log, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
        ckpt_path = RESULTS_DIR / f'seed{seed}' / 'checkpoint.pt'
        torch.save({'model': best_sd, 'best_val_macro_f1': float(best_vf1), 'hp': DLGNN_HP, 'num_classes': NUM_CLASSES, 'class_weights': class_weights.cpu()}, str(ckpt_path))
        print(f'  Checkpoint -> {ckpt_path}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--window', type=int, default=_settings['cli']['--window'])
        args = pa.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        lg_cache_dir = Path(str(RELEASE_ROOT)) / 'adapt_cache' / 'linegraphs_mc' / 'cse_v2'
        summary = {}
        for seed in args.seeds:
            try:
                m = run_one(seed, device, lg_cache_dir)
                if m:
                    summary[seed] = {'macro_f1': m['macro_f1'], 'weighted_f1': m['weighted_f1'], 'mcc': m['mcc'], 'auprc': m.get('auprc_macro', float('nan')), 'far': m['far'], 'gmean': m['gmean'], 'silhouette': m.get('silhouette', float('nan'))}
            except Exception as e:
                import traceback
                traceback.print_exc()
                summary[seed] = {'error': str(e)}
        print('\n' + '=' * 75)
        print(f"{'Seed':>6} {'MacroF1':>10} {'WeightF1':>10} {'MCC':>8} {'AUPRC':>8} {'FAR':>8} {'Gmean':>8} {'Sil':>7}")
        print('=' * 75)
        vals = []
        for s, m in summary.items():
            if 'error' in m:
                print(f"  {s:>4}  ERROR: {m['error']}")
            else:
                print(f"  {s:>4}  {m['macro_f1']:>10.4f} {m['weighted_f1']:>10.4f} {m['mcc']:>8.4f} {m['auprc']:>8.4f} {m['far']:>8.4f} {m['gmean']:>8.4f} {m['silhouette']:>7.3f}")
                vals.append(m)
        print('=' * 75)
        if vals:
            arr = np.array([v['macro_f1'] for v in vals])
            from evaluation import format_mean_std
            print(f'  MacroF1 : {format_mean_std(arr)}')
            arr = np.array([v['auprc'] for v in vals])
            print(f'  AUPRC   : {format_mean_std(arr)}')
        print('=' * 75)
    return main


def main(argv=None):
    return dispatch('dlgnn', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
