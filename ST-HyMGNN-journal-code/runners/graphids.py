from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse
    import json
    import os
    import sys
    import time
    import warnings
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    warnings.filterwarnings('ignore', message='The PyTorch API of nested tensors is in prototype stage')
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torch_geometric.data import Data as PyGData
    from torch_geometric.loader import LinkNeighborLoader
    SCRIPT_DIR = str(RELEASE_ROOT)
    GRAPHIDS_DIR = str(RELEASE_ROOT / 'src' / 'graphids')
    sys.path.insert(0, GRAPHIDS_DIR)
    from models.graphids import GraphIDS
    import utils.dataloaders_presplit as _gids_dl
    PreSplitNetFlowDataset = _gids_dl.PreSplitNetFlowDataset
    SequentialDataset = _gids_dl.SequentialDataset
    collate_fn = _gids_dl.collate_fn
    import utils.trainers as _gids_tr
    find_threshold = _gids_tr.find_threshold
    _collect_errors_and_labels = _gids_tr._collect_errors_and_labels
    sys.path.insert(0, SCRIPT_DIR)
    import importlib, types
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location('metrics_full', os.path.join(SCRIPT_DIR, 'utils', 'metrics_full.py'))
    _mmod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mmod)
    compute_all_metrics = _mmod.compute_all_metrics
    save_metrics_json = _mmod.save_metrics_json
    print_metrics_summary = _mmod.print_metrics_summary
    _spec2 = _ilu.spec_from_file_location('plots', os.path.join(SCRIPT_DIR, 'utils', 'plots.py'))
    _pmod = _ilu.module_from_spec(_spec2)
    _spec2.loader.exec_module(_pmod)
    save_all_plots = _pmod.save_all_plots
    _DATA_ROOT = os.environ.get('GRAPHIDS_DATA_ROOT', os.path.join(SCRIPT_DIR, 'data'))
    SPLIT_DIRS = {'bot': os.path.join(_DATA_ROOT, 'v3', 'NF_BoT_IoT', 'graphs_v3_unified'), 'cic': os.path.join(_DATA_ROOT, 'v3', 'NF_CICIDS2018', 'graphs_v3_unified'), 'ton': os.path.join(_DATA_ROOT, 'v3', 'NF_ToN_IoT', 'graphs_v3_unified'), 'unsw': os.path.join(_DATA_ROOT, 'v3', 'NF_UNSW_NB15', 'graphs_v3_unified')}
    NICE_NAMES = {'bot': 'NF-BoT-IoT-v3', 'cic': 'NF-CICIDS2018-v3', 'ton': 'NF-ToN-IoT-v3', 'unsw': 'NF-UNBW-v3'}
    DEFAULT_CFG = _copy_settings(_settings['values']['DEFAULT_CFG'])
    OFFICIAL_CFG = _copy_settings(_settings['values']['OFFICIAL_CFG'])
    DATASET_CFG_OVERRIDES = _copy_settings(_settings['values']['DATASET_CFG_OVERRIDES'])
    CKPT_DIR = os.path.join(SCRIPT_DIR, 'checkpoints_graphids')
    CACHE_DIR = os.path.join(SCRIPT_DIR, 'graphids_cache')

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def make_out_dir(ds_key, seed, out_method='graphids'):
        d = os.path.join(SCRIPT_DIR, 'results', 'v3', ds_key, out_method, f'seed{seed}')
        os.makedirs(os.path.join(d, 'plots'), exist_ok=True)
        return d

    def make_full_edge_loader(graph, batch_size, shuffle=False, drop_last=False):
        n_edges = int(graph.edge_index.size(1))
        if n_edges == 0:
            return []
        perm = torch.randperm(n_edges) if shuffle else torch.arange(n_edges)
        batches = []
        for start in range(0, n_edges, batch_size):
            idx = perm[start:start + batch_size]
            if drop_last and idx.numel() < batch_size:
                continue
            batches.append(PyGData(edge_index=graph.edge_index, edge_attr=graph.edge_attr, edge_label_index=graph.edge_index[:, idx], edge_label=graph.edge_labels[idx], edge_labels=graph.edge_labels[idx], num_nodes=graph.num_nodes))
        if drop_last and (not batches):
            idx = perm
            batches.append(PyGData(edge_index=graph.edge_index, edge_attr=graph.edge_attr, edge_label_index=graph.edge_index[:, idx], edge_label=graph.edge_labels[idx], edge_labels=graph.edge_labels[idx], num_nodes=graph.num_nodes))
        return batches

    def run_one(ds_key, cfg, seed, device, force_reload=False, out_method='graphids'):
        split_dir = SPLIT_DIRS[ds_key]
        processed_dir = os.path.join(CACHE_DIR, f'{ds_key}_seed{seed}')
        safe_method = out_method.replace('/', '_').replace('\\', '_')
        ckpt_path = os.path.join(CKPT_DIR, f'{safe_method}_{ds_key}_seed{seed}.ckpt')
        out_dir = make_out_dir(ds_key, seed, out_method)
        os.makedirs(CKPT_DIR, exist_ok=True)
        print(f"\n{'=' * 65}")
        print(f'  GraphIDS  |  {NICE_NAMES[ds_key]}  |  seed={seed}  |  method={out_method}')
        print(f"{'=' * 65}")
        set_seed(seed)
        dataset = PreSplitNetFlowDataset(split_dir=split_dir, processed_dir=processed_dir, data_type=cfg['data_type'], force_reload=force_reload)
        ndim_in = dataset.num_node_features
        edim_in = dataset.num_edge_features
        print(f'  node_feat={ndim_in}  edge_feat={edim_in}')
        model = GraphIDS(ndim_in=ndim_in, edim_in=edim_in, edim_out=cfg['edim_out'], embed_dim=cfg['ae_embedding_dim'], num_heads=cfg['num_heads'], num_layers=cfg['num_layers'], window_size=cfg['window_size'], dropout=cfg['dropout'], ae_dropout=cfg['ae_dropout'], positional_encoding=cfg['positional_encoding'], agg_type=cfg['agg_type'], mask_ratio=cfg['mask_ratio']).to(device)
        optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'weight_decay': cfg['weight_decay']}, {'params': model.transformer.parameters(), 'weight_decay': cfg['ae_weight_decay']}], lr=cfg['learning_rate'])
        start_epoch = 0
        threshold = None
        if os.path.exists(ckpt_path):
            print(f'  Checkpoint : {ckpt_path}')
            start_epoch, threshold = model.load_checkpoint(ckpt_path, optimizer)
            print(f'  Reprise epoch {start_epoch}')
        fanout_list = [cfg['fanout']] if cfg['fanout'] != -1 else [-1]
        n_workers = min(os.cpu_count() or 0, 4)

        def make_loader(graph, shuffle=False, drop_last=False):
            if cfg.get('loader') == 'fullbatch':
                return make_full_edge_loader(graph=graph, batch_size=cfg['batch_size'], shuffle=shuffle, drop_last=drop_last)
            return LinkNeighborLoader(data=graph, num_neighbors=fanout_list, edge_label_index=graph.edge_index, edge_label=graph.edge_labels, batch_size=cfg['batch_size'], shuffle=shuffle, num_workers=n_workers, pin_memory=device == 'cuda', persistent_workers=n_workers > 0, drop_last=drop_last)
        train_loader = make_loader(dataset.train_graph, shuffle=cfg['positional_encoding'] == 'None', drop_last=True)
        val_loader = make_loader(dataset.val_graph)
        test_loader = make_loader(dataset.test_graph)
        from tqdm import tqdm
        criterion = nn.MSELoss(reduction='none')
        best_pr_auc = -float('inf')
        cnt_wait = 0
        if start_epoch < cfg['num_epochs']:
            from sklearn.metrics import average_precision_score as ap_score
            print(f"  Entrainement {cfg['num_epochs']} epochs (patience={cfg['patience']})...")
            for epoch in tqdm(range(start_epoch + 1, cfg['num_epochs'] + 1), desc='Epochs'):
                model.train()
                total_train_loss = 0.0
                for batch in train_loader:
                    batch.batch_edge_couples = batch.edge_label_index.t()
                    batch = batch.to(device)
                    train_emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                    ae_loader = DataLoader(SequentialDataset(train_emb, window=cfg['window_size'], step=int(cfg['window_size'] * cfg['step_percent']), device=device), batch_size=cfg['ae_batch_size'], collate_fn=collate_fn)
                    acc_loss = torch.tensor(0.0, device=device)
                    n_seq = 0
                    for ae_batch, mask in ae_loader:
                        out = model.transformer(ae_batch, mask)
                        loss = criterion(out, ae_batch)
                        loss = torch.sum(loss * mask) / torch.sum(mask)
                        acc_loss += loss
                        n_seq += 1
                    if n_seq > 0:
                        loss = acc_loss / n_seq
                        total_train_loss += loss.item()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad()
                total_train_loss /= max(len(train_loader), 1)
                _, val_errors, val_labels = _collect_errors_and_labels(model, val_loader, cfg['ae_batch_size'], cfg['window_size'], device)
                val_pr_auc = ap_score(val_labels.cpu(), val_errors.cpu())
                threshold = find_threshold(val_errors, val_labels, method='supervised')
                if val_pr_auc >= best_pr_auc:
                    model.save_checkpoint(ckpt_path, optimizer=optimizer, epoch=epoch, threshold=threshold)
                if val_pr_auc > best_pr_auc:
                    best_pr_auc = val_pr_auc
                    cnt_wait = 0
                else:
                    cnt_wait += 1
                if cnt_wait >= cfg['patience']:
                    print(f'  Early stopping epoch {epoch}')
                    break
            chk = torch.load(ckpt_path, weights_only=True)
            model.load_state_dict(chk['model_state_dict'])
            threshold = chk['threshold']
        else:
            print("  Deja entraine, passage a l'evaluation.")
        print('  Evaluation test...', flush=True)
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, errors, labels = _collect_errors_and_labels(model, test_loader, cfg['ae_batch_size'], cfg['window_size'], device)
        if device == 'cuda':
            torch.cuda.synchronize()
        pred_time = time.perf_counter() - t0
        if threshold is None:
            threshold = float(errors.mean().item())
        y_np = labels.cpu().numpy().astype(int)
        scores = errors.cpu().numpy()
        preds = (scores > threshold).astype(int)
        sc_min, sc_max = (scores.min(), scores.max())
        proba_pos = (scores - sc_min) / (sc_max - sc_min + 1e-09)
        y_proba_2d = np.stack([1 - proba_pos, proba_pos], axis=1)
        metrics = compute_all_metrics(y_true=y_np, y_pred=preds, y_proba=y_proba_2d)
        metrics['dataset'] = NICE_NAMES[ds_key]
        metrics['seed'] = int(seed)
        metrics['threshold'] = float(threshold)
        metrics['pred_time_s'] = float(pred_time)
        metrics['n_test'] = int(len(y_np))
        metrics['n_attack'] = int(y_np.sum())
        metrics['model'] = out_method
        metrics['split'] = '70/15/15'
        metrics['version'] = 'v3'
        metrics['graphids_profile'] = cfg.get('profile', 'adapted')
        metrics['hp'] = {k: cfg[k] for k in ['num_epochs', 'patience', 'learning_rate', 'weight_decay', 'ae_weight_decay', 'edim_out', 'ae_embedding_dim', 'num_heads', 'num_layers', 'dropout', 'ae_dropout', 'mask_ratio', 'batch_size', 'ae_batch_size', 'loader'] if k in cfg}
        metrics['fairness_mode'] = 'official_graphids_binary' if cfg.get('profile') == 'official' else 'adapted_graphids_binary'
        metrics['adaptation'] = 'GraphIDS binary with official hyperparameters; full-edge batching is used to avoid the LinkNeighborLoader torch-sparse/pyg-lib dependency on Narval.' if cfg.get('profile') == 'official' else 'GraphIDS binary adaptation using the repository default hyperparameters.'
        save_metrics_json(metrics, os.path.join(out_dir, 'metrics.json'))
        np.savez_compressed(os.path.join(out_dir, 'predictions.npz'), y_true=y_np, y_pred=preds, y_proba=y_proba_2d, scores=scores, threshold=np.array([threshold]))
        save_all_plots(out_dir=os.path.join(out_dir, 'plots'), y_true=y_np, y_pred=preds, y_proba=y_proba_2d, title_prefix=f'{NICE_NAMES[ds_key]} GraphIDS seed{seed}')
        print_metrics_summary(metrics, method_name=f'GraphIDS {NICE_NAMES[ds_key]} seed{seed}')
        print(f'  --> Resultats : {out_dir}', flush=True)
        return metrics

    def main():
        parser = argparse.ArgumentParser(description='GraphIDS sur NF v3 (split 70/15/15)')
        parser.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=['bot', 'cic', 'ton', 'unsw'])
        parser.add_argument('--seed', type=int, default=_settings['cli']['--seed'])
        parser.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        parser.add_argument('--force-reload', action='store_true')
        parser.add_argument('--device', type=str, default=_settings['cli']['--device'])
        parser.add_argument('--data-root', type=str, default=_settings['cli']['--data-root'], help='Path to the prepared data root.')
        parser.add_argument('--profile', choices=['adapted', 'official'], default=_settings['cli']['--profile'], help='official = GraphIDS reference hyperparameters')
        parser.add_argument('--out-method', default=_settings['cli']['--out-method'], help='Output method folder, e.g. graphids_official')
        parser.add_argument('--loader', choices=['neighbor', 'fullbatch'], default=_settings['cli']['--loader'], help='fullbatch avoids Narval torch-sparse/pyg-lib dependency')
        parser.add_argument('--no-dataset-overrides', action='store_true', help='Disable local per-dataset GraphIDS overrides')
        parser.add_argument('--dropout', type=float, default=_settings['cli']['--dropout'])
        parser.add_argument('--ae-dropout', type=float, default=_settings['cli']['--ae-dropout'])
        parser.add_argument('--ae-embedding-dim', type=int, default=_settings['cli']['--ae-embedding-dim'])
        parser.add_argument('--ae-weight-decay', type=float, default=_settings['cli']['--ae-weight-decay'])
        parser.add_argument('--patience', type=int, default=_settings['cli']['--patience'])
        args = parser.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[device] {device}  |  GPU: {(torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A')}")
        if args.data_root:
            nonlocal SPLIT_DIRS
            SPLIT_DIRS = {'bot': os.path.join(args.data_root, 'v3', 'NF_BoT_IoT', 'graphs_v3_unified'), 'cic': os.path.join(args.data_root, 'v3', 'NF_CICIDS2018', 'graphs_v3_unified'), 'ton': os.path.join(args.data_root, 'v3', 'NF_ToN_IoT', 'graphs_v3_unified'), 'unsw': os.path.join(args.data_root, 'v3', 'NF_UNSW', 'graphs_v3_unified')}
            print(f'[data-root] {args.data_root}')
        seeds = args.seeds if args.seeds else [args.seed]
        summary = {}
        out_method = args.out_method or ('graphids_official' if args.profile == 'official' else 'graphids')
        base_cfg = dict(DEFAULT_CFG)
        if args.profile == 'official':
            base_cfg.update(OFFICIAL_CFG)
        base_cfg['profile'] = args.profile
        if args.loader is not None:
            base_cfg['loader'] = args.loader
        for arg_name, cfg_name in [('dropout', 'dropout'), ('ae_dropout', 'ae_dropout'), ('ae_embedding_dim', 'ae_embedding_dim'), ('ae_weight_decay', 'ae_weight_decay'), ('patience', 'patience')]:
            val = getattr(args, arg_name)
            if val is not None:
                base_cfg[cfg_name] = val
        print(f"[profile] {args.profile}  [out-method] {out_method}  [loader] {base_cfg['loader']}")
        print('[GraphIDS HP] ' + json.dumps({k: base_cfg[k] for k in ['dropout', 'ae_dropout', 'ae_embedding_dim', 'ae_weight_decay', 'patience', 'loader']}))
        for seed in seeds:
            for ds_key in args.datasets:
                key = f'{ds_key}_seed{seed}'
                cfg = dict(base_cfg)
                if not args.no_dataset_overrides and args.profile != 'official':
                    cfg.update(DATASET_CFG_OVERRIDES.get(ds_key, {}))
                try:
                    m = run_one(ds_key, cfg, seed, device, args.force_reload, out_method=out_method)
                    summary[key] = m
                except Exception as e:
                    import traceback
                    print(f'\nERROR [{key}]: {e}')
                    traceback.print_exc()
                    summary[key] = {'error': str(e)}
        print(f"\n{'=' * 85}")
        print(f"{'Dataset':<22} {'Seed':>4} {'F1-macro':>10} {'F1-w':>8} {'MCC':>8} {'ROC-AUC':>9} {'AUPRC':>8}")
        print('=' * 85)
        for key, m in summary.items():
            if 'error' in m:
                print(f"  {key:<30}  ERROR: {m['error'][:40]}")
            else:
                print(f"  {m.get('dataset', '?'):<20} {m.get('seed', 0):>4}  {m.get('f1_macro', 0):>10.4f}  {m.get('f1_weighted', 0):>8.4f}  {m.get('mcc', 0):>8.4f}  {m.get('roc_auc', 0):>9.4f}  {m.get('auprc_global', 0):>8.4f}")
        print('=' * 85)
        out_summary = os.path.join(SCRIPT_DIR, 'results', 'v3', f"summary_graphids_seeds{'_'.join((str(s) for s in seeds))}.json")
        os.makedirs(os.path.dirname(out_summary), exist_ok=True)
        with open(out_summary, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=float)
        print(f'\nSummary sauvegarde -> {out_summary}')
    return main

def _multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time
    from copy import deepcopy
    from pathlib import Path
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score, average_precision_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.utils.data import DataLoader as TorchDataLoader
    from torch_geometric.data import Data as PyGData
    SCRIPT_DIR = RELEASE_ROOT
    sys.path.insert(0, str(SCRIPT_DIR))
    GRAPHIDS_LIB = RELEASE_ROOT / 'src' / 'graphids'
    sys.path.insert(0, str(GRAPHIDS_LIB))
    from models.graphids import GraphIDS
    from utils.dataloaders_presplit import SequentialDataset, collate_fn
    from utils.trainers import calculate_errors
    from eval_utils import compute_mc_metrics_full
    from adapt.load_our_split import REGISTRY, override_registry_root, BENIGN_ATK, N_CLASSES_MC, CIC_V3_GROUPING
    from dids_setup import ADDITIONAL_V2, V3_DATASETS
    _ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}
    RESULTS_DIR = SCRIPT_DIR / 'results'
    CKPT_DIR = SCRIPT_DIR / 'checkpoints_graphids_mc'
    P1_HP = _copy_settings(_settings['values']['P1_HP'])
    P2_HP = _copy_settings(_settings['values']['P2_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _build_static_graphs(graph_dir: Path, ds_key: str, n_cls: int, ben_cls: int):
        result = {}
        for split in ('train', 'val', 'test'):
            pt = graph_dir / f'{split}_graphs.pt'
            assert pt.exists(), f'Manquant: {pt}'
            snapshots = torch.load(pt, weights_only=False, map_location='cpu')
            all_ei = []
            all_ea = []
            all_y = []
            offset = 0
            for g in snapshots:
                if g.edge_index.size(1) == 0:
                    continue
                ei = g.edge_index
                ea = g.edge_attr
                y = g.y.clone().long()
                if ds_key == 'cic_v3':
                    y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()], dtype=torch.long)
                y[y < 0] = ben_cls
                all_ei.append(ei + offset)
                all_ea.append(ea)
                all_y.append(y)
                offset += g.num_nodes
            if not all_ei:
                result[split] = None
                continue
            big_ei = torch.cat(all_ei, dim=1)
            big_ea = torch.cat(all_ea, dim=0)
            big_y = torch.cat(all_y, dim=0)
            num_nodes = int(big_ei.max().item()) + 1
            result[split] = PyGData(edge_index=big_ei, edge_attr=big_ea, edge_labels=big_y, num_nodes=num_nodes)
            n_e = big_ei.shape[1]
            print(f'  [{split}] {n_e:,} edges  nodes={num_nodes:,}', flush=True)
        return result

    def _make_loader(g: PyGData, batch_size: int, shuffle: bool=False):
        n = g.edge_index.size(1)
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        batches = []
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            batches.append(PyGData(edge_index=g.edge_index, edge_attr=g.edge_attr, num_nodes=g.num_nodes, edge_label_index=g.edge_index[:, idx], edge_label=g.edge_labels[idx]))
        return batches

    def _filter_benign(g: PyGData, ben_cls: int) -> PyGData:
        mask = g.edge_labels == ben_cls
        return PyGData(edge_index=g.edge_index[:, mask], edge_attr=g.edge_attr[mask], edge_labels=g.edge_labels[mask], num_nodes=g.num_nodes)

    def _make_model(edim_in: int, hp: dict, device):
        model = GraphIDS(ndim_in=1, edim_in=edim_in, edim_out=hp['edim_out'], embed_dim=hp['ae_embedding_dim'], num_heads=hp['num_heads'], num_layers=hp['num_layers'], window_size=hp['window_size'], dropout=hp['dropout'], ae_dropout=hp['ae_dropout'], positional_encoding=hp['positional_encoding'], agg_type=hp['agg_type'], mask_ratio=hp['mask_ratio']).to(device)
        optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'weight_decay': hp['weight_decay']}, {'params': model.transformer.parameters(), 'weight_decay': hp['ae_weight_decay']}], lr=hp['learning_rate'])
        return (model, optimizer)

    @torch.no_grad()
    def _collect_mae_errors(model, loader, hp, device, ben_cls):
        model.eval()
        all_emb, all_lbl_bin, all_err = ([], [], [])
        for batch in loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
            all_emb.append(emb.cpu().numpy())
            lbl = batch.edge_label.cpu().numpy()
            all_lbl_bin.append((lbl != ben_cls).astype(int))
            ae_ds = SequentialDataset(emb, hp['window_size'], device, step=hp['window_size'])
            ae_ldr = TorchDataLoader(ae_ds, batch_size=hp['ae_batch_size'], collate_fn=collate_fn)
            errs = []
            for ab, mask in ae_ldr:
                out = model.transformer(ab, mask)
                errs.append(calculate_errors(out, ab, mask).cpu().numpy())
            all_err.append(np.concatenate(errs) if errs else np.zeros(len(lbl)))
        return (np.concatenate(all_emb) if all_emb else np.zeros((0, hp['ae_embedding_dim'])), np.concatenate(all_lbl_bin) if all_lbl_bin else np.zeros(0, int), np.concatenate(all_err) if all_err else np.zeros(0))

    @torch.no_grad()
    def collect_encoder_embeddings(model, loader, device):
        model.eval()
        all_emb, all_lbl = ([], [])
        for batch in loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
            all_emb.append(emb.cpu().numpy())
            all_lbl.append(batch.edge_label.cpu().numpy())
        return (np.concatenate(all_emb) if all_emb else np.zeros((0, 1)), np.concatenate(all_lbl) if all_lbl else np.zeros(0, int))

    def run_phase1(model, optimizer, train_ldr_ben, val_ldr, hp, ckpt_path, device, ben_cls):
        criterion = nn.MSELoss(reduction='none')
        best_pr = -float('inf')
        cnt_wait = 0
        if ckpt_path.exists():
            print(f'  Phase1 checkpoint trouvé : {ckpt_path.name}')
            chk = torch.load(str(ckpt_path), weights_only=True)
            model.load_state_dict(chk['model_state_dict'])
            return model
        for epoch in range(1, hp['num_epochs'] + 1):
            model.train()
            total = 0.0
            n_b = 0
            for batch in train_ldr_ben:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                ae_ds = SequentialDataset(emb, hp['window_size'], device, step=int(hp['window_size'] * hp['step_percent']))
                ae_ldr = TorchDataLoader(ae_ds, batch_size=hp['ae_batch_size'], collate_fn=collate_fn)
                acc = torch.tensor(0.0, device=device)
                n_seq = 0
                for ab, mask in ae_ldr:
                    out = model.transformer(ab, mask)
                    loss = criterion(out, ab)
                    loss = torch.sum(loss * mask) / torch.sum(mask)
                    acc += loss
                    n_seq += 1
                if n_seq > 0:
                    loss = acc / n_seq
                    total += loss.item()
                    n_b += 1
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            _, val_lbl_bin, val_errs = _collect_mae_errors(model, val_ldr, hp, device, ben_cls)
            try:
                val_pr = float(average_precision_score(val_lbl_bin, val_errs))
            except Exception:
                val_pr = 0.0
            print(f'  [P1 ep{epoch:3d}] loss={total / max(n_b, 1):.4f}  val_AUPRC={val_pr:.4f}', flush=True)
            if val_pr >= best_pr:
                model.save_checkpoint(str(ckpt_path), optimizer=optimizer, epoch=epoch, threshold=None)
            if val_pr > best_pr:
                best_pr = val_pr
                cnt_wait = 0
            else:
                cnt_wait += 1
                if cnt_wait >= hp['patience']:
                    print(f'  Phase1 EarlyStop ep{epoch}')
                    break
        chk = torch.load(str(ckpt_path), weights_only=True)
        model.load_state_dict(chk['model_state_dict'])
        return model

    class FocalLoss(nn.Module):

        def __init__(self, weight=None, gamma=2.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight

        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
            pt = torch.exp(-ce)
            return ((1 - pt) ** self.gamma * ce).mean()

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls):
            super().__init__()
            h = max(128, in_dim)
            self.net = nn.Sequential(nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h // 2, n_cls))

        def forward(self, x):
            return self.net(x)

    def run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, n_cls, hp, device):
        _w = compute_class_weight('balanced', classes=np.arange(n_cls), y=tr_lbl)
        w_min = _w.min()
        if w_min > 0:
            _w = np.clip(_w / w_min, 1.0, 5.0)
        cw = torch.FloatTensor(_w.astype(np.float32)).to(device)
        clf = EdgeClassifier(tr_emb.shape[1], n_cls).to(device)
        focal = FocalLoss(weight=cw, gamma=hp['focal_gamma'])
        opt = torch.optim.Adam(clf.parameters(), lr=hp['clf_lr'])
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=15, min_lr=1e-06)
        X_tr = torch.FloatTensor(tr_emb)
        Y_tr = torch.LongTensor(tr_lbl)
        X_va = torch.FloatTensor(va_emb).to(device)
        best_vf1 = -1.0
        best_sd = None
        no_imp = 0
        for ep in range(1, hp['clf_epochs'] + 1):
            clf.train()
            perm = torch.randperm(len(X_tr))
            ep_loss = 0.0
            nb = 0
            for i in range(0, len(X_tr), hp['clf_batch']):
                xb = X_tr[perm[i:i + hp['clf_batch']]].to(device)
                yb = Y_tr[perm[i:i + hp['clf_batch']]].to(device)
                if len(xb) < 2:
                    continue
                opt.zero_grad()
                loss = focal(clf(xb), yb)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                nb += 1
            clf.eval()
            with torch.no_grad():
                vp = clf(X_va).argmax(1).cpu().numpy()
            vf1 = float(f1_score(va_lbl, vp, average='macro', zero_division=0))
            sch.step(vf1)
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = deepcopy(clf.state_dict())
                no_imp = 0
            else:
                no_imp += 1
            if ep % 20 == 0 or ep == 1:
                print(f'  [P2 ep{ep:3d}] loss={ep_loss / max(nb, 1):.4f}  val_F1={vf1:.4f}', flush=True)
            if no_imp >= hp['clf_patience']:
                print(f'  P2 EarlyStop ep{ep}')
                break
        if best_sd:
            clf.load_state_dict(best_sd)
        return (clf, best_vf1)

    def run_phase2b(model, clf, train_ldr_full, val_ldr, n_cls, tr_lbl, hp, device, ben_cls):
        print('\n  Phase 2b — E2E fine-tuning ...')
        _w = compute_class_weight('balanced', classes=np.arange(n_cls), y=tr_lbl)
        _w = np.clip(_w / _w.min(), 1.0, 5.0) if _w.min() > 0 else _w
        cw = torch.FloatTensor(_w.astype(np.float32)).to(device)
        focal = FocalLoss(weight=cw, gamma=hp['focal_gamma'])
        opt = torch.optim.Adam([{'params': model.encoder.parameters(), 'lr': hp['e2e_lr_enc']}, {'params': clf.parameters(), 'lr': hp['e2e_lr_clf']}])
        best_vf1 = -1.0
        best_clf_sd = None
        best_enc_sd = None
        no_imp = 0
        for ep in range(1, hp['e2e_epochs'] + 1):
            model.train()
            clf.train()
            ep_loss = 0.0
            nb = 0
            for batch in train_ldr_full:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                loss = focal(clf(emb), batch.edge_label.long())
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                nb += 1
            model.eval()
            clf.eval()
            va_pred, va_lbl_arr = ([], [])
            with torch.no_grad():
                for batch in val_ldr:
                    batch.batch_edge_couples = batch.edge_label_index.t()
                    batch = batch.to(device)
                    emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                    va_pred.append(clf(emb).argmax(1).cpu().numpy())
                    va_lbl_arr.append(batch.edge_label.cpu().numpy())
            vp = np.concatenate(va_pred)
            vl = np.concatenate(va_lbl_arr)
            vf1 = float(f1_score(vl, vp, average='macro', zero_division=0))
            if vf1 > best_vf1:
                best_vf1 = vf1
                no_imp = 0
                best_clf_sd = deepcopy(clf.state_dict())
                best_enc_sd = deepcopy(model.encoder.state_dict())
            else:
                no_imp += 1
            print(f'  [P2b ep{ep:2d}] loss={ep_loss / max(nb, 1):.4f}  val_F1={vf1:.4f}', flush=True)
            if no_imp >= hp['e2e_patience']:
                print(f'  P2b EarlyStop ep{ep}')
                break
        if best_clf_sd:
            clf.load_state_dict(best_clf_sd)
        if best_enc_sd:
            model.encoder.load_state_dict(best_enc_sd)
        return best_vf1

    def run_one(ds_key: str, nice_name: str, seed: int, device: str, graphs: dict):
        print(f"\n{'=' * 60}")
        print(f'  GraphIDS MC — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        n_cls = N_CLASSES_MC[ds_key]
        ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != 'cic_v3' else 0
        hp = P1_HP
        train_g = graphs['train']
        val_g = graphs['val']
        test_g = graphs['test']
        if train_g is None or val_g is None or test_g is None:
            print('  SKIP: graphe manquant')
            return None
        edim_in = train_g.edge_attr.size(1)
        train_g_ben = _filter_benign(train_g, ben_cls)
        n_ben = train_g_ben.edge_index.size(1)
        print(f'  edim_in={edim_in}  n_cls={n_cls}  ben_cls={ben_cls}')
        print(f'  Phase1 train: {n_ben:,} benign edges (sur {train_g.edge_index.size(1):,} total)')
        tr_ldr_ben = _make_loader(train_g_ben, hp['batch_size'], shuffle=True)
        tr_ldr_full = _make_loader(train_g, hp['batch_size'], shuffle=False)
        va_ldr = _make_loader(val_g, hp['batch_size'])
        te_ldr = _make_loader(test_g, hp['batch_size'])
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        ckpt_p1 = CKPT_DIR / ds_key / f'seed{seed}_phase1.pt'
        ckpt_p1.parent.mkdir(parents=True, exist_ok=True)
        model, optimizer = _make_model(edim_in, hp, device)
        model = run_phase1(model, optimizer, tr_ldr_ben, va_ldr, hp, ckpt_p1, device, ben_cls)
        print('\n  Collecte embeddings encodeur ...')
        tr_emb, tr_lbl = collect_encoder_embeddings(model, tr_ldr_full, device)
        va_emb, va_lbl = collect_encoder_embeddings(model, va_ldr, device)
        te_emb, te_lbl = collect_encoder_embeddings(model, te_ldr, device)
        print(f'  Train={tr_emb.shape}  Val={va_emb.shape}  Test={te_emb.shape}')
        print('\n  Phase 2 — EdgeClassifier MC ...')
        clf, best_vf1_p2 = run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, n_cls, P2_HP, device)
        best_vf1_e2e = run_phase2b(model, clf, tr_ldr_full, va_ldr, n_cls, tr_lbl, P2_HP, device, ben_cls)
        te_emb2, te_lbl2 = collect_encoder_embeddings(model, te_ldr, device)
        clf.eval()
        X_te = torch.FloatTensor(te_emb2).to(device)
        with torch.no_grad():
            te_logits = clf(X_te)
            te_proba = torch.softmax(te_logits, dim=-1).cpu().numpy()
            te_pred = te_logits.argmax(1).cpu().numpy()
        metrics = compute_mc_metrics_full(te_lbl2, te_pred, te_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'graphids_mc', 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_f1_p2': float(best_vf1_p2), 'best_val_f1_e2e': float(best_vf1_e2e), 'n_benign_train': int(n_ben), 'method_family': 'GraphIDS', 'fairness_mode': 'graphids_phase1_benign_plus_adapted_mc_head', 'adaptation': 'Phase 1 follows GraphIDS benign-only MAE training; multiclass uses a downstream edge classifier on learned flow embeddings.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        out_dir = RESULTS_DIR / grp / ds_short / 'graphids_mc' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=te_pred, y_true=te_lbl2, y_score=te_proba, embeddings=te_emb2)
        torch.save({'clf': clf.state_dict(), 'seed': seed, 'p1_ckpt': str(ckpt_p1)}, str(out_dir / 'checkpoint.pt'))
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        args = pa.parse_args()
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
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            graph_dir = Path(_ALL_DS[ds_key]['our_graphs'])
            n_cls = N_CLASSES_MC[ds_key]
            ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != 'cic_v3' else 0
            print(f"\n{'#' * 65}\n  {nice_name} [GraphIDS MC]\n{'#' * 65}")
            print(f'  Chargement depuis {graph_dir} ...')
            try:
                graphs = _build_static_graphs(graph_dir, ds_key, n_cls, ben_cls)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'  SKIP {ds_key} (build failed): {e}')
                continue
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, graphs)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return main

def _cse_multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time
    from pathlib import Path
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score, roc_auc_score, confusion_matrix
    from torch.utils.data import DataLoader as TorchDataLoader
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    GRAPHIDS_VS_OURS = str(RELEASE_ROOT)
    sys.path.insert(0, GRAPHIDS_VS_OURS)
    GRAPHIDS_LIB = str(RELEASE_ROOT / 'src' / 'graphids')
    sys.path.insert(0, GRAPHIDS_LIB)
    from models.graphids import GraphIDS
    from utils.dataloaders_presplit import SequentialDataset, collate_fn
    from utils.trainers import calculate_errors
    from torch_geometric.data import Data as PyGData
    PT_PATH = str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt'))))
    CACHE_DIR = Path(GRAPHIDS_VS_OURS) / 'adapt_cache' / 'graphids_mc' / 'cse'
    RESULTS_BASE = Path(GRAPHIDS_VS_OURS) / 'results' / 'v2' / 'cse' / 'graphids_sup_mc'
    SEEDS = _copy_settings(_settings['values']['SEEDS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    N_CLS = _copy_settings(_settings['values']['N_CLS'])
    P1_HP = _copy_settings(_settings['values']['P1_HP'])
    P2_HP = _copy_settings(_settings['values']['P2_HP'])
    P2B_HP = _copy_settings(_settings['values']['P2B_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _build_graphs():
        print(f'Création cache graphes MC dans {CACHE_DIR} ...')
        data = torch.load(PT_PATH, map_location='cpu', weights_only=False)
        idx = torch.argsort(data.t)
        src = data.src[idx].long()
        dst = data.dst[idx].long()
        msg = data.msg[idx].float()
        atk = data.attack[idx].long()
        n = len(src)
        n_tr = int(n * 0.7)
        n_val = int(n * 0.15)
        all_nodes = torch.unique(torch.cat([src, dst]))
        rmap = torch.zeros(int(all_nodes.max().item()) + 1, dtype=torch.long)
        rmap[all_nodes] = torch.arange(len(all_nodes))
        src_r = rmap[src]
        dst_r = rmap[dst]
        N = len(all_nodes)
        tr_msg = msg[:n_tr]
        tr_lbl = atk[:n_tr]
        ben_mask = tr_lbl == BENIGN_CLS
        fit_msg = tr_msg[ben_mask] if ben_mask.sum() > 10 else tr_msg
        mu = fit_msg.mean(0, keepdim=True)
        std = fit_msg.std(0, keepdim=True).clamp(min=1e-06)
        msg_n = (msg - mu) / std
        ei = torch.stack([src_r, dst_r], dim=0)

        def make(lo, hi):
            i = torch.arange(lo, hi)
            return PyGData(edge_index=ei[:, i], edge_attr=msg_n[i], edge_labels=atk[i], num_nodes=N)
        train_g = make(0, n_tr)
        val_g = make(n_tr, n_tr + n_val)
        test_g = make(n_tr + n_val, n)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(train_g, CACHE_DIR / 'train_graph.pt')
        torch.save(val_g, CACHE_DIR / 'val_graph.pt')
        torch.save(test_g, CACHE_DIR / 'test_graph.pt')
        print(f'  Train={n_tr:,}  Val={n_val:,}  Test={n - n_tr - n_val:,}  N_nodes={N:,}')
        for split, g in [('train', train_g), ('val', val_g), ('test', test_g)]:
            u, c = g.edge_labels.unique(return_counts=True)
            info = '  '.join((f'{CLASS_NAMES[int(k)]}={int(v)}' for k, v in zip(u, c)))
            print(f'  {split}: {info}')
        return (train_g, val_g, test_g)

    def get_static_graphs():
        if not (CACHE_DIR / 'train_graph.pt').exists():
            return _build_graphs()
        return (torch.load(CACHE_DIR / 'train_graph.pt', weights_only=False), torch.load(CACHE_DIR / 'val_graph.pt', weights_only=False), torch.load(CACHE_DIR / 'test_graph.pt', weights_only=False))

    def make_loader(g, batch_size, shuffle=False):
        n = g.edge_index.size(1)
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        return [PyGData(edge_index=g.edge_index, edge_attr=g.edge_attr, num_nodes=g.num_nodes, edge_label_index=g.edge_index[:, perm[s:s + batch_size]], edge_label=g.edge_labels[perm[s:s + batch_size]]) for s in range(0, n, batch_size)]

    def filter_benign(g):
        mask = g.edge_labels == BENIGN_CLS
        return PyGData(edge_index=g.edge_index[:, mask], edge_attr=g.edge_attr[mask], edge_labels=g.edge_labels[mask], num_nodes=g.num_nodes)

    def compute_mc_metrics(y_true, y_pred, y_score):
        from evaluation import compute_mc_metrics_full
        return compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=BENIGN_CLS)

    def make_model_and_optimizer(edim_in, hp, device):
        model = GraphIDS(ndim_in=1, edim_in=edim_in, edim_out=hp['edim_out'], embed_dim=hp['ae_embedding_dim'], num_heads=hp['num_heads'], num_layers=hp['num_layers'], window_size=hp['window_size'], dropout=hp['dropout'], ae_dropout=hp['ae_dropout'], positional_encoding=hp['positional_encoding'], agg_type=hp['agg_type'], mask_ratio=hp['mask_ratio']).to(device)
        optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'weight_decay': hp['weight_decay']}, {'params': model.transformer.parameters(), 'weight_decay': hp['ae_weight_decay']}], lr=hp['learning_rate'])
        return (model, optimizer)

    def run_phase1(model, optimizer, train_loader, val_loader, hp, ckpt_path, device, restart_check_ep=30, restart_auprc_thr=0.5):
        from sklearn.metrics import average_precision_score as aps
        criterion = nn.MSELoss(reduction='none')
        best_pr = -float('inf')
        cnt_wait = 0
        train_log = []
        for epoch in range(1, hp['num_epochs'] + 1):
            model.train()
            total_loss = 0.0
            n_b = 0
            for batch in train_loader:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                ae_ds = SequentialDataset(emb, hp['window_size'], device, step=int(hp['window_size'] * hp['step_percent']))
                ae_ldr = TorchDataLoader(ae_ds, batch_size=hp['ae_batch_size'], collate_fn=collate_fn)
                acc = torch.tensor(0.0, device=device)
                n_seq = 0
                for ab, mask in ae_ldr:
                    out = model.transformer(ab, mask)
                    loss = criterion(out, ab)
                    loss = torch.sum(loss * mask) / torch.sum(mask)
                    acc += loss
                    n_seq += 1
                if n_seq > 0:
                    loss = acc / n_seq
                    total_loss += loss.item()
                    n_b += 1
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            val_embs, val_lbls_bin, val_errors = _collect_mae_errors(model, val_loader, hp, device)
            val_pr = float(aps(val_lbls_bin, val_errors))
            train_log.append({'epoch': epoch, 'train_loss': total_loss / max(n_b, 1), 'val_auprc': val_pr})
            print(f'  [P1 ep {epoch:3d}] loss={total_loss / max(n_b, 1):.4f}  val_AUPRC={val_pr:.4f}', flush=True)
            if val_pr >= best_pr:
                model.save_checkpoint(str(ckpt_path), optimizer=optimizer, epoch=epoch, threshold=None)
            if val_pr > best_pr:
                best_pr = val_pr
                cnt_wait = 0
            else:
                cnt_wait += 1
                if cnt_wait >= hp['patience']:
                    print(f'  EarlyStop Phase1 @ ep {epoch}')
                    break
            if epoch == restart_check_ep and best_pr < restart_auprc_thr:
                print(f'  ⚠ Phase1 mauvais départ ({best_pr:.3f} < {restart_auprc_thr}) → restart', flush=True)
                return (None, best_pr)
        chk = torch.load(str(ckpt_path), weights_only=True)
        model.load_state_dict(chk['model_state_dict'])
        return (train_log, best_pr)

    def run_phase1_with_restarts(edim_in, train_loader, val_loader, hp, ckpt_path, device, seed, n_restarts=3, restart_check_ep=30, restart_auprc_thr=0.5):
        for attempt in range(n_restarts):
            torch.manual_seed(seed + attempt * 1000)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + attempt * 1000)
            model, optimizer = make_model_and_optimizer(edim_in, hp, device)
            print(f'\nPhase 1 — attempt {attempt + 1}/{n_restarts} ...')
            log, best_auprc = run_phase1(model, optimizer, train_loader, val_loader, hp, ckpt_path, device, restart_check_ep=restart_check_ep, restart_auprc_thr=restart_auprc_thr)
            if log is not None:
                return (model, optimizer, log, attempt)
            if ckpt_path.exists():
                ckpt_path.unlink()
        print(f'\nPhase 1 — fallback (no restart check)...')
        torch.manual_seed(seed + n_restarts * 1000)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + n_restarts * 1000)
        model, optimizer = make_model_and_optimizer(edim_in, hp, device)
        log, best_auprc = run_phase1(model, optimizer, train_loader, val_loader, hp, ckpt_path, device, restart_check_ep=hp['num_epochs'] + 1, restart_auprc_thr=0.0)
        return (model, optimizer, log or [], n_restarts)

    @torch.no_grad()
    def _collect_mae_errors(model, loader, hp, device):
        model.eval()
        all_emb, all_lbl, all_err = ([], [], [])
        for batch in loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
            all_emb.append(emb.cpu().numpy())
            lbl = batch.edge_label.cpu().numpy()
            all_lbl.append((lbl != BENIGN_CLS).astype(int))
            ae_ds = SequentialDataset(emb, hp['window_size'], device, step=hp['window_size'])
            ae_ldr = TorchDataLoader(ae_ds, batch_size=hp['ae_batch_size'], collate_fn=collate_fn)
            errs = []
            for ab, mask in ae_ldr:
                out = model.transformer(ab, mask)
                errs.append(calculate_errors(out, ab, mask).cpu().numpy())
            all_err.append(np.concatenate(errs) if errs else np.zeros(len(lbl)))
        return (np.concatenate(all_emb), np.concatenate(all_lbl), np.concatenate(all_err) if all_err else np.zeros(0))

    @torch.no_grad()
    def collect_encoder_embeddings(model, loader, device):
        model.eval()
        all_emb, all_lbl = ([], [])
        for batch in loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
            all_emb.append(emb.cpu().numpy())
            all_lbl.append(batch.edge_label.cpu().numpy())
        return (np.concatenate(all_emb), np.concatenate(all_lbl))

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls):
            super().__init__()
            h = max(128, in_dim)
            self.net = nn.Sequential(nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h // 2, n_cls))

        def forward(self, x):
            return self.net(x)

    class FocalLoss(nn.Module):

        def __init__(self, weight=None, gamma=2.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight

        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
            p_t = torch.exp(-ce)
            return ((1 - p_t) ** self.gamma * ce).mean()

    def _build_cw(tr_lbl, device, max_weight=5.0):
        present = np.unique(tr_lbl)
        w_arr = compute_class_weight('balanced', classes=present, y=tr_lbl)
        w_full = np.ones(N_CLS, dtype=np.float32)
        for i, c in enumerate(present):
            w_full[int(c)] = float(w_arr[i])
        w_min = w_full.min()
        if w_min > 0:
            w_full = np.clip(w_full / w_min, 1.0, max_weight)
        print('  class_weights:', {CLASS_NAMES[i]: round(float(w_full[i]), 2) for i in range(N_CLS)})
        return torch.tensor(w_full, dtype=torch.float32, device=device)

    def run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, hp, device):
        from copy import deepcopy

        def _one_attempt(attempt):
            cw = _build_cw(tr_lbl, device)
            clf = EdgeClassifier(tr_emb.shape[1], N_CLS).to(device)
            focal = FocalLoss(weight=cw, gamma=hp['focal_gamma'])
            lr = hp['clf_lr'] * 2.0 ** attempt
            opt = torch.optim.Adam(clf.parameters(), lr=lr)
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=15, min_lr=1e-06)
            X_tr = torch.tensor(tr_emb, dtype=torch.float32)
            Y_tr = torch.tensor(tr_lbl, dtype=torch.long)
            X_va = torch.tensor(va_emb, dtype=torch.float32, device=device)
            best_vf1 = -1.0
            best_sd = None
            no_imp = 0
            history = []
            for ep in range(1, hp['clf_epochs'] + 1):
                clf.train()
                idx = torch.randperm(len(X_tr))
                ep_loss = 0.0
                nb = 0
                for i in range(0, len(X_tr), hp['clf_batch']):
                    xb = X_tr[idx[i:i + hp['clf_batch']]].to(device)
                    yb = Y_tr[idx[i:i + hp['clf_batch']]].to(device)
                    if len(xb) < 2:
                        continue
                    opt.zero_grad()
                    loss = focal(clf(xb), yb)
                    loss.backward()
                    opt.step()
                    ep_loss += loss.item()
                    nb += 1
                clf.eval()
                with torch.no_grad():
                    vp = clf(X_va).argmax(1).cpu().numpy()
                vf1 = float(f1_score(va_lbl, vp, average='macro', zero_division=0))
                sch.step(vf1)
                if vf1 > best_vf1:
                    best_vf1 = vf1
                    best_sd = deepcopy(clf.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                if ep % 20 == 0 or ep == 1:
                    print(f'  [P2 ep {ep:3d}] loss={ep_loss / max(nb, 1):.4f}  val_F1={vf1:.4f}', flush=True)
                history.append({'epoch': ep, 'loss': ep_loss / max(nb, 1), 'val_macro_f1': vf1})
                if ep == hp['collapse_check_ep'] and best_vf1 < hp['collapse_thr']:
                    print(f'  Collapse @ ep {ep} (attempt {attempt + 1}) — restart')
                    return (None, None, history)
                if no_imp >= hp['clf_patience']:
                    print(f'  EarlyStop P2 @ ep {ep}')
                    break
            if best_sd:
                clf.load_state_dict(best_sd)
            return (clf, best_vf1, history)
        for attempt in range(hp['n_restarts']):
            clf, vf1, hist = _one_attempt(attempt)
            if clf is not None:
                print(f'  Phase2 OK (attempt={attempt})  best_val_F1={vf1:.4f}')
                return (clf, vf1, hist)
        print('  Fallback Phase2 sans collapse check')
        orig_ep = hp['collapse_check_ep']
        hp['collapse_check_ep'] = hp['clf_epochs'] + 1
        clf, vf1, hist = _one_attempt(hp['n_restarts'])
        hp['collapse_check_ep'] = orig_ep
        return (clf, vf1 or 0.0, hist)

    def run_phase2b(model, clf, train_loader, val_loader, hp2b, tr_lbl_approx, device):
        from copy import deepcopy
        if clf is None:
            return 0.0
        print('\nPhase 2b — E2E fine-tuning ...')
        cw = _build_cw(tr_lbl_approx, device)
        focal = FocalLoss(weight=cw, gamma=P2_HP['focal_gamma'])
        opt = torch.optim.Adam([{'params': model.encoder.parameters(), 'lr': hp2b['e2e_lr_enc']}, {'params': clf.parameters(), 'lr': hp2b['e2e_lr_clf']}])
        best_vf1 = -1.0
        best_clf_sd = None
        best_enc_sd = None
        no_imp = 0
        for ep in range(1, hp2b['e2e_epochs'] + 1):
            model.train()
            clf.train()
            ep_loss = 0.0
            nb = 0
            for batch in train_loader:
                batch.batch_edge_couples = batch.edge_label_index.t()
                batch = batch.to(device)
                emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                loss = focal(clf(emb), batch.edge_label)
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                nb += 1
            model.eval()
            clf.eval()
            va_logits, va_lbl = ([], [])
            with torch.no_grad():
                for batch in val_loader:
                    batch.batch_edge_couples = batch.edge_label_index.t()
                    batch = batch.to(device)
                    emb = model.encoder(batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes)
                    va_logits.append(clf(emb).argmax(1).cpu().numpy())
                    va_lbl.append(batch.edge_label.cpu().numpy())
            vp = np.concatenate(va_logits)
            vl = np.concatenate(va_lbl)
            vf1 = float(f1_score(vl, vp, average='macro', zero_division=0))
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                best_enc_sd = deepcopy(model.encoder.state_dict())
                no_imp = 0
            else:
                no_imp += 1
            print(f'  [P2b ep {ep:2d}] loss={ep_loss / max(nb, 1):.4f}  val_F1={vf1:.4f}', flush=True)
            if no_imp >= hp2b['e2e_patience']:
                print(f'  EarlyStop P2b @ ep {ep}')
                break
        if best_clf_sd:
            clf.load_state_dict(best_clf_sd)
            model.encoder.load_state_dict(best_enc_sd)
        print(f'  E2E best val_F1={best_vf1:.4f}')
        return best_vf1

    def run_seed(seed, train_g, val_g, test_g, device):
        set_seed(seed)
        out_dir = RESULTS_BASE / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / 'metrics.json').exists():
            print(f'  seed{seed} : déjà terminé, skip.')
            return json.load(open(out_dir / 'metrics.json'))
        print(f"\n{'=' * 60}")
        print(f'  GraphIDS-Sup-MC  seed={seed}  NF-CSE-CIC-IDS2018-v2')
        print(f"{'=' * 60}")
        hp = P1_HP
        edim_in = train_g.edge_attr.size(1)
        train_g_ben = filter_benign(train_g)
        n_ben = train_g_ben.edge_index.size(1)
        n_all = train_g.edge_index.size(1)
        print(f'  edge_feat={edim_in}  nodes={train_g.num_nodes}')
        print(f'  Phase1 train: {n_ben:,} Benign edges (sur {n_all:,} total)')
        train_loader_ben = make_loader(train_g_ben, hp['batch_size'], shuffle=True)
        train_loader_full = make_loader(train_g, hp['batch_size'], shuffle=False)
        val_loader = make_loader(val_g, hp['batch_size'])
        test_loader = make_loader(test_g, hp['batch_size'])
        p1_ckpt = out_dir / 'phase1_ckpt.pt'
        if p1_ckpt.exists():
            print(f'  Chargement checkpoint Phase1 existant ...')
            model, _ = make_model_and_optimizer(edim_in, hp, device)
            chk = torch.load(str(p1_ckpt), weights_only=True)
            model.load_state_dict(chk['model_state_dict'])
            p1_log = []
            p1_attempt = 0
        else:
            model, optimizer, p1_log, p1_attempt = run_phase1_with_restarts(edim_in, train_loader_ben, val_loader, hp, p1_ckpt, device, seed=seed, n_restarts=3, restart_check_ep=30, restart_auprc_thr=0.5)
        print(f'  Phase1 terminée en {p1_attempt + 1} tentative(s)')
        print('\nCollecte embeddings ...')
        tr_emb, tr_lbl = collect_encoder_embeddings(model, train_loader_full, device)
        va_emb, va_lbl = collect_encoder_embeddings(model, val_loader, device)
        te_emb, te_lbl = collect_encoder_embeddings(model, test_loader, device)
        print(f'  Train={tr_emb.shape}  Val={va_emb.shape}  Test={te_emb.shape}')
        print('\nPhase 2 — EdgeClassifier multiclasse ...')
        clf, best_vf1_p2, p2_log = run_phase2(tr_emb, tr_lbl, va_emb, va_lbl, P2_HP, device)
        best_vf1_e2e = run_phase2b(model, clf, train_loader_full, val_loader, P2B_HP, tr_lbl, device)
        te_emb_ft, te_lbl_ft = collect_encoder_embeddings(model, test_loader, device)
        if clf is None:
            print('  WARN: clf=None après tous les attempts — prédiction aléatoire')
            n = len(te_lbl_ft)
            y_pred = np.random.randint(0, N_CLS, n)
            te_probs = np.full((n, N_CLS), 1.0 / N_CLS, dtype=np.float32)
        else:
            clf.eval()
            X_te = torch.tensor(te_emb_ft, dtype=torch.float32, device=device)
            with torch.no_grad():
                te_logits = clf(X_te)
                te_probs = torch.softmax(te_logits, dim=-1).cpu().numpy()
                y_pred = te_logits.argmax(1).cpu().numpy()
        from eval_utils import compute_clustering_metrics
        clust = compute_clustering_metrics(te_emb_ft, te_lbl_ft)
        metrics = compute_mc_metrics(te_lbl_ft, y_pred, te_probs)
        metrics.update(clust)
        metrics.update({'method': 'graphids_sup_mc', 'dataset': 'NF-CSE-CIC-IDS2018-v2', 'seed': seed, 'phase1_benign_only': True, 'phase1_attempts': int(p1_attempt + 1), 'n_benign_train': int(n_ben), 'best_val_f1_p2': float(best_vf1_p2), 'best_val_f1_e2e': float(best_vf1_e2e), 'n_total': int(len(te_lbl_ft)), 'class_names': CLASS_NAMES, 'benign_cls': BENIGN_CLS})
        print(f"\n  MacroF1={metrics['macro_f1']:.4f}  MCC={metrics['mcc']:.4f}  AUC={metrics['auc_roc']:.4f}  FAR={metrics['far']:.4f}")
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        with open(out_dir / 'phase1_log.json', 'w') as f:
            json.dump(p1_log, f, indent=2)
        with open(out_dir / 'clf_history.json', 'w') as f:
            json.dump(p2_log, f, indent=2)
        np.savez_compressed(out_dir / 'predictions.npz', y_pred=y_pred, y_true=te_lbl_ft, y_score=te_probs, embeddings=te_emb_ft)
        print(f'  Sauvegardé → {out_dir}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
        pa.add_argument('--device', type=str, default=_settings['cli']['--device'])
        pa.add_argument('--force-p2', action='store_true', help='Re-run Phase 2 même si metrics.json existe (garde Phase 1 ckpt)')
        pa.add_argument('--data-path', type=str, default=_settings['cli']['--data-path'])
        args = pa.parse_args()
        if args.data_path:
            nonlocal PT_PATH
            PT_PATH = args.data_path
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if args.force_p2:
            for seed in args.seeds:
                mf = RESULTS_BASE / f'seed{seed}' / 'metrics.json'
                if mf.exists():
                    mf.unlink()
                    print(f'  [force-p2] supprimé {mf}')
        print(f'[GraphIDS-Sup-MC] device={device}  seeds={args.seeds}')
        print('\nChargement graphes MC ...')
        train_g, val_g, test_g = get_static_graphs()
        n_ben = int((train_g.edge_labels == BENIGN_CLS).sum())
        print(f'  Train={train_g.num_edges:,} ({n_ben:,} Benign)  Val={val_g.num_edges:,}  Test={test_g.num_edges:,}')
        import gc
        all_metrics = []
        for seed in args.seeds:
            m = run_seed(seed, train_g, val_g, test_g, device)
            all_metrics.append(m)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        print('\n' + '=' * 55)
        print('  Résumé multi-seeds — GraphIDS-Sup-MC')
        print('=' * 55)
        for k in ['macro_f1', 'mcc', 'auc_roc', 'far', 'gmean']:
            vals = [m[k] for m in all_metrics if k in m and isinstance(m[k], (int, float))]
            if vals:
                from evaluation import format_mean_std
                print(f'  {k:<15}: {format_mean_std(vals)}')
        out = RESULTS_BASE / 'summary_5seeds.json'
        with open(out, 'w') as f:
            json.dump(all_metrics, f, indent=2, default=float)
        print(f'\n  Résumé → {out}')
    return main


def main(argv=None):
    return dispatch('graphids', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
