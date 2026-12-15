from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time, warnings
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, roc_curve
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_full_metrics, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_eresgat_egraphsage
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    NODE_EMB_DIM = _copy_settings(_settings['values']['NODE_EMB_DIM'])
    EGRAPHSAGE_HP = _copy_settings(_settings['values']['EGRAPHSAGE_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def balanced_class_weights(y, n_cls=2):
        present = np.unique(y)
        w = np.ones(n_cls, dtype=np.float32)
        vals = compute_class_weight('balanced', classes=present, y=y)
        for c, v in zip(present, vals):
            if 0 <= int(c) < n_cls:
                w[int(c)] = float(v)
        return torch.FloatTensor(w)

    def find_threshold(sc, yt, fw=0.4):
        fpr, tpr, ths = roc_curve(yt, sc)
        return ths[np.argmin(np.abs((1 - fw) * tpr - fw * (1 - fpr)))]

    @torch.no_grad()
    def eval_batch(model, edge_idx, batch_size=200, return_emb=False):
        model.eval()
        all_probs = []
        all_embs = []
        for i in range(0, len(edge_idx), batch_size):
            batch = list(edge_idx[i:i + batch_size])
            if not batch:
                continue
            logits, node_emb = model(batch)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            if return_emb:
                all_embs.append(node_emb.cpu().numpy())
        sc = np.concatenate(all_probs) if all_probs else np.array([])
        emb = np.concatenate(all_embs, axis=0) if all_embs else None
        return (sc, emb) if return_emb else sc

    def run_one(ds_key, nice_name, seed, device, edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_device, tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder):
        print(f"\n{'=' * 60}")
        print(f'  E-GraphSAGE SUP — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        ft = edge_feat.shape[1]
        edge_feat_np = edge_feat.detach().cpu().numpy() if torch.is_tensor(edge_feat) else np.asarray(edge_feat)
        node_map = {i: i for i in range(N)}
        node_features = nn.Embedding(N, NODE_EMB_DIM)
        node_features.weight = nn.Parameter(torch.ones(N, NODE_EMB_DIM), requires_grad=False)
        edge_features = nn.Embedding(len(edge_feat_np), ft)
        edge_features.weight = nn.Parameter(torch.FloatTensor(edge_feat_np), requires_grad=False)
        hp = EGRAPHSAGE_HP
        agg1 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc1 = Encoder(node_features, ft, NODE_EMB_DIM, adj_lists, agg1, num_sample=hp['num_sample'], gcn=True, cuda=False)
        agg2 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc2 = Encoder(lambda nodes: enc1(nodes).t(), ft, NODE_EMB_DIM, adj_lists, agg2, num_sample=hp['num_sample'], base_model=enc1, gcn=True, cuda=False)
        model = EGraphSage(2, enc2, edge_feat_np, node_map, adj, residual=True)
        model.xent = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], 2))
        opt = Adam(model.parameters(), lr=EGRAPHSAGE_HP['lr'], weight_decay=0.0001)
        best_vf1 = -1.0
        best_sd = None
        no_imp = 0
        history = []
        print(f"  Training ({hp['epochs']} ep)...")
        for ep in range(1, hp['epochs'] + 1):
            model.train()
            total = 0.0
            n_b = 0
            perm = np.random.permutation(tr_idx)
            for i in range(0, len(perm), hp['batch']):
                batch = list(perm[i:i + hp['batch']])
                opt.zero_grad()
                lbl_b = torch.LongTensor(labels[np.asarray(batch)])
                loss = model.loss(batch, lbl_b)
                loss.backward()
                opt.step()
                total += loss.item()
                n_b += 1
            sc_val = eval_batch(model, val_idx, hp['batch'])
            thr = find_threshold(sc_val, labels[val_idx], fw=hp['fw'])
            vp = (sc_val >= thr).astype(int)
            vf1 = float(f1_score(labels[val_idx], vp, average='macro', zero_division=0))
            history.append({'epoch': ep, 'train_loss': total / max(n_b, 1), 'val_macro_f1': vf1})
            print(f'  [ep{ep:2d}] loss={total / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= hp['patience']:
                    print(f'  EarlyStop ep{ep}')
                    break
        if best_sd:
            model.load_state_dict(best_sd)
        sc_val2 = eval_batch(model, val_idx, hp['batch'])
        thr = find_threshold(sc_val2, labels[val_idx], fw=hp['fw'])
        sc_te, te_emb = eval_batch(model, te_idx, hp['batch'], return_emb=True)
        te_pred = (sc_te >= thr).astype(int)
        te_lbl = labels[te_idx]
        metrics = compute_full_metrics(te_lbl, te_pred, sc_te)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'egraphsage', 'best_val_macro_f1': float(best_vf1), 'threshold': float(thr), 'hp': hp, 'method_family': 'E-GraphSAGE', 'fairness_mode': 'paper_aligned_edge_supervised', 'adaptation': 'Edge-centric supervised baseline using edge features and endpoint neighborhood aggregation.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'egraphsage' / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method='egraphsage', dataset=nice_name, y_pred=te_pred, y_true=te_lbl, y_score=sc_te, embeddings=te_emb, logits=None, metrics_dict=metrics, extra_meta={'class_names': CLASS_NAMES}, history=history, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({'model': best_sd, 'seed': seed, 'hp': hp}, str(out_dir / 'checkpoint.pt'))
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--eresgat-path', default=_settings['cli']['--eresgat-path'])
        args = pa.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
        eresgat_path = args.eresgat_path or os.environ.get('ERESGAT_PATH', 'external/E-ResGAT-master')
        sys.path.insert(0, eresgat_path)
        from models.egraphsage import EGraphSage, MeanAggregator, Encoder
        print(f'[EGraphSAGE] importe depuis {eresgat_path}')
        device = torch.device('cpu')
        print('[device] cpu (official E-GraphSAGE implementation converts tensors through NumPy)')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name}\n{'#' * 65}")
            print('  Chargement TemporalData...', flush=True)
            edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev, tr_idx, val_idx, te_idx = load_for_eresgat_egraphsage(ds_key)
            cpu_dev = device
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev, tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
                    failures.append((ds_key, seed, str(e)))
        if failures:
            print('\nFAILURES:')
            for ds, seed, err in failures:
                print(f'  {ds} seed={seed}: {err}')
            raise SystemExit(1)
    return main

def _multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, warnings
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_eresgat_egraphsage_mc, BENIGN_ATK
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    NODE_EMB_DIM = _copy_settings(_settings['values']['NODE_EMB_DIM'])
    EGRAPHSAGE_HP = _copy_settings(_settings['values']['EGRAPHSAGE_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def balanced_class_weights(y, n_cls):
        present = np.unique(y)
        w = np.ones(n_cls, dtype=np.float32)
        vals = compute_class_weight('balanced', classes=present, y=y)
        for c, v in zip(present, vals):
            if 0 <= int(c) < n_cls:
                w[int(c)] = float(v)
        return torch.FloatTensor(w)

    @torch.no_grad()
    def eval_batch_mc(model, edge_idx, n_cls, batch_size=200, return_emb=False):
        model.eval()
        all_proba = []
        all_embs = []
        for i in range(0, len(edge_idx), batch_size):
            batch = list(edge_idx[i:i + batch_size])
            if not batch:
                continue
            logits, node_emb = model(batch)
            proba = torch.softmax(logits, dim=-1).cpu().numpy()
            all_proba.append(proba)
            if return_emb:
                all_embs.append(node_emb.cpu().numpy())
        proba_m = np.concatenate(all_proba) if all_proba else np.zeros((0, n_cls))
        emb = np.concatenate(all_embs, axis=0) if all_embs else None
        return (proba_m, emb) if return_emb else proba_m

    def run_one(ds_key, nice_name, seed, n_cls, edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_device, tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder):
        print(f"\n{'=' * 60}")
        print(f'  E-GraphSAGE MC — {nice_name}  (seed={seed})  n_cls={n_cls}')
        print(f"{'=' * 60}")
        set_seed(seed)
        ben_cls = BENIGN_ATK[ds_key] if ds_key != 'cic_v3' else 0
        ft = edge_feat.shape[1]
        edge_feat_np = edge_feat.detach().cpu().numpy() if torch.is_tensor(edge_feat) else np.asarray(edge_feat)
        node_map = {i: i for i in range(N)}
        node_features = nn.Embedding(N, NODE_EMB_DIM)
        node_features.weight = nn.Parameter(torch.ones(N, NODE_EMB_DIM), requires_grad=False)
        edge_features = nn.Embedding(len(edge_feat_np), ft)
        edge_features.weight = nn.Parameter(torch.FloatTensor(edge_feat_np), requires_grad=False)
        hp = EGRAPHSAGE_HP
        agg1 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc1 = Encoder(node_features, ft, NODE_EMB_DIM, adj_lists, agg1, num_sample=hp['num_sample'], gcn=True, cuda=False)
        agg2 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc2 = Encoder(lambda nodes: enc1(nodes).t(), ft, NODE_EMB_DIM, adj_lists, agg2, num_sample=hp['num_sample'], base_model=enc1, gcn=True, cuda=False)
        model = EGraphSage(n_cls, enc2, edge_feat_np, node_map, adj, residual=True)
        model.xent = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], n_cls))
        opt = Adam(model.parameters(), lr=EGRAPHSAGE_HP['lr'], weight_decay=0.0001)
        best_vf1 = -1.0
        best_sd = None
        no_imp = 0
        history = []
        print(f"  Training ({hp['epochs']} ep)...")
        for ep in range(1, hp['epochs'] + 1):
            model.train()
            total = 0.0
            n_b = 0
            perm = np.random.permutation(tr_idx)
            for i in range(0, len(perm), hp['batch']):
                batch = list(perm[i:i + hp['batch']])
                opt.zero_grad()
                lbl_b = torch.LongTensor(labels[np.asarray(batch)])
                loss = model.loss(batch, lbl_b)
                loss.backward()
                opt.step()
                total += loss.item()
                n_b += 1
            proba_val = eval_batch_mc(model, val_idx, n_cls, hp['batch'])
            vp = proba_val.argmax(1)
            vf1 = float(f1_score(labels[val_idx], vp, average='macro', zero_division=0))
            history.append({'epoch': ep, 'train_loss': total / max(n_b, 1), 'val_macro_f1': vf1})
            print(f'  [ep{ep:2d}] loss={total / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= hp['patience']:
                    print(f'  EarlyStop ep{ep}')
                    break
        if best_sd:
            model.load_state_dict(best_sd)
        proba_te, te_emb = eval_batch_mc(model, te_idx, n_cls, hp['batch'], return_emb=True)
        te_pred = proba_te.argmax(1)
        te_lbl = labels[te_idx]
        metrics = compute_mc_metrics_full(te_lbl, te_pred, proba_te, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'egraphsage_mc', 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_macro_f1': float(best_vf1), 'hp': hp, 'method_family': 'E-GraphSAGE', 'fairness_mode': 'paper_aligned_edge_supervised', 'adaptation': 'Edge-centric supervised baseline using edge features and endpoint neighborhood aggregation.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'egraphsage_mc' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=te_pred, y_true=te_lbl, y_score=proba_te, embeddings=te_emb if te_emb is not None else np.zeros(0))
        torch.save({'model': best_sd, 'seed': seed, 'hp': hp}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(history, str(out_dir / 'loss.png'), val_key='val_macro_f1', title=f'EGraphSAGE-mc {nice_name} s={seed}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--eresgat-path', default=_settings['cli']['--eresgat-path'])
        args = pa.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
        eresgat_path = args.eresgat_path or os.environ.get('ERESGAT_PATH', 'external/E-ResGAT-master')
        sys.path.insert(0, eresgat_path)
        from models.egraphsage import EGraphSage, MeanAggregator, Encoder
        print(f'[EGraphSAGE] importe depuis {eresgat_path}')
        device = torch.device('cpu')
        print('[device] cpu (official E-GraphSAGE implementation converts tensors through NumPy)')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name} [MC]\n{'#' * 65}")
            edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev, tr_idx, val_idx, te_idx, n_cls = load_for_eresgat_egraphsage_mc(ds_key)
            cpu_dev = device
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, n_cls, edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev, tr_idx, val_idx, te_idx, EGraphSage, MeanAggregator, Encoder)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
                    failures.append((ds_key, seed, str(e)))
        if failures:
            print('\nFAILURES:')
            for ds, seed, err in failures:
                print(f'  {ds} seed={seed}: {err}')
            raise SystemExit(1)
    return main

def _cse_multiclass(_settings):
    from paths import RELEASE_ROOT
    from pathlib import Path
    import argparse, json, os, sys, time, warnings
    from collections import defaultdict
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_clustering_metrics, save_loss_curve, save_checkpoint, save_predictions
    ERESGAT_PATH = str(RELEASE_ROOT / 'external' / 'E-ResGAT-master')
    sys.path.insert(0, ERESGAT_PATH)
    from models.egraphsage import EGraphSage, MeanAggregator, Encoder
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score, roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    DIDS_PATH = str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt'))))
    RESULTS_DIR = os.path.join(str(RELEASE_ROOT), 'results', 'v2', 'cse', 'egraphsage_mc')
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
    NODE_EMB_DIM = _copy_settings(_settings['values']['NODE_EMB_DIM'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def load_dids(path):
        data = torch.load(path, map_location='cpu', weights_only=False)
        src_r = data.src.numpy().astype(np.int64)
        dst_r = data.dst.numpy().astype(np.int64)
        t_r = data.t.numpy()
        lbl_r = data.attack.numpy().astype(np.int64)
        msg_r = data.msg.float().numpy()
        n = len(t_r)
        idx = np.argsort(t_r, kind='stable')
        src_s = src_r[idx]
        dst_s = dst_r[idx]
        lbl_s = lbl_r[idx]
        msg_s = msg_r[idx]
        n_tr = int(n * 0.7)
        n_val = int(n * 0.15)
        all_n = np.unique(np.concatenate([src_s, dst_s]))
        rmap = np.empty(int(all_n.max()) + 1, dtype=np.int64)
        rmap[all_n] = np.arange(len(all_n), dtype=np.int64)
        N = len(all_n)
        src_s = rmap[src_s]
        dst_s = rmap[dst_s]
        mu = msg_s[:n_tr].mean(0, keepdims=True)
        std = msg_s[:n_tr].std(0, keepdims=True).clip(1e-06)
        msg_s = (msg_s - mu) / std
        edge_feat = msg_s.astype(np.float32)
        adj = np.column_stack([src_s, dst_s])
        adj_lists = defaultdict(set)
        for i in range(n_tr):
            adj_lists[src_s[i]].add(i)
            adj_lists[dst_s[i]].add(i)
        node_map = {i: i for i in range(N)}
        labels = lbl_s.astype(np.int64)
        tr = np.arange(0, n_tr)
        val = np.arange(n_tr, n_tr + n_val)
        te = np.arange(n_tr + n_val, n)

        def info(name, sl):
            uniq, cnts = np.unique(labels[sl], return_counts=True)
            s = '  '.join((f'{CLASS_NAMES[c]}={k}' for c, k in zip(uniq, cnts)))
            print(f'  {name:5s}: {len(sl)} edges | {s}')
        print(f'  N={N:,}  NE={len(labels):,}  ft={edge_feat.shape[1]}  n_cls={NUM_CLASSES}')
        info('train', tr)
        info('val', val)
        info('test', te)
        return (edge_feat, adj, adj_lists, node_map, labels, N, tr, val, te)

    def eval_batch(model, edge_idx, batch_size=500):
        model.eval()
        all_probs = []
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(edge_idx), batch_size):
                batch = list(edge_idx[i:i + batch_size])
                if not batch:
                    continue
                out, edge_emb = model(batch)
                logits = out if isinstance(out, torch.Tensor) else torch.tensor(out)
                probs = torch.softmax(logits, dim=-1).numpy()
                all_probs.append(probs)
                all_embs.append(edge_emb.detach().numpy() if isinstance(edge_emb, torch.Tensor) else np.array(edge_emb))
        probs_all = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, NUM_CLASSES))
        emb = np.concatenate(all_embs, axis=0) if all_embs else None
        return (probs_all, emb)

    def compute_mc_metrics(y_true, y_pred, y_score, benign_cls=0):
        from evaluation import compute_mc_metrics_full
        return compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=benign_cls)

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seed', type=int, default=_settings['cli']['--seed'])
        pa.add_argument('--epochs', type=int, default=_settings['cli']['--epochs'])
        pa.add_argument('--patience', type=int, default=_settings['cli']['--patience'])
        pa.add_argument('--batch', type=int, default=_settings['cli']['--batch'])
        pa.add_argument('--lr', type=float, default=_settings['cli']['--lr'])
        pa.add_argument('--num_sample', type=int, default=_settings['cli']['--num_sample'])
        args = pa.parse_args()
        set_seed(args.seed)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        print(f'[E-GraphSAGE MC] NF-CSE-CIC-IDS2018-v2 multiclass | seed={args.seed}')
        t0 = time.time()
        print('Loading DIDS (attack labels)...')
        edge_feat, adj, adj_lists, node_map, labels, N, tr, val, te = load_dids(DIDS_PATH)
        print(f'  Loaded in {time.time() - t0:.1f}s')
        node_feat_np = np.ones((N, NODE_EMB_DIM), dtype=np.float32)
        node_features = nn.Embedding(N, NODE_EMB_DIM)
        node_features.weight = nn.Parameter(torch.FloatTensor(node_feat_np), requires_grad=False)
        edge_features = nn.Embedding(len(edge_feat), edge_feat.shape[1])
        edge_features.weight = nn.Parameter(torch.FloatTensor(edge_feat), requires_grad=False)
        agg1 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc1 = Encoder(node_features, edge_feat.shape[1], NODE_EMB_DIM, adj_lists, agg1, num_sample=args.num_sample, gcn=True, cuda=False)
        agg2 = MeanAggregator(edge_features, gcn=False, cuda=False)
        enc2 = Encoder(lambda nodes: enc1(nodes).t(), edge_feat.shape[1], NODE_EMB_DIM, adj_lists, agg2, num_sample=args.num_sample, base_model=enc1, gcn=True, cuda=False)
        model = EGraphSage(NUM_CLASSES, enc2, edge_feat, node_map, adj, residual=True)
        _tr_labels = labels[tr]
        _w_arr = compute_class_weight('balanced', classes=np.unique(_tr_labels), y=_tr_labels)
        _w_full = np.ones(NUM_CLASSES, dtype=np.float32)
        for _i, _c in enumerate(np.unique(_tr_labels)):
            _w_full[int(_c)] = _w_arr[_i]
        model.xent = nn.CrossEntropyLoss(weight=torch.tensor(_w_full, dtype=torch.float32))
        print(f'  Class weights (top 3): { {CLASS_NAMES[i]: round(float(_w_full[i]), 2) for i in np.argsort(_w_full)[-3:]}}')
        opt = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        print(f'  Params: {sum((p.numel() for p in model.parameters() if p.requires_grad)):,}')
        best_vf1 = -1.0
        best_state = None
        no_imp = 0
        history = []
        print('\nTraining...')
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_shuf = tr.copy()
            np.random.shuffle(tr_shuf)
            ep_loss = 0.0
            n_b = 0
            for i in range(0, len(tr_shuf), args.batch):
                batch = list(tr_shuf[i:i + args.batch])
                if len(batch) < 2:
                    continue
                opt.zero_grad()
                lbl_b = torch.LongTensor(labels[np.array(batch)])
                loss = model.loss(batch, lbl_b)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                n_b += 1
            va_probs, _ = eval_batch(model, val, args.batch)
            va_yt = labels[val]
            va_yp = va_probs.argmax(axis=1)
            vf1 = float(f1_score(va_yt, va_yp, average='macro', zero_division=0))
            mark = ''
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
                mark = ' *'
            else:
                no_imp += 1
            print(f'  [ep {ep:2d}] loss={ep_loss / max(n_b, 1):.4f}  val_macroF1={vf1:.4f}{mark}')
            history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if no_imp >= args.patience:
                print(f'  Early stop @ ep {ep}')
                break
        if best_state:
            model.load_state_dict(best_state)
            save_checkpoint(best_state, os.path.join(RESULTS_DIR, f'seed{args.seed}_checkpoint.pt'))
        te_probs, te_emb = eval_batch(model, te, args.batch)
        te_yt = labels[te]
        te_yp = te_probs.argmax(axis=1)
        metrics = compute_mc_metrics(te_yt, te_yp, te_probs)
        clust = compute_clustering_metrics(te_emb, te_yt) if te_emb is not None else {}
        metrics.update(clust)
        print('\n' + '=' * 55)
        print(f'  E-GraphSAGE MC -- NF-CSE-CIC-IDS2018-v2 (seed {args.seed})')
        print('=' * 55)
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f'  {k:<20}: {v:.4f}')
            elif isinstance(v, dict):
                print(f'  {k}:')
                [print(f'    {kk:<18}: {vv:.4f}') for kk, vv in v.items()]
            else:
                print(f'  {k:<20}: {v}')
        result = {'method': 'egraphsage_mc', 'dataset': 'NF-CSE-CIC-IDS2018-v2', 'seed': args.seed, 'epochs': args.epochs, 'lr': args.lr, 'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES, 'best_val_macro_f1': float(best_vf1), 'metrics': metrics, 'history': history}
        out = os.path.join(RESULTS_DIR, f'seed{args.seed}_metrics.json')
        with open(out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'\n  Saved -> {out}')
        save_predictions(os.path.join(RESULTS_DIR, f'seed{args.seed}_predictions.npz'), te_yp, te_yt, te_probs, te_emb)
        save_loss_curve(history, os.path.join(RESULTS_DIR, f'seed{args.seed}_loss.png'), val_key='val_macro_f1', title=f'E-GraphSAGE MC UNSW seed={args.seed}')
        print(f'  Plots + checkpoint -> {RESULTS_DIR}')
    return main


def main(argv=None):
    return dispatch('egraphsage', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
