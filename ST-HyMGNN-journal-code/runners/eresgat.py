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
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, precision_score, recall_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_full_metrics, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_eresgat_egraphsage
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    ERESGAT_HP = _copy_settings(_settings['values']['ERESGAT_HP'])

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

    def patch_final_classifier(model, ft, hp, out_dim, device):
        nh = hp['num_heads_per_layer'][-1]
        fout = hp['feat_dim_per_layer']
        lin_in = nh * fout + (ft if hp.get('residual', False) else 0)
        model.gat_net[-1].linear_last = nn.Linear(lin_in, out_dim, bias=True).to(device)
        nn.init.xavier_uniform_(model.gat_net[-1].linear_last.weight)
        if model.gat_net[-1].linear_last.bias is not None:
            nn.init.zeros_(model.gat_net[-1].linear_last.bias)
        return lin_in

    @torch.no_grad()
    def eval_batch(model, edge_idx, lbl_t, loss_fn, batch_size=200, device='cpu', return_emb=False):
        model.eval()
        all_probs = []
        all_embs = []
        total_loss = 0.0
        n_b = 0
        for i in range(0, len(edge_idx), batch_size):
            batch = list(edge_idx[i:i + batch_size])
            if not batch:
                continue
            out = model(batch)
            (_, scores, _, idx), node_emb = out
            out_sel = scores.index_select(0, idx)
            if out_sel.size(1) != 2:
                raise RuntimeError(f'E-ResGAT binary head has {out_sel.size(1)} outputs, expected 2')
            loss = loss_fn(out_sel, lbl_t[batch])
            total_loss += loss.item()
            n_b += 1
            probs = torch.softmax(out_sel, dim=-1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            if return_emb:
                batch_emb = node_emb.index_select(0, idx)
                all_embs.append(batch_emb.cpu().numpy())
        sc = np.concatenate(all_probs) if all_probs else np.array([])
        emb = np.concatenate(all_embs, axis=0) if all_embs else None
        return (sc, total_loss / max(n_b, 1), emb) if return_emb else (sc, total_loss / max(n_b, 1))

    def run_one(ds_key, nice_name, seed, device, edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_device, tr_idx, val_idx, te_idx, EResGAT):
        print(f"\n{'=' * 60}")
        print(f'  E-ResGAT SUP — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        ft = edge_feat.shape[1]
        hp = ERESGAT_HP
        config = {'num_of_layers': hp['num_of_layers'], 'num_heads_per_layer': hp['num_heads_per_layer'], 'num_features_per_layer': [ft] + [hp['feat_dim_per_layer']] * hp['num_of_layers'], 'num_identity_feats': ft, 'add_skip_connection': hp['add_skip_connection'], 'bias': True, 'dropout': hp['dropout'], 'residual': hp['residual'], 'layer_type': 'IMP1'}
        model = EResGAT(num_of_layers=config['num_of_layers'], num_heads_per_layer=config['num_heads_per_layer'], num_features_per_layer=config['num_features_per_layer'], num_identity_feats=config['num_identity_feats'], edge_feat=edge_feat, adj=adj, adj_lists=adj_lists, device=cpu_device, add_skip_connection=config['add_skip_connection'], bias=config['bias'], residual=config['residual'], dropout=config['dropout']).to(cpu_device)
        lin_in = patch_final_classifier(model, ft, hp, 2, cpu_device)
        print(f'  Final layer patched: Linear({lin_in}, 2)')
        loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], 2).to(cpu_device))
        opt = Adam(model.parameters(), lr=hp['lr'], weight_decay=0.0001)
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
                out = model(batch)
                (_, scores, _, idx), _ = out
                out_sel = scores.index_select(0, idx)
                if out_sel.size(1) != 2:
                    raise RuntimeError(f'E-ResGAT binary head has {out_sel.size(1)} outputs, expected 2')
                loss = loss_fn(out_sel, lbl_t[batch])
                loss.backward()
                opt.step()
                total += loss.item()
                n_b += 1
            sc_val, _ = eval_batch(model, val_idx, lbl_t, loss_fn, hp['batch'])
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
        sc_te, _, te_emb = eval_batch(model, te_idx, lbl_t, loss_fn, hp['batch'], return_emb=True)
        sc_val2, _ = eval_batch(model, val_idx, lbl_t, loss_fn, hp['batch'])
        thr = find_threshold(sc_val2, labels[val_idx], fw=hp['fw'])
        te_pred = (sc_te >= thr).astype(int)
        te_lbl = labels[te_idx]
        metrics = compute_full_metrics(te_lbl, te_pred, sc_te)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'eresgat_sup', 'best_val_macro_f1': float(best_vf1), 'threshold': float(thr), 'hp': hp, 'method_family': 'E-ResGAT', 'fairness_mode': 'unsw_style_edge_supervised', 'adaptation': 'Official E-ResGAT with task-specific final classifier, residual edge attention, and train-only neighbor lists.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'eresgat' / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method='eresgat', dataset=nice_name, y_pred=te_pred, y_true=te_lbl, y_score=sc_te, embeddings=te_emb, logits=None, metrics_dict=metrics, extra_meta={'class_names': CLASS_NAMES}, history=history, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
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
        from models.eresgat import EResGAT
        print(f'[EResGAT] importe depuis {eresgat_path}')
        requested_device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if str(requested_device).startswith('cuda') and (not torch.cuda.is_available()):
            print('[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU')
            requested_device = 'cpu'
        device = torch.device(requested_device)
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name}\n{'#' * 65}")
            print('  Chargement TemporalData...', flush=True)
            edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev, tr_idx, val_idx, te_idx = load_for_eresgat_egraphsage(ds_key)
            edge_feat = edge_feat.to(device)
            lbl_t = lbl_t.to(device)
            cpu_dev = device
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, edge_feat, adj, adj_lists, labels, lbl_t, N, cpu_dev, tr_idx, val_idx, te_idx, EResGAT)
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
    from copy import deepcopy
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
    from eval_utils import compute_mc_metrics_full, save_loss_curve
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_eresgat_egraphsage_mc, BENIGN_ATK
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    ERESGAT_HP = _copy_settings(_settings['values']['ERESGAT_HP'])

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

    def patch_final_classifier(model, ft, hp, out_dim, device):
        nh = hp['num_heads_per_layer'][-1]
        fout = hp['feat_dim_per_layer']
        lin_in = nh * fout + (ft if hp.get('residual', False) else 0)
        model.gat_net[-1].linear_last = nn.Linear(lin_in, out_dim, bias=True).to(device)
        nn.init.xavier_uniform_(model.gat_net[-1].linear_last.weight)
        if model.gat_net[-1].linear_last.bias is not None:
            nn.init.zeros_(model.gat_net[-1].linear_last.bias)
        return lin_in

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls):
            super().__init__()
            h = max(64, in_dim)
            self.net = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, n_cls))

        def forward(self, x):
            return self.net(x)

    @torch.no_grad()
    def _collect_emb(model, edge_idx, batch_size):
        model.eval()
        all_emb = []
        for i in range(0, len(edge_idx), batch_size):
            batch = list(edge_idx[i:i + batch_size])
            if not batch:
                continue
            out = model(batch)
            (_, scores, _, idx), node_emb = out
            batch_emb = node_emb.index_select(0, idx)
            all_emb.append(batch_emb.cpu().numpy())
        return np.concatenate(all_emb) if all_emb else np.zeros((0, 1))

    def run_one(ds_key, nice_name, seed, n_cls, edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_device, tr_idx, val_idx, te_idx, EResGAT):
        print(f"\n{'=' * 60}")
        print(f'  E-ResGAT MC — {nice_name}  (seed={seed})  n_cls={n_cls}')
        print(f"{'=' * 60}")
        set_seed(seed)
        ben_cls = BENIGN_ATK[ds_key] if ds_key != 'cic_v3' else 0
        ft = edge_feat.shape[1]
        hp = ERESGAT_HP
        config = {'num_of_layers': hp['num_of_layers'], 'num_heads_per_layer': hp['num_heads_per_layer'], 'num_features_per_layer': [ft] + [hp['feat_dim_per_layer']] * hp['num_of_layers'], 'num_identity_feats': ft, 'add_skip_connection': hp['add_skip_connection'], 'bias': True, 'dropout': hp['dropout'], 'residual': hp['residual'], 'layer_type': 'IMP1'}
        model = EResGAT(num_of_layers=config['num_of_layers'], num_heads_per_layer=config['num_heads_per_layer'], num_features_per_layer=config['num_features_per_layer'], num_identity_feats=config['num_identity_feats'], edge_feat=edge_feat, adj=adj, adj_lists=adj_lists, device=cpu_device, add_skip_connection=config['add_skip_connection'], bias=config['bias'], residual=config['residual'], dropout=config['dropout']).to(cpu_device)
        lin_in = patch_final_classifier(model, ft, hp, n_cls, cpu_device)
        print(f'  Final layer patched: Linear({lin_in}, {n_cls})')
        loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(labels[tr_idx], n_cls).to(cpu_device))
        opt = Adam(model.parameters(), lr=hp['lr'], weight_decay=0.0001)
        best_vf1 = -1.0
        best_sd = None
        no_imp = 0
        history = []
        print(f"  Phase 1: EResGAT ({hp['epochs']} ep)...")
        for ep in range(1, hp['epochs'] + 1):
            model.train()
            total = 0.0
            n_b = 0
            perm = np.random.permutation(tr_idx)
            for i in range(0, len(perm), hp['batch']):
                batch = list(perm[i:i + hp['batch']])
                opt.zero_grad()
                out = model(batch)
                (_, scores, _, idx), _ = out
                out_sel = scores.index_select(0, idx)
                if out_sel.size(1) != n_cls:
                    raise RuntimeError(f'E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}')
                loss = loss_fn(out_sel, lbl_t_mc[batch])
                loss.backward()
                opt.step()
                total += loss.item()
                n_b += 1
            model.eval()
            all_pred = []
            all_true = []
            with torch.no_grad():
                for i in range(0, len(val_idx), hp['batch']):
                    batch = list(val_idx[i:i + hp['batch']])
                    if not batch:
                        continue
                    out = model(batch)
                    (_, scores, _, idx), _ = out
                    out_sel = scores.index_select(0, idx)
                    if out_sel.size(1) != n_cls:
                        raise RuntimeError(f'E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}')
                    all_pred.append(out_sel.argmax(1).cpu().numpy())
                    all_true.append(lbl_t_mc[batch].cpu().numpy())
            vp = np.concatenate(all_pred)
            vl = np.concatenate(all_true)
            vf1 = float(f1_score(vl, vp, average='macro', zero_division=0))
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
        model.eval()
        te_logits_list = []
        te_lbl_list = []
        te_emb_list = []
        with torch.no_grad():
            for i in range(0, len(te_idx), hp['batch']):
                batch = list(te_idx[i:i + hp['batch']])
                if not batch:
                    continue
                out = model(batch)
                (_, scores, _, idx), node_emb = out
                out_sel = scores.index_select(0, idx)
                if out_sel.size(1) != n_cls:
                    raise RuntimeError(f'E-ResGAT MC head has {out_sel.size(1)} outputs, expected {n_cls}')
                te_logits_list.append(out_sel.cpu())
                te_lbl_list.append(lbl_t_mc[batch].cpu())
                te_emb_list.append(node_emb.index_select(0, idx).cpu().numpy())
        te_logits = torch.cat(te_logits_list)
        te_lbl = torch.cat(te_lbl_list).numpy()
        te_emb = np.concatenate(te_emb_list) if te_emb_list else None
        te_proba = torch.softmax(te_logits, dim=-1).numpy()
        te_pred = te_logits.argmax(1).numpy()
        if te_proba.shape[1] != n_cls:
            print(f'  WARN: output dim={te_proba.shape[1]} ≠ n_cls={n_cls} → Phase 2 externe')
            tr_emb = _collect_emb(model, tr_idx, hp['batch'])
            va_emb = _collect_emb(model, val_idx, hp['batch'])
            te_emb = _collect_emb(model, te_idx, hp['batch'])
            emb_dim = tr_emb.shape[1]
            _w = compute_class_weight('balanced', classes=np.arange(n_cls), y=lbl_t_mc[tr_idx].detach().cpu().numpy())
            cw = torch.FloatTensor(_w.astype(np.float32))
            clf = EdgeClassifier(emb_dim, n_cls)
            clf_opt = Adam(clf.parameters(), lr=hp['clf_lr'], weight_decay=0.0001)
            clf_loss = nn.CrossEntropyLoss(weight=cw)
            X_tr = torch.FloatTensor(tr_emb)
            Y_tr = lbl_t_mc[tr_idx].detach().cpu()
            X_va = torch.FloatTensor(va_emb)
            best_vf1_clf = -1.0
            best_clf_sd = None
            no_imp_clf = 0
            for ep in range(1, hp['clf_epochs'] + 1):
                clf.train()
                ep_loss = 0.0
                nb = 0
                perm = torch.randperm(len(X_tr))
                for i in range(0, len(X_tr), hp['clf_batch']):
                    bidx = perm[i:i + hp['clf_batch']]
                    clf_opt.zero_grad()
                    loss = clf_loss(clf(X_tr[bidx]), Y_tr[bidx])
                    loss.backward()
                    clf_opt.step()
                    ep_loss += loss.item()
                    nb += 1
                clf.eval()
                with torch.no_grad():
                    vp_clf = clf(X_va).argmax(1).numpy()
                vf1_clf = float(f1_score(labels[val_idx], vp_clf, average='macro', zero_division=0))
                if vf1_clf > best_vf1_clf:
                    best_vf1_clf = vf1_clf
                    best_clf_sd = deepcopy(clf.state_dict())
                    no_imp_clf = 0
                else:
                    no_imp_clf += 1
                    if no_imp_clf >= hp['clf_patience']:
                        break
            if best_clf_sd:
                clf.load_state_dict(best_clf_sd)
            clf.eval()
            with torch.no_grad():
                te_logits2 = clf(torch.FloatTensor(te_emb))
                te_proba = torch.softmax(te_logits2, dim=-1).numpy()
                te_pred = te_logits2.argmax(1).numpy()
            te_lbl = labels[te_idx]
            best_vf1 = best_vf1_clf
        metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'eresgat_mc', 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_macro_f1': float(best_vf1), 'hp': hp, 'method_family': 'E-ResGAT', 'fairness_mode': 'unsw_style_edge_supervised', 'adaptation': 'Official E-ResGAT with task-specific final classifier, residual edge attention, and train-only neighbor lists.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'eresgat_mc' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=te_pred, y_true=te_lbl, y_score=te_proba, embeddings=te_emb if te_emb is not None else np.zeros(0))
        torch.save({'model': best_sd, 'seed': seed, 'hp': hp}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(history, str(out_dir / 'loss.png'), val_key='val_macro_f1', title=f'EResGAT-mc {nice_name} s={seed}')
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
        from models.eresgat import EResGAT
        print(f'[EResGAT] importe depuis {eresgat_path}')
        requested_device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if str(requested_device).startswith('cuda') and (not torch.cuda.is_available()):
            print('[device] requested CUDA but torch.cuda.is_available() is False -> fallback CPU')
            requested_device = 'cpu'
        device = torch.device(requested_device)
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name} [MC]\n{'#' * 65}")
            edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev, tr_idx, val_idx, te_idx, n_cls = load_for_eresgat_egraphsage_mc(ds_key)
            edge_feat = edge_feat.to(device)
            lbl_t_mc = lbl_t_mc.to(device)
            cpu_dev = device
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, n_cls, edge_feat, adj, adj_lists, labels, lbl_t_mc, N, cpu_dev, tr_idx, val_idx, te_idx, EResGAT)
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
    ERESGAT_PATH = os.environ.get('ERESGAT_PATH', str(RELEASE_ROOT / 'external' / 'E-ResGAT-master'))
    sys.path.insert(0, ERESGAT_PATH)
    from models.eresgat import EResGAT
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score, roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    DIDS_PATH = str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt'))))
    RESULTS_DIR = os.path.join(str(RELEASE_ROOT), 'results', 'v2', 'cse', 'eresgat_mc')
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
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
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        edge_feat = torch.tensor(msg_s, dtype=torch.float, device=device)
        adj = np.column_stack([src_s, dst_s])
        labels = lbl_s.astype(np.int64)
        MAX_NEIGH = 50
        adj_lists = defaultdict(set)
        for i in range(n_tr):
            if len(adj_lists[src_s[i]]) < MAX_NEIGH:
                adj_lists[src_s[i]].add(i)
            if len(adj_lists[dst_s[i]]) < MAX_NEIGH:
                adj_lists[dst_s[i]].add(i)
        lbl_t = torch.tensor(labels, dtype=torch.long, device=device)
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
        return (edge_feat, adj, adj_lists, labels, lbl_t, N, device, tr, val, te)

    @torch.no_grad()
    def eval_batch(model, edge_idx, lbl_t, loss_fn, batch_size=200, device='cpu', return_emb=False):
        model.eval()
        all_probs = []
        all_embs = []
        total_loss = 0.0
        n_b = 0
        for i in range(0, len(edge_idx), batch_size):
            batch = list(edge_idx[i:i + batch_size])
            if not batch:
                continue
            out = model(batch)
            (_, scores, _, idx), node_emb = out
            out_sel = scores.index_select(0, idx)
            loss = loss_fn(out_sel, lbl_t[batch])
            total_loss += loss.item()
            n_b += 1
            probs = torch.softmax(out_sel, dim=-1).cpu().numpy()
            all_probs.append(probs)
            if return_emb:
                batch_emb = node_emb.index_select(0, idx)
                all_embs.append(batch_emb.cpu().numpy())
        probs_all = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, NUM_CLASSES))
        emb = np.concatenate(all_embs, axis=0) if all_embs else None
        if return_emb:
            return (probs_all, total_loss / max(n_b, 1), emb)
        return (probs_all, total_loss / max(n_b, 1))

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
        pa.add_argument('--data-path', type=str, default=_settings['cli']['--data-path'])
        args = pa.parse_args()
        if args.data_path:
            nonlocal DIDS_PATH
            DIDS_PATH = args.data_path
        set_seed(args.seed)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        print(f'[E-ResGAT MC] NF-CSE-CIC-IDS2018-v2 multiclass | seed={args.seed}')
        t0 = time.time()
        print('Loading DIDS (attack labels)...')
        edge_feat, adj, adj_lists, labels, lbl_t, N, device, tr, val, te = load_dids(DIDS_PATH)
        print(f'  Loaded in {time.time() - t0:.1f}s')
        ft = edge_feat.shape[1]
        config = {'num_of_layers': 3, 'num_heads_per_layer': [4, 4, 4], 'num_features_per_layer': [ft, 8, 8, 8], 'num_identity_feats': ft, 'add_skip_connection': False, 'bias': True, 'dropout': 0.2, 'residual': True}
        model = EResGAT(num_of_layers=config['num_of_layers'], num_heads_per_layer=config['num_heads_per_layer'], num_features_per_layer=config['num_features_per_layer'], num_identity_feats=config['num_identity_feats'], edge_feat=edge_feat, adj=adj, adj_lists=adj_lists, device=device, add_skip_connection=config['add_skip_connection'], residual=config['residual'], bias=config['bias'], dropout=config['dropout']).to(device)
        nh = config['num_heads_per_layer'][-1]
        fout = config['num_features_per_layer'][-1]
        lin_in = nh * fout + ft
        model.gat_net[-1].linear_last = nn.Linear(lin_in, NUM_CLASSES, bias=True).to(device)
        nn.init.xavier_uniform_(model.gat_net[-1].linear_last.weight)
        _tr_labels = lbl_t[tr].cpu().numpy()
        _w_arr = compute_class_weight('balanced', classes=np.unique(_tr_labels), y=_tr_labels)
        _w_full = np.ones(NUM_CLASSES, dtype=np.float32)
        for _i, _c in enumerate(np.unique(_tr_labels)):
            _w_full[int(_c)] = _w_arr[_i]
        _class_weights = torch.tensor(_w_full, dtype=torch.float32, device=device)
        print(f'  Class weights (top 3): { {CLASS_NAMES[i]: round(float(_w_full[i]), 2) for i in np.argsort(_w_full)[-3:]}}')
        loss_fn = nn.CrossEntropyLoss(weight=_class_weights)
        opt = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        print(f'  Params: {sum((p.numel() for p in model.parameters() if p.requires_grad)):,}')
        print(f'  Final layer: Linear({lin_in}, {NUM_CLASSES})')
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
                out = model(batch)
                (_, scores, _, idx), _ = out
                out_sel = scores.index_select(0, idx)
                loss = loss_fn(out_sel, lbl_t[batch])
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                n_b += 1
            va_probs, va_loss = eval_batch(model, val, lbl_t, loss_fn, args.batch, device)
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
        te_probs, _, te_emb = eval_batch(model, te, lbl_t, loss_fn, args.batch, device, return_emb=True)
        te_yt = labels[te]
        te_yp = te_probs.argmax(axis=1)
        metrics = compute_mc_metrics(te_yt, te_yp, te_probs)
        clust = compute_clustering_metrics(te_emb, te_yt) if te_emb is not None else {}
        metrics.update(clust)
        print('\n' + '=' * 55)
        print(f'  E-ResGAT MC -- NF-CSE-CIC-IDS2018-v2 (seed {args.seed})')
        print('=' * 55)
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f'  {k:<20}: {v:.4f}')
            elif isinstance(v, dict):
                print(f'  {k}:')
                [print(f'    {kk:<18}: {vv:.4f}') for kk, vv in v.items()]
            else:
                print(f'  {k:<20}: {v}')
        result = {'method': 'eresgat_mc', 'dataset': 'NF-CSE-CIC-IDS2018-v2', 'seed': args.seed, 'epochs': args.epochs, 'lr': args.lr, 'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES, 'best_val_macro_f1': float(best_vf1), 'metrics': metrics, 'history': history}
        out = os.path.join(RESULTS_DIR, f'seed{args.seed}_metrics.json')
        with open(out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'\n  Saved -> {out}')
        save_predictions(os.path.join(RESULTS_DIR, f'seed{args.seed}_predictions.npz'), te_yp, te_yt, te_probs, te_emb)
        save_loss_curve(history, os.path.join(RESULTS_DIR, f'seed{args.seed}_loss.png'), val_key='val_macro_f1', title=f'E-ResGAT MC UNSW seed={args.seed}')
        print(f'  Plots + checkpoint -> {RESULTS_DIR}')
    return main


def main(argv=None):
    return dispatch('eresgat', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
