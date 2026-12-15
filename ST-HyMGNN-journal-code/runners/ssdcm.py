from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time, warnings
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
    from eval_utils import compute_full_metrics, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_dmgi_ssdcm, load_normalized_edge_messages
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
    SSDCM_HP = _copy_settings(_settings['values']['SSDCM_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls=2):
            super().__init__()
            hidden = max(32, in_dim // 2)
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_cls))

        def forward(self, z):
            return self.net(z)

    def build_edge_features(Z, src, dst, edge_op, msg=None):
        z_src = Z[src]
        z_dst = Z[dst]
        if edge_op == 'pair_ops':
            parts = [z_src, z_dst, torch.abs(z_src - z_dst), z_src * z_dst]
        else:
            parts = [z_src, z_dst]
        if msg is not None:
            parts.append(msg)
        return torch.cat(parts, dim=-1)

    def run_one(ds_key, nice_name, seed, device, head_input, edge_op, node_feature_mode, X_t, adjs, N, fd, tr_src, tr_dst, tr_lbl, va_src, va_dst, va_lbl, te_src, te_dst, te_lbl, tr_msg, va_msg, te_msg, GCN, Discriminator, AvgReadout):
        print(f"\n{'=' * 60}")
        print(f'  SSDCM SUP — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        K = SSDCM_HP['K']
        hid = SSDCM_HP['hid']
        dev = torch.device(device)
        X_dev = X_t.to(dev)
        adjs_d = [a.to(dev) for a in adjs]

        class SSDCMModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.nb_graphs = K
                self.reg_coef = SSDCM_HP['reg']
                self.gcn = nn.ModuleList([GCN(fd, hid, SSDCM_HP['act'], SSDCM_HP['drop']) for _ in range(K)])
                self.readout = AvgReadout()
                self.disc = Discriminator(hid)
                self.act = nn.Sigmoid()
                self.H = nn.Parameter(torch.FloatTensor(1, N, hid))
                nn.init.xavier_normal_(self.H)
                self.b_xent = nn.BCEWithLogitsLoss()

            def forward(self, feature, adj_mats, shuf, sparse=True):
                n = feature.shape[1]
                d = feature.device
                lbl = torch.cat([torch.ones(1, n, device=d), torch.zeros(1, n, device=d)], dim=1)
                h_1_all = []
                h_2_all = []
                xent = torch.zeros(1, device=d)
                for i in range(self.nb_graphs):
                    h_1 = self.gcn[i](feature, adj_mats[i], sparse)
                    h_2 = self.gcn[i](shuf, adj_mats[i], sparse)
                    c = self.act(self.readout(h_1))
                    if c.dim() == h_1.dim() - 1:
                        c = c.unsqueeze(1).expand(-1, h_1.size(1), -1)
                    elif c.dim() == 1 and h_1.dim() == 3:
                        c = c.view(1, 1, -1).expand(h_1.size(0), h_1.size(1), -1)
                    xent += self.b_xent(self.disc(c, h_1, h_2), lbl)
                    h_1_all.append(h_1)
                    h_2_all.append(h_2)
                h_1_mean = torch.mean(torch.cat(h_1_all, 0), 0, keepdim=True)
                h_2_mean = torch.mean(torch.cat(h_2_all, 0), 0, keepdim=True)
                reg = ((self.H - h_1_mean) ** 2).sum() - ((self.H - h_2_mean) ** 2).sum()
                return xent + self.reg_coef * reg
        model = SSDCMModel().to(dev)
        opt = Adam(model.parameters(), lr=SSDCM_HP['lr'])
        best_loss = float('inf')
        best_state = None
        no_imp = 0
        history = []
        print(f"  Phase 1: SSDCM contrastif ({SSDCM_HP['epochs']} ep)...")
        for ep in range(1, SSDCM_HP['epochs'] + 1):
            model.train()
            opt.zero_grad()
            perm = np.random.permutation(N)
            shuf = X_dev[:, perm, :]
            loss = model(X_dev, adjs_d, shuf, sparse=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            l_val = loss.item()
            history.append({'epoch': ep, 'loss': l_val})
            if l_val < best_loss:
                best_loss = l_val
                best_state = deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= SSDCM_HP['patience']:
                break
            if ep % 20 == 0 or ep == 1:
                print(f'  [p1 ep{ep:3d}] loss={l_val:.4f}', flush=True)
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        model.eval()
        with torch.no_grad():
            Z = model.H.squeeze(0).detach()
        print('\n  Phase 2: EdgeClassifier supervise...')
        _w = compute_class_weight('balanced', classes=np.unique(tr_lbl), y=tr_lbl)
        _wf = np.ones(NUM_CLASSES, dtype=np.float32)
        for _i, _c in enumerate(np.unique(tr_lbl)):
            _wf[int(_c)] = _w[_i]
        class_weights = torch.tensor(_wf, dtype=torch.float32, device=dev)
        use_flow_features = head_input == 'node_flow'
        msg_dim = int(tr_msg.shape[1]) if use_flow_features else 0
        base_dim = hid * (4 if edge_op == 'pair_ops' else 2)
        clf = EdgeClassifier(base_dim + msg_dim, NUM_CLASSES).to(dev)
        clf_opt = Adam(clf.parameters(), lr=SSDCM_HP['clf_lr'], weight_decay=0.0001)
        clf_loss = nn.CrossEntropyLoss(weight=class_weights)
        tr_src_t = torch.LongTensor(tr_src).to(dev)
        tr_dst_t = torch.LongTensor(tr_dst).to(dev)
        tr_lbl_t = torch.LongTensor(tr_lbl).to(dev)
        tr_msg_t = torch.FloatTensor(tr_msg).to(dev)
        va_src_t = torch.LongTensor(va_src).to(dev)
        va_dst_t = torch.LongTensor(va_dst).to(dev)
        va_msg_t = torch.FloatTensor(va_msg).to(dev)
        best_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        no_imp_clf = 0
        for ep in range(1, SSDCM_HP['clf_epochs'] + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            perm = torch.randperm(len(tr_src))
            for i in range(0, len(tr_src), SSDCM_HP['batch']):
                bidx = perm[i:i + SSDCM_HP['batch']]
                clf_opt.zero_grad()
                z_in = build_edge_features(Z, tr_src_t[bidx], tr_dst_t[bidx], edge_op, tr_msg_t[bidx] if use_flow_features else None)
                loss = clf_loss(clf(z_in), tr_lbl_t[bidx])
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                va_in = build_edge_features(Z, va_src_t, va_dst_t, edge_op, va_msg_t if use_flow_features else None)
                vp = clf(va_in).argmax(1).cpu().numpy()
            vf1 = float(f1_score(va_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= SSDCM_HP['clf_patience']:
                    break
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep{ep:3d}] loss={ep_loss / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
        clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
        clf.eval()
        te_src_t = torch.LongTensor(te_src).to(dev)
        te_dst_t = torch.LongTensor(te_dst).to(dev)
        te_msg_t = torch.FloatTensor(te_msg).to(dev)
        with torch.no_grad():
            te_emb = build_edge_features(Z, te_src_t, te_dst_t, edge_op, te_msg_t if use_flow_features else None)
            te_logits = clf(te_emb)
            te_proba = torch.softmax(te_logits, dim=-1).cpu().numpy()
            te_pred = te_logits.argmax(1).cpu().numpy()
            te_emb = te_emb.cpu().numpy()
        y_score = te_proba[:, 1]
        metrics = compute_full_metrics(te_lbl, te_pred, y_score)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'ssdcm_sup', 'best_val_macro_f1': float(best_vf1), 'hp': SSDCM_HP, 'method_family': 'SSDCM', 'edge_operator': edge_op, 'node_feature_mode': node_feature_mode, 'fairness_mode': 'adapted_edge_aware' if use_flow_features else 'paper_strict_node_only', 'adaptation': 'SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst, flow_features].' if use_flow_features else 'SSDCM node embeddings are evaluated with [z_src, z_dst, |z_src-z_dst|, z_src*z_dst]; raw flow features are not concatenated.' if edge_op == 'pair_ops' else 'SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst] only; raw flow features are not concatenated.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        method_name = 'ssdcm_sup'
        if node_feature_mode == 'stats':
            method_name += '_node_stats'
        if edge_op != 'concat':
            method_name += f'_{edge_op}'
        out_dir = RESULTS_DIR / grp / ds_short / method_name / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method=method_name, dataset=nice_name, y_pred=te_pred, y_true=te_lbl, y_score=y_score, embeddings=te_emb, logits=te_logits.cpu().numpy(), metrics_dict=metrics, extra_meta={'class_names': CLASS_NAMES}, history=clf_history, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({'ssdcm_model': best_state, 'clf_model': best_clf_sd, 'seed': seed, 'hp': SSDCM_HP, 'edge_operator': edge_op}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(clf_history, str(out_dir / 'clf_loss.png'), val_key='val_macro_f1', title=f'SSDCM-sup {nice_name} seed={seed}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--ssdcm-path', default=_settings['cli']['--ssdcm-path'])
        pa.add_argument('--head-input', choices=['node_only', 'node_flow'], default=_settings['cli']['--head-input'], help='node_only is paper-strict for node-embedding baselines; node_flow is diagnostic/generous.')
        pa.add_argument('--edge-op', choices=['concat', 'pair_ops'], default=_settings['cli']['--edge-op'], help='concat uses [z_src,z_dst]; pair_ops adds |diff| and Hadamard product without raw flow features.')
        pa.add_argument('--node-feature-mode', choices=['mean', 'stats'], default=_settings['cli']['--node-feature-mode'], help='mean is the original node feature; stats adds train-only endpoint summaries without head flow features.')
        args = pa.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
        ssdcm_path = args.ssdcm_path or os.environ.get('SSDCM_PATH', 'external/ssdcm-main')
        sys.path.insert(0, ssdcm_path)
        from layers.gcn import GCN
        from layers.discriminator import Discriminator
        from layers.readout import AvgReadout
        print(f'[SSDCM] importe depuis {ssdcm_path}')
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name}\n{'#' * 65}")
            print('  Chargement TemporalData...', flush=True)
            data = load_for_dmgi_ssdcm(ds_key, K=SSDCM_HP['K'], feature_mode=args.node_feature_mode)
            tr_msg, va_msg, te_msg = load_normalized_edge_messages(ds_key)
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, args.head_input, args.edge_op, args.node_feature_mode, *data, tr_msg, va_msg, te_msg, GCN, Discriminator, AvgReadout)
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
    import argparse, json, os, sys, time, warnings
    from copy import deepcopy
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_dmgi_ssdcm_mc, load_normalized_edge_messages, BENIGN_ATK, N_CLASSES_MC
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    SSDCM_HP = _copy_settings(_settings['values']['SSDCM_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls):
            super().__init__()
            hidden = max(64, in_dim // 2)
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_cls))

        def forward(self, z):
            return self.net(z)

    def build_edge_features(Z, src, dst, edge_op, msg=None):
        z_src = Z[src]
        z_dst = Z[dst]
        if edge_op == 'pair_ops':
            parts = [z_src, z_dst, torch.abs(z_src - z_dst), z_src * z_dst]
        else:
            parts = [z_src, z_dst]
        if msg is not None:
            parts.append(msg)
        return torch.cat(parts, dim=-1)

    def make_class_weights(labels, n_cls, power=1.0, device='cpu'):
        weights = compute_class_weight('balanced', classes=np.arange(n_cls), y=labels)
        weights = np.asarray(weights, dtype=np.float32)
        if power != 1.0:
            weights = np.power(weights, power).astype(np.float32)
            weights = weights / max(weights.mean(), 1e-12)
        return torch.tensor(weights, dtype=torch.float32, device=device)

    def balanced_batch_indices(labels, batch_size, steps, device):
        labels = np.asarray(labels)
        classes = np.unique(labels)
        pools = {int(c): np.flatnonzero(labels == c) for c in classes}
        per_class = max(1, batch_size // max(len(classes), 1))
        for _ in range(steps):
            chunks = []
            for c in classes:
                pool = pools[int(c)]
                replace = len(pool) < per_class
                chunks.append(np.random.choice(pool, size=per_class, replace=replace))
            idx = np.concatenate(chunks)
            if idx.size < batch_size:
                extra = np.random.choice(np.arange(len(labels)), size=batch_size - idx.size, replace=True)
                idx = np.concatenate([idx, extra])
            np.random.shuffle(idx)
            yield torch.as_tensor(idx[:batch_size], dtype=torch.long, device=device)

    class FocalLoss(nn.Module):

        def __init__(self, weight=None, gamma=2.0):
            super().__init__()
            self.register_buffer('weight', weight if weight is not None else None)
            self.gamma = gamma

        def forward(self, logits, target):
            ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
            pt = torch.softmax(logits, dim=-1).gather(1, target.view(-1, 1)).squeeze(1).clamp_min(1e-08)
            return ((1.0 - pt) ** self.gamma * ce).mean()

    def run_one(ds_key, nice_name, seed, device, n_cls, head_input, edge_op, node_feature_mode, clf_loss_name, focal_gamma, class_weight_power, balanced_batches, X_t, adjs, N, fd, tr_src, tr_dst, tr_lbl, va_src, va_dst, va_lbl, te_src, te_dst, te_lbl, tr_msg, va_msg, te_msg, GCN, Discriminator, AvgReadout):
        print(f"\n{'=' * 60}")
        print(f'  SSDCM MC — {nice_name}  (seed={seed})  n_cls={n_cls}')
        print(f"{'=' * 60}")
        set_seed(seed)
        K = SSDCM_HP['K']
        hid = SSDCM_HP['hid']
        dev = torch.device(device)
        X_dev = X_t.to(dev)
        adjs_d = [a.to(dev) for a in adjs]
        ben_cls = BENIGN_ATK[ds_key] if ds_key != 'cic_v3' else 0

        class SSDCMModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.nb_graphs = K
                self.reg_coef = SSDCM_HP['reg']
                self.gcn = nn.ModuleList([GCN(fd, hid, SSDCM_HP['act'], SSDCM_HP['drop']) for _ in range(K)])
                self.readout = AvgReadout()
                self.disc = Discriminator(hid)
                self.act = nn.Sigmoid()
                self.H = nn.Parameter(torch.FloatTensor(1, N, hid))
                nn.init.xavier_normal_(self.H)
                self.b_xent = nn.BCEWithLogitsLoss()

            def forward(self, feature, adj_mats, shuf, sparse=True):
                n = feature.shape[1]
                d = feature.device
                lbl = torch.cat([torch.ones(1, n, device=d), torch.zeros(1, n, device=d)], dim=1)
                h_1_all = []
                h_2_all = []
                xent = torch.zeros(1, device=d)
                for i in range(self.nb_graphs):
                    h_1 = self.gcn[i](feature, adj_mats[i], sparse)
                    h_2 = self.gcn[i](shuf, adj_mats[i], sparse)
                    c = self.act(self.readout(h_1))
                    if c.dim() == h_1.dim() - 1:
                        c = c.unsqueeze(1).expand(-1, h_1.size(1), -1)
                    elif c.dim() == 1 and h_1.dim() == 3:
                        c = c.view(1, 1, -1).expand(h_1.size(0), h_1.size(1), -1)
                    xent += self.b_xent(self.disc(c, h_1, h_2), lbl)
                    h_1_all.append(h_1)
                    h_2_all.append(h_2)
                h_1_mean = torch.mean(torch.cat(h_1_all, 0), 0, keepdim=True)
                h_2_mean = torch.mean(torch.cat(h_2_all, 0), 0, keepdim=True)
                reg = ((self.H - h_1_mean) ** 2).sum() - ((self.H - h_2_mean) ** 2).sum()
                return xent + self.reg_coef * reg
        model = SSDCMModel().to(dev)
        opt = Adam(model.parameters(), lr=SSDCM_HP['lr'])
        best_loss = float('inf')
        best_state = None
        no_imp = 0
        print(f"  Phase 1: SSDCM contrastif ({SSDCM_HP['epochs']} ep)...")
        for ep in range(1, SSDCM_HP['epochs'] + 1):
            model.train()
            opt.zero_grad()
            perm = np.random.permutation(N)
            shuf = X_dev[:, perm, :]
            loss = model(X_dev, adjs_d, shuf, sparse=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            l_val = loss.item()
            if l_val < best_loss:
                best_loss = l_val
                best_state = deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= SSDCM_HP['patience']:
                break
            if ep % 20 == 0 or ep == 1:
                print(f'  [p1 ep{ep:3d}] loss={l_val:.4f}', flush=True)
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        model.eval()
        with torch.no_grad():
            Z = model.H.squeeze(0).detach()
        print(f'\n  Phase 2: EdgeClassifier MC ({n_cls} classes)...')
        cw = make_class_weights(tr_lbl, n_cls, power=class_weight_power, device=dev)
        use_flow_features = head_input == 'node_flow'
        msg_dim = int(tr_msg.shape[1]) if use_flow_features else 0
        base_dim = hid * (4 if edge_op == 'pair_ops' else 2)
        clf = EdgeClassifier(base_dim + msg_dim, n_cls).to(dev)
        clf_opt = Adam(clf.parameters(), lr=SSDCM_HP['clf_lr'], weight_decay=0.0001)
        if clf_loss_name == 'focal':
            clf_loss = FocalLoss(weight=cw, gamma=focal_gamma)
        else:
            clf_loss = nn.CrossEntropyLoss(weight=cw)
        tr_src_t = torch.LongTensor(tr_src).to(dev)
        tr_dst_t = torch.LongTensor(tr_dst).to(dev)
        tr_lbl_t = torch.LongTensor(tr_lbl).to(dev)
        tr_msg_t = torch.FloatTensor(tr_msg).to(dev)
        va_src_t = torch.LongTensor(va_src).to(dev)
        va_dst_t = torch.LongTensor(va_dst).to(dev)
        va_msg_t = torch.FloatTensor(va_msg).to(dev)
        best_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        no_imp_clf = 0
        for ep in range(1, SSDCM_HP['clf_epochs'] + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            if balanced_batches:
                steps = int(np.ceil(len(tr_src) / SSDCM_HP['batch']))
                batch_iter = balanced_batch_indices(tr_lbl, SSDCM_HP['batch'], steps, dev)
            else:
                perm = torch.randperm(len(tr_src), device=dev)
                batch_iter = (perm[i:i + SSDCM_HP['batch']] for i in range(0, len(tr_src), SSDCM_HP['batch']))
            for bidx in batch_iter:
                clf_opt.zero_grad()
                z_in = build_edge_features(Z, tr_src_t[bidx], tr_dst_t[bidx], edge_op, tr_msg_t[bidx] if use_flow_features else None)
                loss = clf_loss(clf(z_in), tr_lbl_t[bidx])
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                va_in = build_edge_features(Z, va_src_t, va_dst_t, edge_op, va_msg_t if use_flow_features else None)
                vp = clf(va_in).argmax(1).cpu().numpy()
            vf1 = float(f1_score(va_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= SSDCM_HP['clf_patience']:
                    break
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep{ep:3d}] loss={ep_loss / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
        clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
        clf.eval()
        te_src_t = torch.LongTensor(te_src).to(dev)
        te_dst_t = torch.LongTensor(te_dst).to(dev)
        te_msg_t = torch.FloatTensor(te_msg).to(dev)
        with torch.no_grad():
            te_emb = build_edge_features(Z, te_src_t, te_dst_t, edge_op, te_msg_t if use_flow_features else None)
            te_logits = clf(te_emb)
            te_proba = torch.softmax(te_logits, dim=-1).cpu().numpy()
            te_pred = te_logits.argmax(1).cpu().numpy()
            te_emb = te_emb.cpu().numpy()
        metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'ssdcm_mc', 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_macro_f1': float(best_vf1), 'hp': SSDCM_HP, 'method_family': 'SSDCM', 'head_input': head_input, 'edge_operator': edge_op, 'node_feature_mode': node_feature_mode, 'clf_loss': clf_loss_name, 'focal_gamma': focal_gamma, 'class_weight_power': class_weight_power, 'balanced_batches': bool(balanced_batches), 'fairness_mode': 'adapted_edge_aware' if use_flow_features else 'paper_strict_node_only', 'adaptation': 'SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst, flow_features].' if use_flow_features else 'SSDCM node embeddings are evaluated with [z_src, z_dst, |z_src-z_dst|, z_src*z_dst]; raw flow features are not concatenated.' if edge_op == 'pair_ops' else 'SSDCM node embeddings are evaluated with a downstream edge classifier using [z_src, z_dst] only; raw flow features are not concatenated.'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        method_name = 'ssdcm_mc'
        if head_input == 'node_flow':
            method_name += '_edgeaware'
        if node_feature_mode == 'stats':
            method_name += '_node_stats'
        if edge_op != 'concat':
            method_name += f'_{edge_op}'
        if balanced_batches:
            method_name += '_balanced'
        if clf_loss_name != 'ce':
            method_name += f'_{clf_loss_name}'
        if class_weight_power != 0.5:
            method_name += f'_w{class_weight_power:g}'
        out_dir = RESULTS_DIR / grp / ds_short / method_name / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method=method_name, dataset=nice_name, y_pred=te_pred, y_true=te_lbl, y_score=te_proba, embeddings=te_emb, logits=te_logits.cpu().numpy(), metrics_dict=metrics, extra_meta={'n_classes': n_cls, 'benign_cls': ben_cls}, history=clf_history, class_names=None, benign_cls=ben_cls)
        torch.save({'ssdcm_model': best_state, 'clf_model': best_clf_sd, 'seed': seed, 'hp': SSDCM_HP, 'edge_operator': edge_op}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(clf_history, str(out_dir / 'clf_loss.png'), val_key='val_macro_f1', title=f'SSDCM-mc {nice_name} seed={seed}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--ssdcm-path', default=_settings['cli']['--ssdcm-path'])
        pa.add_argument('--head-input', choices=['node_only', 'node_flow'], default=_settings['cli']['--head-input'], help='Main-table default is node_only: downstream classifier uses [z_src,z_dst] without raw flow features.')
        pa.add_argument('--edge-op', choices=['concat', 'pair_ops'], default=_settings['cli']['--edge-op'], help='concat uses [z_src,z_dst]; pair_ops adds |diff| and Hadamard product without raw flow features.')
        pa.add_argument('--node-feature-mode', choices=['mean', 'stats'], default=_settings['cli']['--node-feature-mode'], help='mean is the original node feature; stats adds train-only endpoint summaries without head flow features.')
        pa.add_argument('--clf-loss', choices=['ce', 'focal'], default=_settings['cli']['--clf-loss'], help='Classifier loss. Focal is useful for severe multiclass imbalance.')
        pa.add_argument('--focal-gamma', type=float, default=_settings['cli']['--focal-gamma'])
        pa.add_argument('--class-weight-power', type=float, default=_settings['cli']['--class-weight-power'], help='Power applied to balanced class weights; main-table default keeps full balanced weights.')
        pa.add_argument('--balanced-batches', action='store_true', help='Oversample minority classes inside classifier minibatches.')
        args = pa.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
        ssdcm_path = args.ssdcm_path or os.environ.get('SSDCM_PATH', 'external/ssdcm-main')
        sys.path.insert(0, ssdcm_path)
        from layers.gcn import GCN
        from layers.discriminator import Discriminator
        from layers.readout import AvgReadout
        print(f'[SSDCM] importe depuis {ssdcm_path}')
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name} [MC]\n{'#' * 65}")
            data = load_for_dmgi_ssdcm_mc(ds_key, K=SSDCM_HP['K'], feature_mode=args.node_feature_mode)
            tr_msg, va_msg, te_msg = load_normalized_edge_messages(ds_key)
            n_cls = data[4]
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, n_cls, args.head_input, args.edge_op, args.node_feature_mode, args.clf_loss, args.focal_gamma, args.class_weight_power, args.balanced_batches, data[0], data[1], data[2], data[3], data[5], data[6], data[7], data[8], data[9], data[10], data[11], data[12], data[13], tr_msg, va_msg, te_msg, GCN, Discriminator, AvgReadout)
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
    from copy import deepcopy
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_clustering_metrics, save_loss_curve, save_checkpoint, save_predictions
    SSDCM_PATH = os.environ.get('SSDCM_PATH', str(RELEASE_ROOT / 'external' / 'ssdcm-main'))
    sys.path.insert(0, SSDCM_PATH)
    from layers.gcn import GCN
    from layers.discriminator import Discriminator
    from layers.readout import AvgReadout
    import numpy as np
    import scipy.sparse as sp
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score, roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    DIDS_PATH = str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt'))))
    RESULTS_DIR = os.path.join(str(RELEASE_ROOT), 'results', 'v2', 'cse', 'ssdcm_mc')
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def sp_to_torch(mat):
        mat = mat.tocoo().astype(np.float32)
        idx = torch.LongTensor(np.vstack([mat.row, mat.col]))
        val = torch.FloatTensor(mat.data)
        return torch.sparse.FloatTensor(idx, val, torch.Size(mat.shape))

    def normalize_adj(adj):
        adj = sp.coo_matrix(adj)
        d = np.array(adj.sum(1)).flatten()
        dinv = np.power(d, -0.5, where=d > 0, out=np.zeros_like(d, dtype=float))
        return (sp.diags(dinv) @ adj @ sp.diags(dinv)).tocsr()

    def load_dids(path, K=4):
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
        t_s = t_r[idx]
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
        tr_mask = slice(0, n_tr)
        val_mask = slice(n_tr, n_tr + n_val)
        te_mask = slice(n_tr + n_val, n)
        tr_src = src_s[tr_mask]
        tr_dst = dst_s[tr_mask]
        tr_msg = msg_s[tr_mask]
        tr_lbl = lbl_s[tr_mask]
        fd = msg_s.shape[1]
        acc = np.zeros((N, fd), dtype=np.float32)
        cnt = np.zeros(N, dtype=np.float32)
        for s, d, m in zip(tr_src, tr_dst, tr_msg):
            acc[s] += m
            cnt[s] += 1
            acc[d] += m
            cnt[d] += 1
        cnt = np.where(cnt > 0, cnt, 1.0)
        X = acc / cnt[:, None]
        X_t = torch.FloatTensor(X).unsqueeze(0)
        ben = tr_lbl == BENIGN_CLS
        b_src = tr_src[ben]
        b_dst = tr_dst[ben]
        b_t = t_s[tr_mask][ben]
        splits = np.array_split(np.argsort(b_t, kind='stable'), K)
        adjs = []
        for chunk in splits:
            s_c = b_src[chunk]
            d_c = b_dst[chunk]
            if len(s_c) == 0:
                s_c = tr_src[:10]
                d_c = tr_dst[:10]
            data_sp = np.ones(len(s_c) * 2, dtype=np.float32)
            row_sp = np.concatenate([s_c, d_c])
            col_sp = np.concatenate([d_c, s_c])
            a = sp.csr_matrix((data_sp, (row_sp, col_sp)), shape=(N, N))
            a += sp.eye(N, format='csr')
            adjs.append(sp_to_torch(normalize_adj(a)))

        def split_info(name, sl):
            uniq, cnts = np.unique(lbl_s[sl], return_counts=True)
            s = '  '.join((f'{CLASS_NAMES[c]}={k}' for c, k in zip(uniq, cnts)))
            print(f'  {name:5s}: {sl.stop - sl.start} edges | {s}')
        print(f'  N={N:,}  K={K}  ft={fd}  n_cls={NUM_CLASSES}')
        split_info('train', tr_mask)
        split_info('val', val_mask)
        split_info('test', te_mask)
        return (X_t, adjs, N, fd, src_s[tr_mask], dst_s[tr_mask], lbl_s[tr_mask], src_s[val_mask], dst_s[val_mask], lbl_s[val_mask], src_s[te_mask], dst_s[te_mask], lbl_s[te_mask])

    class SSDCMModel(nn.Module):

        def __init__(self, ft_size, hid_units, nb_nodes, nb_graphs, activation='prelu', drop_prob=0.5, reg_coef=0.0001):
            super().__init__()
            self.nb_graphs = nb_graphs
            self.reg_coef = reg_coef
            self.gcn = nn.ModuleList([GCN(ft_size, hid_units, n_layers=1, act=activation, drop_prob=drop_prob, isBias=False) for _ in range(nb_graphs)])
            self.readout = AvgReadout()
            self.disc = Discriminator(hid_units)
            self.act_sum = nn.Sigmoid()
            self.U = nn.Parameter(torch.FloatTensor(1, nb_nodes, hid_units))
            nn.init.xavier_normal_(self.U)
            self.b_xent = nn.BCEWithLogitsLoss()

        def forward(self, feature, adjs, shuf, sparse=True):
            N = feature.shape[1]
            dev = feature.device
            lbl = torch.cat([torch.ones(1, N, device=dev), torch.zeros(1, N, device=dev)], dim=1)
            h_all = []
            h_shuf_all = []
            xent_loss = torch.zeros(1, device=dev)
            for i in range(self.nb_graphs):
                h_1 = self.gcn[i](feature, adjs[i], sparse)
                h_2 = self.gcn[i](shuf, adjs[i], sparse)
                c = self.act_sum(self.readout(h_1))
                c_exp = c.unsqueeze(1).expand(-1, N, -1)
                xent_loss = xent_loss + self.b_xent(self.disc(c_exp, h_1, h_2), lbl)
                h_all.append(h_1)
                h_shuf_all.append(h_2)
            h_mean = torch.mean(torch.cat(h_all, dim=0), dim=0).unsqueeze(0)
            h_shuf_mean = torch.mean(torch.cat(h_shuf_all, dim=0), dim=0).unsqueeze(0)
            reg_loss = ((self.U - h_mean) ** 2).sum() - ((self.U - h_shuf_mean) ** 2).sum()
            return xent_loss + self.reg_coef * reg_loss

    class EdgeClassifier(nn.Module):

        def __init__(self, hid, n_cls):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(hid * 2, hid), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, n_cls))

        def forward(self, z_src, z_dst):
            return self.net(torch.cat([z_src, z_dst], dim=-1))

    def compute_mc_metrics(y_true, y_pred, y_score, benign_cls=0):
        from evaluation import compute_mc_metrics_full
        return compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=benign_cls)

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seed', type=int, default=_settings['cli']['--seed'])
        pa.add_argument('--epochs', type=int, default=_settings['cli']['--epochs'])
        pa.add_argument('--clf_epochs', type=int, default=_settings['cli']['--clf_epochs'])
        pa.add_argument('--hid', type=int, default=_settings['cli']['--hid'])
        pa.add_argument('--K', type=int, default=_settings['cli']['--K'])
        pa.add_argument('--lr', type=float, default=_settings['cli']['--lr'])
        pa.add_argument('--clf_lr', type=float, default=_settings['cli']['--clf_lr'])
        pa.add_argument('--reg', type=float, default=_settings['cli']['--reg'])
        pa.add_argument('--drop', type=float, default=_settings['cli']['--drop'])
        pa.add_argument('--patience', type=int, default=_settings['cli']['--patience'])
        pa.add_argument('--batch', type=int, default=_settings['cli']['--batch'])
        pa.add_argument('--act', type=str, default=_settings['cli']['--act'])
        pa.add_argument('--data-path', type=str, default=_settings['cli']['--data-path'])
        args = pa.parse_args()
        if args.data_path:
            nonlocal DIDS_PATH
            DIDS_PATH = args.data_path
        set_seed(args.seed)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[SSDCM MC] NF-CSE-CIC-IDS2018-v2 | seed={args.seed} | hid={args.hid} K={args.K} | {device}')
        t0 = time.time()
        print('Loading DIDS (attack labels)...')
        X, adjs, N, fd, tr_src, tr_dst, tr_lbl, val_src, val_dst, val_lbl, te_src, te_dst, te_lbl = load_dids(DIDS_PATH, K=args.K)
        print(f'  Loaded in {time.time() - t0:.1f}s')
        X = X.to(device)
        adjs = [a.to(device) for a in adjs]
        model = SSDCMModel(ft_size=fd, hid_units=args.hid, nb_nodes=N, nb_graphs=args.K, activation=args.act, drop_prob=args.drop, reg_coef=args.reg).to(device)
        opt = Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
        print(f'  Embedding params: {sum((p.numel() for p in model.parameters())):,}')
        best_loss = float('inf')
        best_state = None
        no_imp = 0
        history = []
        print('\nPhase 1 — InfoMax training...')
        for ep in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            perm = np.random.permutation(N)
            shuf = X[:, perm, :].to(device)
            loss = model(X, adjs, shuf, sparse=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            l_val = loss.item()
            history.append({'epoch': ep, 'loss': l_val})
            mark = ''
            if l_val < best_loss:
                best_loss = l_val
                best_state = deepcopy(model.state_dict())
                no_imp = 0
                mark = ' *'
            else:
                no_imp += 1
            if ep % 100 == 0 or ep == 1:
                print(f'  [ep {ep:4d}] loss={l_val:.4f}{mark}')
            if no_imp >= args.patience:
                print(f'  Early stopping @ ep {ep}')
                break
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        save_checkpoint(best_state, os.path.join(RESULTS_DIR, f'seed{args.seed}_emb_checkpoint.pt'))
        model.eval()
        with torch.no_grad():
            Z = model.U.squeeze(0).cpu()
        Z_np = Z.detach().cpu().numpy()
        print('\nPhase 2 — Training edge classifier (avec class_weights)...')
        _w_arr = compute_class_weight('balanced', classes=np.unique(tr_lbl), y=tr_lbl)
        _w_full = np.ones(NUM_CLASSES, dtype=np.float32)
        for _i, _c in enumerate(np.unique(tr_lbl)):
            _w_full[int(_c)] = _w_arr[_i]
        _class_weights = torch.tensor(_w_full, dtype=torch.float32, device=device)
        print(f'  Class weights (top 3): { {CLASS_NAMES[i]: round(float(_w_full[i]), 2) for i in np.argsort(_w_full)[-3:]}}')
        clf = EdgeClassifier(args.hid, NUM_CLASSES).to(device)
        clf_opt = Adam(clf.parameters(), lr=args.clf_lr, weight_decay=0.0001)
        clf_ce = nn.CrossEntropyLoss(weight=_class_weights)
        Z_dev = Z.to(device)
        tr_src_t = torch.LongTensor(tr_src)
        tr_dst_t = torch.LongTensor(tr_dst)
        tr_lbl_t = torch.LongTensor(tr_lbl)
        best_clf_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        n_tr = len(tr_src)
        for ep in range(1, args.clf_epochs + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, args.batch):
                bidx = perm[i:i + args.batch]
                zs = Z_dev[tr_src_t[bidx]]
                zd = Z_dev[tr_dst_t[bidx]]
                lbl_b = tr_lbl_t[bidx].to(device)
                clf_opt.zero_grad()
                loss = clf_ce(clf(zs, zd), lbl_b)
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                vs = Z_dev[torch.LongTensor(val_src)]
                vd = Z_dev[torch.LongTensor(val_dst)]
                vp = clf(vs, vd).argmax(1).cpu().numpy()
            vf1 = float(f1_score(val_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            mark = ''
            if vf1 > best_clf_vf1:
                best_clf_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                mark = ' *'
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep {ep:2d}] loss={ep_loss / max(n_b, 1):.4f}  val_macroF1={vf1:.4f}{mark}')
        best_clf_sd = best_clf_sd or deepcopy(clf.state_dict())
        clf.load_state_dict(best_clf_sd)
        torch.save(best_clf_sd, os.path.join(RESULTS_DIR, f'seed{args.seed}_clf_checkpoint.pt'))
        clf.eval()
        with torch.no_grad():
            ts = Z_dev[torch.LongTensor(te_src)]
            td_t = Z_dev[torch.LongTensor(te_dst)]
            te_logits = clf(ts, td_t)
            te_probs = torch.softmax(te_logits, dim=-1).cpu().numpy()
            te_yp = te_logits.argmax(1).cpu().numpy()
        te_emb = Z_np[te_src] * Z_np[te_dst]
        metrics = compute_mc_metrics(te_lbl, te_yp, te_probs)
        clust = compute_clustering_metrics(te_emb, te_lbl)
        metrics.update(clust)
        print('\n' + '=' * 55)
        print(f'  SSDCM MC -- NF-CSE-CIC-IDS2018-v2 (seed {args.seed})')
        print('=' * 55)
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f'  {k:<20}: {v:.4f}')
            elif isinstance(v, dict):
                print(f'  {k}:')
                [print(f'    {kk:<18}: {vv:.4f}') for kk, vv in v.items()]
            else:
                print(f'  {k:<20}: {v}')
        result = {'method': 'ssdcm_mc', 'dataset': 'NF-CSE-CIC-IDS2018-v2', 'seed': args.seed, 'K': args.K, 'hid': args.hid, 'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES, 'best_emb_loss': float(best_loss), 'best_clf_val_f1': float(best_clf_vf1), 'metrics': metrics, 'history': history, 'clf_history': clf_history}
        out = os.path.join(RESULTS_DIR, f'seed{args.seed}_metrics.json')
        with open(out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'\n  Saved -> {out}')
        save_predictions(os.path.join(RESULTS_DIR, f'seed{args.seed}_predictions.npz'), te_yp, te_lbl, te_probs, te_emb)
        save_loss_curve(history, os.path.join(RESULTS_DIR, f'seed{args.seed}_loss.png'), title=f'SSDCM MC (InfoMax) UNSW seed={args.seed}')
        save_loss_curve(clf_history, os.path.join(RESULTS_DIR, f'seed{args.seed}_clf_loss.png'), val_key='val_macro_f1', title=f'SSDCM MC (clf) UNSW seed={args.seed}')
        print(f'  Plots -> {RESULTS_DIR}')
    return main


def main(argv=None):
    return dispatch('ssdcm', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
