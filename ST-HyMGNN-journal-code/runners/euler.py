from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse, importlib, json, os, sys, time, warnings
    from copy import deepcopy
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_full_metrics, compute_clustering_metrics, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_euler
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    EULER_HP = _copy_settings(_settings['values']['EULER_HP'])
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _import_euler(ext_path):
        sys.path.insert(0, ext_path)
        _es = importlib.import_module('models.euler_serial')
        return _es.EulerGCN

    class Snap:
        __slots__ = ['src', 'dst', 'msg', 'label', 'ben_src', 'ben_dst']

        def __init__(self, src, dst, msg, label):
            self.src = src
            self.dst = dst
            self.msg = msg if isinstance(msg, torch.Tensor) else torch.FloatTensor(msg)
            self.label = label if isinstance(label, np.ndarray) else label.numpy()
            b = self.label == BENIGN_CLS
            self.ben_src = src[b]
            self.ben_dst = dst[b]

        def ei_all(self):
            return torch.tensor(np.stack([self.src, self.dst]), dtype=torch.long)

        def ei_enc(self):
            if len(self.ben_src):
                return torch.tensor(np.stack([self.ben_src, self.ben_dst]), dtype=torch.long)
            return self.ei_all()

        def x(self, N):
            fd = self.msg.shape[1]
            acc = torch.zeros(N, fd)
            cnt = torch.zeros(N, 1)
            for arr in [self.src, self.dst]:
                t = torch.as_tensor(arr, dtype=torch.long)
                acc.scatter_add_(0, t.unsqueeze(1).expand(-1, fd), self.msg)
                cnt.scatter_add_(0, t.unsqueeze(1), torch.ones(len(t), 1))
            return acc / cnt.clamp(min=1)

    def snaps_from_raw(raw_snaps):
        return [Snap(s, d, m, l) for s, d, m, l in raw_snaps]

    def cap_snaps(snaps, max_snaps: int):
        if max_snaps and max_snaps > 0:
            return snaps[:max_snaps]
        return snaps

    def neg_sample(ei, n, N):
        s = np.random.randint(0, N, n * 3)
        d = np.random.randint(0, N, n * 3)
        m = s != d
        s, d = (s[m], d[m])
        return torch.tensor(np.stack([s[:n], d[:n]]), dtype=torch.long)

    def train_epoch(model, opt, snaps, N, nratio, chunk):
        model.train()
        h0 = None
        total = 0.0
        cnt = 0
        for start in range(0, len(snaps), chunk):
            opt.zero_grad()
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h_new = model(c_xs, c_enc, mask_fn, h_0=h0, include_h=True)
            h0 = h_new.detach()
            ts_list, fs_list = ([], [])
            for i, enc in enumerate(c_enc):
                n_pos = enc.shape[1]
                if n_pos == 0:
                    continue
                neg = neg_sample(enc, max(1, int(n_pos * nratio)), N)
                ts_list.append((enc[0], enc[1]))
                fs_list.append((neg[0], neg[1]))
            if ts_list:
                valid_z = [zs[i] for i in range(len(c_enc)) if c_enc[i].shape[1] > 0]
                loss = model.loss_fn(ts_list, fs_list, valid_z)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                total += loss.item()
                cnt += 1
        return total / max(cnt, 1)

    @torch.no_grad()
    def collect_embeddings(model, snaps, N, h0, chunk):
        model.eval()
        all_emb = []
        all_lbl = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all()
                z = zs[t].detach()
                emb = (z[ei[0]] * z[ei[1]]).numpy()
                all_emb.append(emb)
                all_lbl.append(snap.label)
        return (np.concatenate(all_emb, axis=0) if all_emb else np.zeros((0, EULER_HP['z_dim'])), np.concatenate(all_lbl) if all_lbl else np.zeros(0, dtype=np.int64), h)

    @torch.no_grad()
    def score_snaps_link(model, snaps, N, h0, chunk):
        model.eval()
        all_sc = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all()
                all_sc.append(model.decode(ei[0], ei[1], zs[t]))
        return (all_sc, h)

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls=2):
            super().__init__()
            hidden = max(16, in_dim)
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_cls))

        def forward(self, z):
            return self.net(z)

    def run_one(ds_key, nice_name, seed, tr_snaps, val_snaps, te_snaps, N, EulerGCN):
        print(f"\n{'=' * 60}")
        print(f'  EULER SUP — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        x_dim = tr_snaps[0].msg.shape[1] if tr_snaps else 41
        model = EulerGCN(x_dim=x_dim, h_dim=EULER_HP['h_dim'], z_dim=EULER_HP['z_dim'], gru_hidden_units=1, dynamic_feats=True, use_w=True)
        opt = Adam(model.parameters(), lr=EULER_HP['lr'], weight_decay=1e-05)
        chunk = EULER_HP['chunk']
        print(f"  Phase 1: EULER link prediction ({EULER_HP['epochs']} ep)...")
        best_auc = -1.0
        best_state = None
        no_imp = 0
        history_p1 = []
        for ep in range(1, EULER_HP['epochs'] + 1):
            loss = train_epoch(model, opt, tr_snaps, N, EULER_HP['nratio'], chunk)
            if ep % 10 == 0 or ep == 1:
                va_sc, _ = score_snaps_link(model, val_snaps, N, None, chunk)
                sc_cat = np.concatenate([s.numpy() for s in va_sc])
                yt_cat = np.concatenate([s.label for s in val_snaps])
                try:
                    val_auc = roc_auc_score(yt_cat, 1.0 - sc_cat)
                    if val_auc < 0.5:
                        val_auc = 1.0 - val_auc
                except:
                    val_auc = 0.0
                mark = ' *' if val_auc > best_auc else ''
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = deepcopy(model.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                print(f'  [p1 ep{ep:3d}] loss={loss:.4f}  val_AUC={val_auc:.4f}{mark}', flush=True)
                history_p1.append({'epoch': ep, 'loss': loss, 'val_auc': val_auc})
                if no_imp >= EULER_HP['patience']:
                    break
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        model.eval()
        print('  Collecting train embeddings...')
        tr_emb, tr_lbl, h_tr = collect_embeddings(model, tr_snaps, N, None, chunk)
        val_emb, val_lbl, h_val = collect_embeddings(model, val_snaps, N, h_tr, chunk)
        print(f'  Train: emb={tr_emb.shape}  benign={int((tr_lbl == 0).sum())}  attack={int((tr_lbl == 1).sum())}')
        print('\n  Phase 2: EdgeClassifier supervise (class_weights)...')
        _w = compute_class_weight('balanced', classes=np.unique(tr_lbl), y=tr_lbl)
        _wf = np.ones(NUM_CLASSES, dtype=np.float32)
        for _i, _c in enumerate(np.unique(tr_lbl)):
            _wf[int(_c)] = _w[_i]
        class_weights = torch.tensor(_wf, dtype=torch.float32)
        print(f'  class_weights: Benign={_wf[0]:.2f}  Attack={_wf[1]:.2f}')
        clf = EdgeClassifier(EULER_HP['z_dim'], NUM_CLASSES)
        clf_opt = Adam(clf.parameters(), lr=EULER_HP['clf_lr'], weight_decay=0.0001)
        clf_loss = nn.CrossEntropyLoss(weight=class_weights)
        tr_emb_t = torch.FloatTensor(tr_emb)
        tr_lbl_t = torch.LongTensor(tr_lbl)
        val_emb_t = torch.FloatTensor(val_emb)
        best_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        no_imp_clf = 0
        for ep in range(1, EULER_HP['clf_epochs'] + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            perm = torch.randperm(len(tr_emb))
            for i in range(0, len(tr_emb), EULER_HP['batch']):
                bidx = perm[i:i + EULER_HP['batch']]
                clf_opt.zero_grad()
                loss = clf_loss(clf(tr_emb_t[bidx]), tr_lbl_t[bidx])
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                vp = clf(val_emb_t).argmax(1).numpy()
            vf1 = float(f1_score(val_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= EULER_HP['clf_patience']:
                    break
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep{ep:3d}] loss={ep_loss / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
        clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
        clf.eval()
        print('  Collecting test embeddings...')
        te_emb, te_lbl, _ = collect_embeddings(model, te_snaps, N, h_val, chunk)
        te_emb_t = torch.FloatTensor(te_emb)
        with torch.no_grad():
            te_logits = clf(te_emb_t)
            te_proba = torch.softmax(te_logits, dim=-1).numpy()
            te_pred = te_logits.argmax(1).numpy()
        y_score = te_proba[:, 1]
        metrics = compute_full_metrics(te_lbl, te_pred, y_score)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'euler_sup', 'confusion_labels': CLASS_NAMES, 'hp': EULER_HP, 'class_weights': {'Benign': float(_wf[0]), 'Attack': float(_wf[1])}, 'best_val_macro_f1': float(best_vf1), 'method_family': 'Euler', 'fairness_mode': 'adapted_temporal_node_only', 'adaptation': 'Euler temporal endpoint context is evaluated with a downstream edge classifier using [z_src * z_dst] only; raw flow features are not concatenated.'})
        print(f"\n  {nice_name} seed={seed}: F1={metrics.get('f1', 0):.4f}  MacroF1={metrics.get('macro_f1', 0):.4f}  AUC={metrics.get('auc_roc', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'euler_sup' / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method='euler_sup', dataset=nice_name, y_pred=te_pred, y_true=te_lbl, y_score=y_score, embeddings=te_emb, logits=te_logits.numpy(), metrics_dict=metrics, extra_meta={'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES}, history=clf_history, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({'euler_model': best_state, 'clf_model': best_clf_sd, 'seed': seed, 'hp': EULER_HP}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(clf_history, str(out_dir / 'clf_loss.png'), val_key='val_macro_f1', title=f'EULER-sup {nice_name} seed={seed}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'], help='Sur Narval: /path/to/data')
        pa.add_argument('--euler-path', default=_settings['cli']['--euler-path'], help='Chemin vers Euler-main/benchmarks (auto-detecte si absent)')
        pa.add_argument('--window-ms', type=int, default=_settings['cli']['--window-ms'], help='Temporal slicing window. V2 row-order timestamps use 1000 ms per flow; 60000 ~= 60 flows/snapshot.')
        pa.add_argument('--epochs', type=int, default=_settings['cli']['--epochs'])
        pa.add_argument('--patience', type=int, default=_settings['cli']['--patience'])
        pa.add_argument('--clf-epochs', type=int, default=_settings['cli']['--clf-epochs'])
        pa.add_argument('--clf-patience', type=int, default=_settings['cli']['--clf-patience'])
        pa.add_argument('--chunk', type=int, default=_settings['cli']['--chunk'])
        pa.add_argument('--max-train-snapshots', type=int, default=_settings['cli']['--max-train-snapshots'])
        pa.add_argument('--max-val-snapshots', type=int, default=_settings['cli']['--max-val-snapshots'])
        pa.add_argument('--max-test-snapshots', type=int, default=_settings['cli']['--max-test-snapshots'])
        args = pa.parse_args()
        if args.data_root:
            override_registry_root(args.data_root)
        EULER_HP['window'] = int(args.window_ms)
        if args.epochs is not None:
            EULER_HP['epochs'] = int(args.epochs)
        if args.patience is not None:
            EULER_HP['patience'] = int(args.patience)
        if args.clf_epochs is not None:
            EULER_HP['clf_epochs'] = int(args.clf_epochs)
        if args.clf_patience is not None:
            EULER_HP['clf_patience'] = int(args.clf_patience)
        if args.chunk is not None:
            EULER_HP['chunk'] = int(args.chunk)
        euler_bench = args.euler_path or str(Path(os.environ.get('EULER_PATH', 'external/Euler-main')) / 'benchmarks')
        EulerGCN = _import_euler(euler_bench)
        print(f'[Euler] importe depuis {euler_bench}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}")
            print(f'  Dataset : {nice_name}')
            print(f"{'#' * 65}")
            print('  Chargement TemporalData...', flush=True)
            raw_tr, raw_va, raw_te, N = load_for_euler(ds_key, window=args.window_ms)
            tr_snaps = snaps_from_raw(raw_tr)
            val_snaps = snaps_from_raw(raw_va)
            te_snaps = snaps_from_raw(raw_te)
            tr_snaps = cap_snaps(tr_snaps, args.max_train_snapshots)
            val_snaps = cap_snaps(val_snaps, args.max_val_snapshots)
            te_snaps = cap_snaps(te_snaps, args.max_test_snapshots)
            print(f'  N={N:,}  snaps train={len(tr_snaps)} val={len(val_snaps)} test={len(te_snaps)}')
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, tr_snaps, val_snaps, te_snaps, N, EulerGCN)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
    return main

def _multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, importlib, json, os, sys, time, warnings
    from copy import deepcopy
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, load_for_euler_mc, BENIGN_ATK, N_CLASSES_MC
    SCRIPT_DIR = RELEASE_ROOT
    RESULTS_DIR = SCRIPT_DIR / 'results'
    EULER_HP = _copy_settings(_settings['values']['EULER_HP'])
    HEAD_INPUT = 'node_only'

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _import_euler(ext_path):
        sys.path.insert(0, ext_path)
        return importlib.import_module('models.euler_serial').EulerGCN

    class SnapMC:
        __slots__ = ['src', 'dst', 'msg', 'label', 'ben_src', 'ben_dst']

        def __init__(self, src, dst, msg, atk_lbl, bin_lbl):
            self.src = src
            self.dst = dst
            self.msg = msg if isinstance(msg, torch.Tensor) else torch.FloatTensor(msg)
            self.label = atk_lbl if isinstance(atk_lbl, np.ndarray) else atk_lbl
            b = bin_lbl == 0
            self.ben_src = src[b]
            self.ben_dst = dst[b]

        def ei_all(self):
            return torch.tensor(np.stack([self.src, self.dst]), dtype=torch.long)

        def ei_enc(self):
            if len(self.ben_src):
                return torch.tensor(np.stack([self.ben_src, self.ben_dst]), dtype=torch.long)
            return self.ei_all()

        def x(self, N):
            fd = self.msg.shape[1]
            acc = torch.zeros(N, fd)
            cnt = torch.zeros(N, 1)
            for arr in [self.src, self.dst]:
                t = torch.as_tensor(arr, dtype=torch.long)
                acc.scatter_add_(0, t.unsqueeze(1).expand(-1, fd), self.msg)
                cnt.scatter_add_(0, t.unsqueeze(1), torch.ones(len(t), 1))
            return acc / cnt.clamp(min=1)

    def snaps_from_raw(raw_snaps):
        return [SnapMC(s, d, m, atk, bn) for s, d, m, atk, bn in raw_snaps]

    def cap_snaps(snaps, max_snaps: int):
        if max_snaps and max_snaps > 0:
            return snaps[:max_snaps]
        return snaps

    def neg_sample(ei, n, N):
        s = np.random.randint(0, N, n * 3)
        d = np.random.randint(0, N, n * 3)
        m = s != d
        s, d = (s[m], d[m])
        return torch.tensor(np.stack([s[:n], d[:n]]), dtype=torch.long)

    def train_epoch(model, opt, snaps, N, nratio, chunk):
        model.train()
        h0 = None
        total = 0.0
        cnt = 0
        for start in range(0, len(snaps), chunk):
            opt.zero_grad()
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h_new = model(c_xs, c_enc, mask_fn, h_0=h0, include_h=True)
            h0 = h_new.detach()
            ts_list, fs_list = ([], [])
            for i, enc in enumerate(c_enc):
                n_pos = enc.shape[1]
                if n_pos == 0:
                    continue
                neg = neg_sample(enc, max(1, int(n_pos * nratio)), N)
                ts_list.append((enc[0], enc[1]))
                fs_list.append((neg[0], neg[1]))
            if ts_list:
                valid_z = [zs[i] for i in range(len(c_enc)) if c_enc[i].shape[1] > 0]
                loss = model.loss_fn(ts_list, fs_list, valid_z)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                total += loss.item()
                cnt += 1
        return total / max(cnt, 1)

    @torch.no_grad()
    def collect_embeddings_mc(model, snaps, N, h0, chunk, head_input='node_only'):
        model.eval()
        all_emb = []
        all_lbl = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all()
                z = zs[t].detach()
                edge_ctx = z[ei[0]] * z[ei[1]]
                if head_input == 'node_flow':
                    emb = torch.cat([edge_ctx, snap.msg], dim=-1).numpy()
                else:
                    emb = edge_ctx.numpy()
                all_emb.append(emb)
                all_lbl.append(snap.label)
        out_dim = EULER_HP['z_dim']
        if head_input == 'node_flow':
            out_dim += snaps[0].msg.shape[1] if snaps else 0
        return (np.concatenate(all_emb) if all_emb else np.zeros((0, out_dim)), np.concatenate(all_lbl) if all_lbl else np.zeros(0, dtype=np.int64), h)

    @torch.no_grad()
    def score_snaps_link(model, snaps, N, h0, chunk):
        model.eval()
        all_sc = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N) for s in batch]
            c_enc = [s.ei_enc() for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all()
                all_sc.append(model.decode(ei[0], ei[1], zs[t]))
        return (all_sc, h)

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls):
            super().__init__()
            hidden = max(16, in_dim)
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_cls))

        def forward(self, z):
            return self.net(z)

    def run_one(ds_key, nice_name, seed, tr_snaps, val_snaps, te_snaps, N, n_cls, EulerGCN):
        grp_pre = 'v3' if 'v3' in ds_key else 'v2'
        ds_pre = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir_pre = RESULTS_DIR / grp_pre / ds_pre / 'euler_mc' / f'seed{seed}'
        if (out_dir_pre / 'metrics.json').exists():
            print(f'  seed{seed} ({nice_name}): déjà terminé, skip.')
            return json.load(open(out_dir_pre / 'metrics.json'))
        print(f"\n{'=' * 60}")
        print(f'  EULER MC — {nice_name}  (seed={seed})  n_cls={n_cls}')
        print(f"{'=' * 60}")
        set_seed(seed)
        ben_cls = BENIGN_ATK[ds_key] if ds_key != 'cic_v3' else 0
        x_dim = tr_snaps[0].msg.shape[1] if tr_snaps else 41
        model = EulerGCN(x_dim=x_dim, h_dim=EULER_HP['h_dim'], z_dim=EULER_HP['z_dim'], gru_hidden_units=1, dynamic_feats=True, use_w=True)
        opt = Adam(model.parameters(), lr=EULER_HP['lr'], weight_decay=1e-05)
        chunk = EULER_HP['chunk']
        print(f"  Phase 1: EULER link prediction ({EULER_HP['epochs']} ep)...")
        best_auc = -1.0
        best_state = None
        no_imp = 0
        for ep in range(1, EULER_HP['epochs'] + 1):
            loss = train_epoch(model, opt, tr_snaps, N, EULER_HP['nratio'], chunk)
            if ep % 10 == 0 or ep == 1:
                va_sc, _ = score_snaps_link(model, val_snaps, N, None, chunk)
                va_bin = np.concatenate([s.label != ben_cls for s in val_snaps]).astype(int)
                sc_cat = np.concatenate([s.numpy() for s in va_sc])
                try:
                    val_auc = roc_auc_score(va_bin, 1.0 - sc_cat)
                    if val_auc < 0.5:
                        val_auc = 1.0 - val_auc
                except:
                    val_auc = 0.0
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = deepcopy(model.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                print(f'  [p1 ep{ep:3d}] loss={loss:.4f}  val_AUC={val_auc:.4f}', flush=True)
                if no_imp >= EULER_HP['patience']:
                    break
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        model.eval()
        print('  Collecting embeddings (MC labels)...')
        tr_emb, tr_lbl, h_tr = collect_embeddings_mc(model, tr_snaps, N, None, chunk, HEAD_INPUT)
        val_emb, val_lbl, h_val = collect_embeddings_mc(model, val_snaps, N, h_tr, chunk, HEAD_INPUT)
        print(f'\n  Phase 2: EdgeClassifier MC ({n_cls} classes)...')
        _w = compute_class_weight('balanced', classes=np.arange(n_cls), y=tr_lbl)
        cw = torch.FloatTensor(_w.astype(np.float32))
        clf = EdgeClassifier(tr_emb.shape[1], n_cls)
        clf_opt = Adam(clf.parameters(), lr=EULER_HP['clf_lr'], weight_decay=0.0001)
        clf_loss = nn.CrossEntropyLoss(weight=cw)
        tr_emb_t = torch.FloatTensor(tr_emb)
        tr_lbl_t = torch.LongTensor(tr_lbl)
        val_emb_t = torch.FloatTensor(val_emb)
        best_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        no_imp_clf = 0
        for ep in range(1, EULER_HP['clf_epochs'] + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            perm = torch.randperm(len(tr_emb))
            for i in range(0, len(tr_emb), EULER_HP['batch']):
                bidx = perm[i:i + EULER_HP['batch']]
                clf_opt.zero_grad()
                loss = clf_loss(clf(tr_emb_t[bidx]), tr_lbl_t[bidx])
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                vp = clf(val_emb_t).argmax(1).numpy()
            vf1 = float(f1_score(val_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= EULER_HP['clf_patience']:
                    break
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep{ep:3d}] loss={ep_loss / max(n_b, 1):.4f}  val_F1={vf1:.4f}', flush=True)
        clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
        clf.eval()
        te_emb, te_lbl, _ = collect_embeddings_mc(model, te_snaps, N, h_val, chunk, HEAD_INPUT)
        te_emb_t = torch.FloatTensor(te_emb)
        with torch.no_grad():
            te_logits = clf(te_emb_t)
            te_proba = torch.softmax(te_logits, dim=-1).numpy()
            te_pred = te_logits.argmax(1).numpy()
        metrics = compute_mc_metrics_full(te_lbl, te_pred, te_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': 'euler_mc', 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_macro_f1': float(best_vf1), 'hp': EULER_HP, 'method_family': 'Euler', 'fairness_mode': f'adapted_temporal_{HEAD_INPUT}', 'head_input': HEAD_INPUT, 'adaptation': 'Euler temporal endpoint context is evaluated with a downstream edge classifier using [z_src * z_dst] only.' if HEAD_INPUT == 'node_only' else 'Euler temporal endpoint context is evaluated with a downstream edge classifier using [z_src * z_dst, flow_features].'})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        out_dir = RESULTS_DIR / grp / ds_short / 'euler_mc' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=te_pred, y_true=te_lbl, y_score=te_proba, embeddings=te_emb)
        torch.save({'euler_model': best_state, 'clf_model': best_clf_sd, 'seed': seed, 'hp': EULER_HP}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(clf_history, str(out_dir / 'clf_loss.png'), val_key='val_macro_f1', title=f'EULER-mc {nice_name} seed={seed}')
        return metrics

    def main():
        nonlocal HEAD_INPUT
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--euler-path', default=_settings['cli']['--euler-path'])
        pa.add_argument('--window-ms', type=int, default=_settings['cli']['--window-ms'], help='Temporal slicing window. V2 row-order timestamps use 1000 ms per flow; 60000 ~= 60 flows/snapshot.')
        pa.add_argument('--epochs', type=int, default=_settings['cli']['--epochs'])
        pa.add_argument('--patience', type=int, default=_settings['cli']['--patience'])
        pa.add_argument('--clf-epochs', type=int, default=_settings['cli']['--clf-epochs'])
        pa.add_argument('--clf-patience', type=int, default=_settings['cli']['--clf-patience'])
        pa.add_argument('--chunk', type=int, default=_settings['cli']['--chunk'])
        pa.add_argument('--max-train-snapshots', type=int, default=_settings['cli']['--max-train-snapshots'])
        pa.add_argument('--max-val-snapshots', type=int, default=_settings['cli']['--max-val-snapshots'])
        pa.add_argument('--max-test-snapshots', type=int, default=_settings['cli']['--max-test-snapshots'])
        pa.add_argument('--head-input', choices=['node_only', 'node_flow'], default=_settings['cli']['--head-input'], help='node_only is the fair protocol; node_flow reproduces the stronger edge-aware adaptation.')
        args = pa.parse_args()
        HEAD_INPUT = args.head_input
        if args.data_root:
            override_registry_root(args.data_root)
        EULER_HP['window'] = int(args.window_ms)
        if args.epochs is not None:
            EULER_HP['epochs'] = int(args.epochs)
        if args.patience is not None:
            EULER_HP['patience'] = int(args.patience)
        if args.clf_epochs is not None:
            EULER_HP['clf_epochs'] = int(args.clf_epochs)
        if args.clf_patience is not None:
            EULER_HP['clf_patience'] = int(args.clf_patience)
        if args.chunk is not None:
            EULER_HP['chunk'] = int(args.chunk)
        euler_path = args.euler_path or os.environ.get('EULER_PATH', str(RELEASE_ROOT / 'external' / 'Euler-main' / 'benchmarks'))
        if (Path(euler_path) / 'benchmarks').is_dir():
            euler_path = str(Path(euler_path) / 'benchmarks')
        EulerGCN = _import_euler(euler_path)
        print(f'[Euler] importe depuis {euler_path}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        failures = []
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            print(f"\n{'#' * 65}\n  {nice_name} [MC]\n{'#' * 65}")
            raw_snaps_tr, raw_snaps_va, raw_snaps_te, N, n_cls = load_for_euler_mc(ds_key, window=args.window_ms)
            tr_snaps = snaps_from_raw(raw_snaps_tr)
            val_snaps = snaps_from_raw(raw_snaps_va)
            te_snaps = snaps_from_raw(raw_snaps_te)
            tr_snaps = cap_snaps(tr_snaps, args.max_train_snapshots)
            val_snaps = cap_snaps(val_snaps, args.max_val_snapshots)
            te_snaps = cap_snaps(te_snaps, args.max_test_snapshots)
            print(f'  N={N:,}  snaps train={len(tr_snaps)} val={len(val_snaps)} test={len(te_snaps)}')
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, tr_snaps, val_snaps, te_snaps, N, n_cls, EulerGCN)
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
    import argparse, importlib, json, os, sys, time, warnings
    from copy import deepcopy
    from pathlib import Path
    warnings.filterwarnings('ignore')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.path.insert(0, str(RELEASE_ROOT))
    from eval_utils import compute_clustering_metrics, save_loss_curve
    EULER_BENCH = os.environ.get('EULER_BENCH', str(RELEASE_ROOT / 'external' / 'Euler-main' / 'benchmarks'))
    sys.path.insert(0, EULER_BENCH)
    _es = importlib.import_module('models.euler_serial')
    EulerGCN = _es.EulerGCN
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score, confusion_matrix
    from sklearn.utils.class_weight import compute_class_weight
    from torch.optim import Adam
    DIDS_PATH = Path(str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt')))))
    RESULTS_DIR = Path(str(RELEASE_ROOT)) / 'results' / 'v2' / 'cse' / 'euler_sup_mc'
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    N_CLS = _copy_settings(_settings['values']['N_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    EULER_HP = _copy_settings(_settings['values']['EULER_HP'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    class Snap:
        __slots__ = ['src', 'dst', 'msg', 'label', 'ben_src', 'ben_dst']

        def __init__(self, src, dst, msg, label):
            self.src = src
            self.dst = dst
            self.msg = msg
            self.label = label
            b = label == BENIGN_CLS
            self.ben_src = src[b]
            self.ben_dst = dst[b]

        def ei_all(self):
            return torch.tensor(np.stack([self.src, self.dst]), dtype=torch.long)

        def ei_enc(self):
            if len(self.ben_src):
                return torch.tensor(np.stack([self.ben_src, self.ben_dst]), dtype=torch.long)
            return self.ei_all()

        def x(self, N, device='cpu'):
            fd = self.msg.shape[1]
            msg_d = self.msg.to(device)
            acc = torch.zeros(N, fd, device=device)
            cnt = torch.zeros(N, 1, device=device)
            for arr in [self.src, self.dst]:
                t = torch.as_tensor(arr, dtype=torch.long, device=device)
                acc.scatter_add_(0, t.unsqueeze(1).expand(-1, fd), msg_d)
                cnt.scatter_add_(0, t.unsqueeze(1), torch.ones(len(t), 1, device=device))
            return acc / cnt.clamp(min=1)

    def load_dids_mc(path, window=600):
        data = torch.load(str(path), map_location='cpu', weights_only=False)
        src_r = data.src.numpy().astype(np.int64)
        dst_r = data.dst.numpy().astype(np.int64)
        t_r = data.t.numpy()
        lbl_r = data.attack.numpy().astype(np.int64)
        msg_r = data.msg.float()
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
        mu = msg_s[:n_tr].mean(0, keepdim=True)
        std = msg_s[:n_tr].std(0, keepdim=True).clamp(min=1e-06)
        msg_s = (msg_s - mu) / std

        def to_snaps(a, b):
            ss, sd = (src_s[a:b], dst_s[a:b])
            sl, st, sm = (lbl_s[a:b], t_s[a:b], msg_s[a:b])
            uid = np.unique(st // window)
            snaps = []
            for sid in uid:
                m = st // window == sid
                if m.sum():
                    snaps.append(Snap(ss[m], sd[m], sm[m], sl[m]))
            return snaps
        tr = to_snaps(0, n_tr)
        val = to_snaps(n_tr, n_tr + n_val)
        te = to_snaps(n_tr + n_val, n)
        for name, snaps_l, a, b in [('train', tr, 0, n_tr), ('val', val, n_tr, n_tr + n_val), ('test', te, n_tr + n_val, n)]:
            bn = int((lbl_s[a:b] == BENIGN_CLS).sum())
            at = int((lbl_s[a:b] != BENIGN_CLS).sum())
            print(f'  {name:5s}: {len(snaps_l)} snaps | edges={b - a:,} (Benign={bn:,}, Attack={at:,})')
        return (tr, val, te, N)

    def neg_sample(ei, n, N):
        s = np.random.randint(0, N, n * 3)
        d = np.random.randint(0, N, n * 3)
        m = s != d
        s, d = (s[m], d[m])
        return torch.tensor(np.stack([s[:n], d[:n]]), dtype=torch.long)

    def train_epoch(model, opt, snaps, N, nratio, chunk, device='cpu'):
        model.train()
        h0 = None
        total = 0.0
        cnt = 0
        for start in range(0, len(snaps), chunk):
            opt.zero_grad()
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N, device) for s in batch]
            c_enc = [s.ei_enc().to(device) for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h_new = model(c_xs, c_enc, mask_fn, h_0=h0, include_h=True)
            h0 = h_new.detach()
            ts_list, fs_list = ([], [])
            for i, enc in enumerate(c_enc):
                n_pos = enc.shape[1]
                if n_pos == 0:
                    continue
                neg = neg_sample(enc, max(1, int(n_pos * nratio)), N).to(device)
                ts_list.append((enc[0], enc[1]))
                fs_list.append((neg[0], neg[1]))
            if ts_list:
                valid_z = [zs[i] for i in range(len(c_enc)) if c_enc[i].shape[1] > 0]
                loss = model.loss_fn(ts_list, fs_list, valid_z)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                total += loss.item()
                cnt += 1
        return total / max(cnt, 1)

    @torch.no_grad()
    def score_snaps_link(model, snaps, N, h0, chunk, device='cpu'):
        model.eval()
        all_sc = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N, device) for s in batch]
            c_enc = [s.ei_enc().to(device) for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all().to(device)
                all_sc.append(model.decode(ei[0], ei[1], zs[t]).cpu())
        return (all_sc, h)

    @torch.no_grad()
    def collect_embeddings(model, snaps, N, h0, chunk, device='cpu'):
        model.eval()
        all_emb = []
        all_lbl = []
        h = h0
        for start in range(0, len(snaps), chunk):
            batch = snaps[start:start + chunk]
            c_xs = [s.x(N, device) for s in batch]
            c_enc = [s.ei_enc().to(device) for s in batch]
            mask_fn = lambda t, c=c_enc: c[t]
            zs, h = model(c_xs, c_enc, mask_fn, h_0=h, include_h=True)
            for t, snap in enumerate(batch):
                ei = snap.ei_all()
                z = zs[t].detach().cpu()
                emb = (z[ei[0]] * z[ei[1]]).numpy()
                all_emb.append(emb)
                all_lbl.append(snap.label)
        return (np.concatenate(all_emb, axis=0) if all_emb else np.zeros((0, EULER_HP['z_dim'])), np.concatenate(all_lbl) if all_lbl else np.zeros(0, dtype=np.int64), h)

    def compute_mc_metrics(y_true, y_pred, y_score):
        from evaluation import compute_mc_metrics_full
        return compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=BENIGN_CLS)

    class EdgeClassifier(nn.Module):

        def __init__(self, in_dim, n_cls=10):
            super().__init__()
            h = max(64, in_dim * 2)
            self.net = nn.Sequential(nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h // 2, n_cls))

        def forward(self, z):
            return self.net(z)

    def run_one(seed: int, tr, val, te, N, device, force=False):
        out_dir = RESULTS_DIR / f'seed{seed}'
        if (out_dir / 'metrics.json').exists() and (not force):
            print(f'  seed{seed} : déjà terminé, skip.')
            return json.load(open(out_dir / 'metrics.json'))
        print(f"\n{'=' * 60}")
        print(f'  EULER SUP MC — NF-CSE-CIC-IDS2018-v2  (seed={seed})  device={device}')
        print(f"{'=' * 60}")
        set_seed(seed)
        model = EulerGCN(x_dim=40, h_dim=EULER_HP['h_dim'], z_dim=EULER_HP['z_dim'], gru_hidden_units=1, dynamic_feats=True, use_w=True).to(device)
        opt = Adam(model.parameters(), lr=EULER_HP['lr'], weight_decay=1e-05)
        chunk = EULER_HP['chunk']
        print(f"\n  Phase 1 : EULER link prediction benign-only ({EULER_HP['epochs']} ep)...")
        best_auc = -1.0
        best_state = None
        no_imp = 0
        history_p1 = []
        for ep in range(1, EULER_HP['epochs'] + 1):
            loss = train_epoch(model, opt, tr, N, EULER_HP['nratio'], chunk, device)
            if ep % 10 == 0 or ep == 1:
                va_sc, _ = score_snaps_link(model, val, N, None, chunk, device)
                sc_cat = np.concatenate([s.numpy() for s in va_sc])
                yt_cat = np.concatenate([s.label for s in val])
                yt_bin = (yt_cat != BENIGN_CLS).astype(int)
                try:
                    val_auc = roc_auc_score(yt_bin, 1.0 - sc_cat)
                    if val_auc < 0.5:
                        val_auc = 1.0 - val_auc
                except:
                    val_auc = 0.0
                mark = ''
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = deepcopy(model.state_dict())
                    no_imp = 0
                    mark = ' *'
                else:
                    no_imp += 1
                print(f'  [p1 ep{ep:3d}] loss={loss:.4f}  val_AUC={val_auc:.4f}{mark}', flush=True)
                history_p1.append({'epoch': ep, 'loss': loss, 'val_auc': val_auc})
                if no_imp >= EULER_HP['patience']:
                    break
        model.load_state_dict(best_state or deepcopy(model.state_dict()))
        model.eval()
        print('\n  Phase 1 terminée. Collecte embeddings train ...')
        tr_emb, tr_lbl, h_tr = collect_embeddings(model, tr, N, None, chunk, device)
        print(f'  Train: {tr_emb.shape}  Benign={int((tr_lbl == BENIGN_CLS).sum())}')
        val_emb, val_lbl, h_val = collect_embeddings(model, val, N, h_tr, chunk, device)
        print('\n  Phase 2 : EdgeClassifier multiclasse (10 classes) ...')
        present = np.unique(tr_lbl)
        w_arr = compute_class_weight('balanced', classes=present, y=tr_lbl)
        w_full = np.ones(N_CLS, dtype=np.float32)
        for i, c in enumerate(present):
            w_full[int(c)] = float(w_arr[i])
        w_min = w_full.min()
        if w_min > 0:
            w_full = np.clip(w_full / w_min, 1.0, 5.0)
        class_weights = torch.tensor(w_full, dtype=torch.float32).to(device)
        print('  class_weights:', {CLASS_NAMES[i]: round(float(w_full[i]), 2) for i in range(N_CLS)})
        clf = EdgeClassifier(EULER_HP['z_dim'], N_CLS).to(device)
        clf_opt = Adam(clf.parameters(), lr=EULER_HP['clf_lr'], weight_decay=0.0001)
        clf_loss = nn.CrossEntropyLoss(weight=class_weights)
        tr_emb_t = torch.FloatTensor(tr_emb).to(device)
        tr_lbl_t = torch.LongTensor(tr_lbl).to(device)
        val_emb_t = torch.FloatTensor(val_emb).to(device)
        best_vf1 = -1.0
        best_clf_sd = None
        clf_history = []
        no_imp_clf = 0
        n_tr_e = len(tr_emb)
        batch_sz = EULER_HP['batch']
        for ep in range(1, EULER_HP['clf_epochs'] + 1):
            clf.train()
            ep_loss = 0.0
            n_b = 0
            perm = torch.randperm(n_tr_e)
            for i in range(0, n_tr_e, batch_sz):
                bidx = perm[i:i + batch_sz]
                clf_opt.zero_grad()
                loss = clf_loss(clf(tr_emb_t[bidx]), tr_lbl_t[bidx])
                loss.backward()
                clf_opt.step()
                ep_loss += loss.item()
                n_b += 1
            clf.eval()
            with torch.no_grad():
                vp = clf(val_emb_t).argmax(1).cpu().numpy()
            vf1 = float(f1_score(val_lbl, vp, average='macro', zero_division=0))
            clf_history.append({'epoch': ep, 'loss': ep_loss / max(n_b, 1), 'val_macro_f1': vf1})
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_clf_sd = deepcopy(clf.state_dict())
                no_imp_clf = 0
            else:
                no_imp_clf += 1
                if no_imp_clf >= EULER_HP['clf_patience']:
                    break
            if ep % 10 == 0 or ep == 1:
                print(f'  [clf ep{ep:3d}] loss={ep_loss / max(n_b, 1):.4f}  val_MacroF1={vf1:.4f}', flush=True)
        clf.load_state_dict(best_clf_sd or deepcopy(clf.state_dict()))
        clf.eval()
        print('\n  Collecting test embeddings ...')
        te_emb, te_lbl, _ = collect_embeddings(model, te, N, h_val, chunk, device)
        te_emb_t = torch.FloatTensor(te_emb).to(device)
        with torch.no_grad():
            te_logits = clf(te_emb_t)
            te_probs = torch.softmax(te_logits, dim=-1).cpu().numpy()
            te_pred = te_logits.argmax(1).cpu().numpy()
        clust = compute_clustering_metrics(te_emb, te_lbl)
        metrics = compute_mc_metrics(te_lbl, te_pred, te_probs)
        metrics.update(clust)
        metrics.update({'method': 'euler_sup_mc', 'dataset': 'NF-CSE-CIC-IDS2018-v2', 'seed': seed, 'phase1_benign_only': True, 'benign_cls': BENIGN_CLS, 'class_names': CLASS_NAMES, 'n_cls': N_CLS, 'hp': EULER_HP, 'best_val_macro_f1_p2': float(best_vf1), 'n_total': int(len(te_lbl))})
        print(f"\n  Seed={seed}: MacroF1={metrics['macro_f1']:.4f}  MCC={metrics['mcc']:.4f}  AUC={metrics['auc_roc']:.4f}  FAR={metrics['far']:.4f}")
        out_dir = RESULTS_DIR / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        with open(out_dir / 'phase1_log.json', 'w') as f:
            json.dump(history_p1, f, indent=2)
        with open(out_dir / 'clf_history.json', 'w') as f:
            json.dump(clf_history, f, indent=2)
        np.savez_compressed(out_dir / 'predictions.npz', y_pred=te_pred, y_true=te_lbl, y_score=te_probs, embeddings=te_emb)
        torch.save({'euler_model': best_state, 'clf_model': best_clf_sd, 'seed': seed, 'hp': EULER_HP}, str(out_dir / 'checkpoint.pt'))
        save_loss_curve(clf_history, str(out_dir / 'clf_loss.png'), val_key='val_macro_f1', title=f'EULER-sup-MC UNSW seed={seed}')
        print(f'  Sauvegardé → {out_dir}')
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--force', action='store_true', help='Re-run même si metrics.json existe')
        pa.add_argument('--data-path', type=str, default=_settings['cli']['--data-path'])
        args = pa.parse_args()
        if args.data_path:
            nonlocal DIDS_PATH
            DIDS_PATH = Path(args.data_path)
        device = torch.device(args.device if args.device else 'cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[EULER-Sup-MC]  NF-CSE-CIC-IDS2018-v2  seeds={args.seeds}  device={device}')
        if device.type == 'cuda':
            print(f'  GPU: {torch.cuda.get_device_name(0)}')
        print('\nChargement DIDS (labels multiclasse) ...')
        tr, val, te, N = load_dids_mc(DIDS_PATH, window=EULER_HP['window'])
        print(f'  N={N:,} nœuds')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary = {}
        for seed in args.seeds:
            try:
                m = run_one(seed, tr, val, te, N, device, force=args.force)
                summary[seed] = m
            except Exception as e:
                import traceback
                traceback.print_exc()
                summary[seed] = {'error': str(e)}
        print('\n' + '=' * 60)
        print('  Résumé EULER-Sup-MC — NF-CSE-CIC-IDS2018-v2')
        print('=' * 60)
        vals = [m for m in summary.values() if 'error' not in m]
        for k in ['macro_f1', 'mcc', 'auc_roc', 'far', 'gmean']:
            arr = np.array([m[k] for m in vals if k in m and isinstance(m[k], float)])
            if len(arr):
                from evaluation import format_mean_std
                print(f'  {k:<15}: {format_mean_std(arr)}')
        out = RESULTS_DIR / 'summary_5seeds.json'
        with open(out, 'w') as f:
            json.dump(list(summary.values()), f, indent=2, default=float)
        print(f'\n  Résumé → {out}')
    return main


def main(argv=None):
    return dispatch('euler', {'binary': _binary, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
