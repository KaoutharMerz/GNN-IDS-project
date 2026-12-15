from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from evaluation import compute_mc_metrics_full
from our_model.ours_model import augment_edge_attr
from our_model.temporal import PaperModel
from our_model.contrastive import SupConHNM
VARIANTS = ['full', 'no_hnm', 'no_flow_channel', 'no_motif_channel', 'no_tham', 'no_geometry_residual']

def triangle_mask(edge_index, n_nodes):
    src, dst = edge_index
    adjacency = torch.zeros(n_nodes, n_nodes, dtype=torch.float32, device=edge_index.device)
    adjacency[src, dst] = 1
    adjacency.fill_diagonal_(0)
    return ((adjacency @ adjacency)[src, dst] > 0) & (src != dst)

def load_splits(path):
    data = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(data, dict):
        if not all((key in data for key in ['train', 'val', 'test'])):
            raise ValueError('Expected explicit train/val/test keys')
        return tuple((data[k] for k in ['train', 'val', 'test']))
    n = data.num_events
    return (data[:int(0.7 * n)], data[int(0.7 * n):int(0.85 * n)], data[int(0.85 * n):])

def snapshots(data, window, axis):
    if not data.num_events or window <= 0:
        raise ValueError('Empty partition or nonpositive window')
    time = torch.arange(data.num_events, dtype=torch.float64) if axis == 'row-order' else data.t.double()
    if not torch.isfinite(time).all() or bool((time[1:] < time[:-1]).any()):
        raise ValueError('Time must be finite and nondecreasing; samples are never reordered')
    groups = torch.floor((time - time[0]) / window).long()
    starts = torch.cat([torch.tensor([0]), torch.nonzero(groups[1:] != groups[:-1]).flatten() + 1])
    ends = torch.cat([starts[1:], torch.tensor([data.num_events])])
    output = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        src, dst = (data.src[start:end], data.dst[start:end])
        nodes, inverse = torch.unique(torch.cat([src, dst]), sorted=True, return_inverse=True)
        size = end - start
        edge_index = torch.stack([inverse[:size], inverse[size:]])
        mask = triangle_mask(edge_index, len(nodes))
        output.append(Data(edge_index=edge_index, edge_attr=data.msg[start:end].float(), num_nodes=len(nodes), orig_nodes=nodes, time=time[start:end], motif_mask=mask, y=data.attack[start:end].long(), event_index=torch.arange(start, end)))
    return output

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def contrastive_epoch(model, graphs, config, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    model.reset_memory()
    criterion = SupConHNM(config['temperature'], 0 if model.variant == 'no_hnm' else config['hard_neg_topk'])
    losses, total, count = ([], 0.0, 0)
    for i, graph in enumerate(graphs):
        graph = graph.clone().to(device)
        views = []
        for _ in range(2):
            view = graph.clone()
            view.edge_attr = augment_edge_attr(graph.edge_attr, mask_ratio=config['mask_ratio'])
            views.append(model(view))
        chosen = torch.randperm(graph.num_edges, device=device)[:config['max_supcon_n']]
        loss = criterion(views[0][1][chosen], views[1][1][chosen], graph.y[chosen])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite contrastive objective')
        model.commit([v[2] for v in views if v[2] is not None])
        total += float(loss.detach()) * graph.num_edges
        count += graph.num_edges
        if training:
            losses.append(loss)
            if len(losses) == config['bptt_snapshots'] or i == len(graphs) - 1:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                model.detach_memory()
                losses = []
    return total / count

@torch.no_grad()
def extract(model, graphs, device):
    model.eval()
    model.reset_memory()
    x, y, ids = ([], [], [])
    for graph in graphs:
        graph = graph.clone().to(device)
        embedding, _, packet = model(graph)
        if not torch.isfinite(embedding).all():
            raise FloatingPointError('Nonfinite embeddings')
        x.append(embedding.cpu())
        y.append(graph.y.cpu())
        ids.append(graph.event_index.cpu())
        model.commit([packet] if packet is not None else [])
        model.detach_memory()
    return (torch.cat(x), torch.cat(y), torch.cat(ids))

def atomic_save(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)

def _temporal_main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data', type=Path, required=True)
    pa.add_argument('--config', type=Path, default=ROOT / 'configs/temporal.json')
    pa.add_argument('--output', type=Path, required=True)
    pa.add_argument('--seed', type=int, default=42)
    pa.add_argument('--device', default='cuda')
    pa.add_argument('--time-axis', choices=['recorded', 'row-order'], required=True)
    pa.add_argument('--benign-class', type=int, required=True)
    pa.add_argument('--variant', choices=VARIANTS, default='full')
    pa.add_argument('--preflight', action='store_true')
    args = pa.parse_args()
    config = json.loads(args.config.read_text())
    split = load_splits(args.data)
    graphs = [snapshots(part, config['window'], args.time_axis) for part in split]
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, seed=args.seed, variant=args.variant, axis=args.time_axis, benign=args.benign_class), sort_keys=True).encode())
    with args.data.open('rb') as file:
        while (chunk := file.read(1024 * 1024)):
            fingerprint.update(chunk)
    protocol = dict(config=config, seed=args.seed, variant=args.variant, time_axis=args.time_axis, benign_class=args.benign_class, fingerprint=fingerprint.hexdigest(), counts=[part.num_events for part in split], snapshots=[len(g) for g in graphs], model_version='persistent_tham_gated_spatial_v1')
    if args.preflight:
        print(json.dumps(protocol, indent=2))
        return
    folder = args.output / args.variant / f'seed{args.seed}'
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError('Choose an empty output directory; previous results are not overwritten')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    seed_all(args.seed)
    model = PaperModel(split[0].msg.shape[1], args.variant, hidden=config['hidden']).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['pretrain_lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['pretrain_epochs'])
    best, best_state, stale = (float('inf'), None, 0)
    for epoch in range(config['pretrain_epochs']):
        train_loss = contrastive_epoch(model, graphs[0], config, args.device, optimizer)
        with torch.no_grad():
            val_loss = contrastive_epoch(model, graphs[1], config, args.device)
        scheduler.step()
        print(json.dumps(dict(stage='encoder', epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss)), flush=True)
        if val_loss < best:
            best, best_state, stale = (val_loss, copy.deepcopy(model.state_dict()), 0)
            atomic_save(folder / 'encoder.pt', dict(model=best_state, protocol=protocol, epoch=epoch + 1))
        else:
            stale += 1
            if stale >= config['pretrain_patience']:
                break
    model.load_state_dict(best_state)
    model.requires_grad_(False)
    xtr, ytr, _ = extract(model, graphs[0], args.device)
    xva, yva, _ = extract(model, graphs[1], args.device)
    classes = int(ytr.max()) + 1
    if int(torch.cat([ytr, yva]).min()) < 0 or int(yva.max()) >= classes:
        raise ValueError('Training must cover all class IDs')
    head = nn.Sequential(nn.Linear(config['hidden'], config['hidden']), nn.GELU(), nn.Dropout(0.15), nn.Linear(config['hidden'], classes)).to(args.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=config['head_lr'], weight_decay=config['weight_decay'])
    from sklearn.metrics import f1_score
    best, best_state, stale = (-1.0, None, 0)
    for epoch in range(config['head_epochs']):
        head.train()
        for indices in torch.randperm(len(xtr)).split(config['head_batch']):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(xtr[indices].to(args.device)), ytr[indices].to(args.device))
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            pred = torch.cat([head(x.to(args.device)).argmax(1).cpu() for x in xva.split(config['head_batch'])])
        score = f1_score(yva.numpy(), pred.numpy(), average='macro', zero_division=0)
        if score > best:
            best, best_state, stale = (score, copy.deepcopy(head.state_dict()), 0)
        else:
            stale += 1
            if stale >= config['head_patience']:
                break
    head.load_state_dict(best_state)
    head.eval()
    xtest, ytest, event_index = extract(model, graphs[2], args.device)
    with torch.no_grad():
        scores = torch.cat([head(x.to(args.device)).softmax(1).cpu() for x in xtest.split(config['head_batch'])])
    pred = scores.argmax(1)
    metrics = compute_mc_metrics_full(ytest.numpy(), pred.numpy(), scores.numpy(), args.benign_class)
    np.savez_compressed(folder / 'predictions.npz', y_true=ytest.numpy(), y_pred=pred.numpy(), y_score=scores.numpy(), embeddings=xtest.numpy(), event_index=event_index.numpy())
    atomic_save(folder / 'classifier.pt', dict(model=best_state, protocol=protocol))
    (folder / 'metrics.json').write_text(json.dumps(dict(metrics=metrics, protocol=protocol), indent=2) + '\n')
    print(json.dumps(metrics, indent=2))

def _binary_v2(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from torch.utils.data import DataLoader
    from our_model.ours_model import OursModel, SupConHNM, augment_edge_attr
    _DATA_ROOT = os.environ.get('GRAPHIDS_DATA_ROOT', os.path.join(str(RELEASE_ROOT), 'data'))
    GRAPH_DIRS = {'bot': os.path.join(_DATA_ROOT, 'v2', 'BoT_IoT', 'graphs_v2_701515'), 'cic': os.path.join(_DATA_ROOT, 'v2', 'CICIDS', 'graphs_v2_701515'), 'ton': os.path.join(_DATA_ROOT, 'v2', 'ToN_IoT', 'graphs_v2_701515'), 'unsw': os.path.join(_DATA_ROOT, 'v2', 'UNSW', 'graphs_v2_701515')}
    NICE = {'bot': 'NF-BoT-IoT-v2', 'cic': 'NF-CICIDS-v2', 'ton': 'NF-ToN-IoT-v2', 'unsw': 'NF-UNSW-NB15-v2'}
    RESULTS_DIR = os.path.join(str(RELEASE_ROOT), 'results')
    CKPT_DIR = os.path.join(str(RELEASE_ROOT), 'checkpoints_supcon_v2')
    ABLATION_CHOICES = ['full', 'no_hnm', 'no_motif_channel', 'no_flow_channel', 'no_tham', 'no_node_memory', 'no_link_memory', 'no_motif_memory', 'no_flow_geometry']

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def load_graphs(graph_dir, split):
        path = os.path.join(graph_dir, f'{split}_graphs.pt')
        return torch.load(path, weights_only=False, map_location='cpu')

    def limit_graphs_for_smoke(graphs, max_graphs, seed, split_name):
        if max_graphs is None or max_graphs <= 0 or max_graphs >= len(graphs):
            return graphs
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(graphs), size=max_graphs, replace=False).tolist())
        print(f'  [local cap] {split_name}: using {len(idx)}/{len(graphs)} graphs')
        return [graphs[i] for i in idx]

    def run_one(ds_key, args, device):
        graph_dir = GRAPH_DIRS[ds_key]
        method = args.out_method or ('our_supcon' if args.ablation == 'full' else f'our_supcon_ablate_{args.ablation}')
        model_ablation = 'full' if args.ablation == 'no_hnm' else args.ablation
        hard_neg_topk = 0 if args.ablation == 'no_hnm' else args.hard_neg_topk
        os.makedirs(CKPT_DIR, exist_ok=True)
        ckpt_name = f'supcon_{ds_key}_seed{args.seed}.pt' if method == 'our_supcon' and args.ablation == 'full' else f'supcon_{ds_key}_{method}_seed{args.seed}.pt'
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        print(f"\n{'=' * 60}")
        print(f'  SupCon on {NICE[ds_key]}  (seed={args.seed})')
        print(f'  method={method}  ablation={args.ablation}')
        print(f"{'=' * 60}")
        set_seed(args.seed)
        print('  Loading graphs...', flush=True)
        train_graphs = load_graphs(graph_dir, 'train')
        val_graphs = load_graphs(graph_dir, 'val')
        test_graphs = load_graphs(graph_dir, 'test')
        train_graphs = limit_graphs_for_smoke(train_graphs, args.max_train_graphs, args.seed + 1000, 'train')
        val_graphs = limit_graphs_for_smoke(val_graphs, args.max_val_graphs, args.seed + 2000, 'val')
        test_graphs = limit_graphs_for_smoke(test_graphs, args.max_test_graphs, args.seed + 3000, 'test')
        print(f'  Train: {len(train_graphs)} | Val: {len(val_graphs)} | Test: {len(test_graphs)}')
        edge_dim = train_graphs[0].edge_attr.shape[1]
        print(f'  edge_dim={edge_dim}')
        model = OursModel(msg_dim=edge_dim, hidden=args.hidden, mode='ssl', ablation=model_ablation).to(device)
        supcon_loss = SupConHNM(temperature=args.temperature, hard_neg_topk=hard_neg_topk)
        start_epoch = 0
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, weights_only=False, map_location=device)
            model.load_state_dict(ck['model'])
            start_epoch = ck.get('epoch', args.pretrain_epochs)
            print(f'  Loaded checkpoint epoch {start_epoch}')
        _t_pretrain_start = time.perf_counter()
        if start_epoch < args.pretrain_epochs:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs, eta_min=1e-05)
            for _ in range(start_epoch):
                scheduler.step()
            best_loss = float('inf')
            patience_cnt = 0
            print(f'  Pretraining {args.pretrain_epochs} epochs...')
            for epoch in range(start_epoch + 1, args.pretrain_epochs + 1):
                model.train()
                total_loss = 0.0
                n_batches = 0
                for i in torch.randperm(len(train_graphs)):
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
                        valid_mask = (g.y >= 0).to(device)
                        if valid_mask.sum() < 4:
                            continue
                        labels_g = (g.y[valid_mask] > 0).long().to(device)
                        loss = supcon_loss(z1[valid_mask], z2[valid_mask], labels_g)
                        if torch.isnan(loss):
                            continue
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        total_loss += loss.item()
                        n_batches += 1
                        model.detach_memory()
                    except Exception:
                        model.reset_memory()
                        continue
                scheduler.step()
                avg = total_loss / max(n_batches, 1)
                if epoch % 5 == 0 or epoch == 1:
                    print(f'  Epoch {epoch:>3}/{args.pretrain_epochs}  loss={avg:.4f}  lr={scheduler.get_last_lr()[0]:.2e}', flush=True)
                if epoch % 10 == 0:
                    torch.save({'model': model.state_dict(), 'epoch': epoch}, ckpt_path)
                if avg < best_loss:
                    best_loss = avg
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= args.pretrain_patience:
                        print(f'  Early stop epoch {epoch}')
                        break
            torch.save({'model': model.state_dict(), 'epoch': epoch}, ckpt_path)
            print('  Pretraining done.')
        else:
            print('  Skipping pretraining (checkpoint found).')
        args._pretrain_time_s = time.perf_counter() - _t_pretrain_start
        model.eval()
        print('  Extracting embeddings...')

        def extract(graphs):
            embs, ys = ([], [])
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
            return (torch.cat(embs), torch.cat(ys))
        X_tr, y_tr = extract(train_graphs)
        X_va, y_va = extract(val_graphs)
        X_te, y_te = extract(test_graphs)
        tr_m = y_tr >= 0
        X_tr, y_tr = (X_tr[tr_m], (y_tr[tr_m] > 0).long())
        va_m = y_va >= 0
        X_va, y_va = (X_va[va_m], (y_va[va_m] > 0).long())
        te_m = y_te >= 0
        X_te, y_te = (X_te[te_m], (y_te[te_m] > 0).long())
        print(f'  Emb shapes: train={X_tr.shape} val={X_va.shape} test={X_te.shape}')
        head = nn.Sequential(nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(args.hidden // 2, 2)).to(device)
        head_opt = torch.optim.Adam(head.parameters(), lr=args.head_lr, weight_decay=0.0001)
        n_pos = y_tr.sum().item()
        n_neg = len(y_tr) - n_pos
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / max(n_pos, 1)], device=device))
        loader = DataLoader(torch.utils.data.TensorDataset(X_tr, y_tr), batch_size=4096, shuffle=True)
        best_vf1 = 0.0
        best_sd = None
        patience_h = 0
        print(f'  Training head {args.head_epochs} epochs...')
        for ep in range(1, args.head_epochs + 1):
            head.train()
            for xb, yb in loader:
                xb, yb = (xb.to(device), yb.to(device))
                head_opt.zero_grad()
                criterion(head(xb), yb).backward()
                head_opt.step()
            head.eval()
            with torch.no_grad():
                vp = head(X_va.to(device)).argmax(1).cpu()
            vf1 = f1_score(y_va, vp, average='macro', zero_division=0)
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_sd = {k: v.clone() for k, v in head.state_dict().items()}
                patience_h = 0
            else:
                patience_h += 1
                if patience_h >= args.head_patience:
                    print(f'  Head early stop ep {ep}  best_vf1={best_vf1:.4f}')
                    break
        if best_sd:
            head.load_state_dict(best_sd)
        print('  Evaluating...')
        head.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = head(X_te.to(device))
            proba = torch.softmax(logits, 1)[:, 1].cpu().numpy()
            preds = logits.argmax(1).cpu().numpy()
        pred_time = time.perf_counter() - t0
        y_np = y_te.numpy()
        f1m = f1_score(y_np, preds, average='macro', zero_division=0)
        f1b = f1_score(y_np, preds, average='binary', zero_division=0)
        f1w = f1_score(y_np, preds, average='weighted', zero_division=0)
        pr = average_precision_score(y_np, proba)
        try:
            roc = roc_auc_score(y_np, proba)
        except:
            roc = float('nan')
        from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef, accuracy_score, confusion_matrix
        import math
        p0, r0, f0, _ = precision_recall_fscore_support(y_np, preds, labels=[0], zero_division=0)
        p1, r1, f1c, _ = precision_recall_fscore_support(y_np, preds, labels=[1], zero_division=0)
        acc = accuracy_score(y_np, preds)
        tn, fp, fn, tp = confusion_matrix(y_np, preds, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if fp + tn > 0 else 0.0
        sens = tp / (tp + fn) if tp + fn > 0 else 0.0
        spec = tn / (tn + fp) if tn + fp > 0 else 0.0
        gmean = math.sqrt(sens * spec)
        from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
        emb_np = X_te.numpy()
        try:
            sil = float(silhouette_score(emb_np[:5000], y_np[:5000]))
        except:
            sil = float('nan')
        try:
            dbi = float(davies_bouldin_score(emb_np, y_np))
        except:
            dbi = float('nan')
        try:
            chi = float(calinski_harabasz_score(emb_np, y_np))
        except:
            chi = float('nan')
        metrics = {'dataset': NICE[ds_key], 'seed': args.seed, 'model': method, 'ablation': args.ablation, 'split': '70/15/15', 'version': 'v2', 'accuracy': float(acc), 'f1_macro': float(f1m), 'f1_binary': float(f1b), 'f1_weighted': float(f1w), 'macro_f1': float(f1m), 'weighted_f1': float(f1w), 'mcc': float(matthews_corrcoef(y_np, preds)), 'auprc_global': float(pr), 'auprc': float(pr), 'roc_auc': float(roc), 'far': float(far), 'gmean': float(gmean), 'pred_time_s': float(pred_time), 'pretrain_time_s': float(getattr(args, '_pretrain_time_s', 0.0)), 'n_test': int(len(y_np)), 'n_attack': int(y_np.sum()), 'n_benign': int(len(y_np) - y_np.sum()), 'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'silhouette': sil, 'dbi': dbi, 'chi': chi, 'per_class': {'0': {'precision': float(p0[0]), 'recall': float(r0[0]), 'f1': float(f0[0])}, '1': {'precision': float(p1[0]), 'recall': float(r1[0]), 'f1': float(f1c[0])}}}
        struct_dir = os.path.join(RESULTS_DIR, 'v2', ds_key, method, f'seed{args.seed}')
        os.makedirs(struct_dir, exist_ok=True)
        with open(os.path.join(struct_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(os.path.join(struct_dir, 'predictions.npz'), y_true=y_np, y_pred=preds, y_proba=proba, logits=logits.cpu().numpy(), embeddings=emb_np)
        import shutil as _sh
        if os.path.exists(ckpt_path):
            _sh.copy2(ckpt_path, os.path.join(struct_dir, 'checkpoint.pt'))
        from utils.plots import save_all_plots
        save_all_plots(os.path.join(struct_dir, 'plots'), y_np, preds, np.stack([1 - proba, proba], axis=1), embeddings=emb_np, title_prefix=f'{NICE[ds_key]} {method} seed{args.seed}', do_tsne=True)
        print(f'\n  Results {NICE[ds_key]}:')
        print(f'    F1-macro={f1m:.4f}  F1-binary={f1b:.4f}  PR-AUC={pr:.4f}  ROC-AUC={roc:.4f}')
        return metrics

    def main():
        parser = argparse.ArgumentParser(description='Our SupCon model on NF v2 (split 70/15/15)')
        parser.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=['bot', 'cic', 'ton', 'unsw'])
        parser.add_argument('--seed', type=int, default=_settings['cli']['--seed'])
        parser.add_argument('--data-root', type=str, default=_settings['cli']['--data-root'], help='Path to the prepared data root.')
        parser.add_argument('--hidden', type=int, default=_settings['cli']['--hidden'])
        parser.add_argument('--pretrain-epochs', type=int, default=_settings['cli']['--pretrain-epochs'])
        parser.add_argument('--pretrain-patience', type=int, default=_settings['cli']['--pretrain-patience'])
        parser.add_argument('--pretrain-lr', type=float, default=_settings['cli']['--pretrain-lr'])
        parser.add_argument('--temperature', type=float, default=_settings['cli']['--temperature'])
        parser.add_argument('--hard-neg-topk', type=int, default=_settings['cli']['--hard-neg-topk'])
        parser.add_argument('--ablation', choices=ABLATION_CHOICES, default=_settings['cli']['--ablation'])
        parser.add_argument('--out-method', type=str, default=_settings['cli']['--out-method'], help='Results subfolder/model name. Defaults to our_supcon or our_supcon_ablate_<ablation>.')
        parser.add_argument('--head-epochs', type=int, default=_settings['cli']['--head-epochs'])
        parser.add_argument('--head-patience', type=int, default=_settings['cli']['--head-patience'])
        parser.add_argument('--head-lr', type=float, default=_settings['cli']['--head-lr'])
        parser.add_argument('--device', type=str, default=_settings['cli']['--device'])
        parser.add_argument('--max-train-graphs', type=int, default=_settings['cli']['--max-train-graphs'], help='Local ablation/smoke: cap train snapshots; default uses all graphs.')
        parser.add_argument('--max-val-graphs', type=int, default=_settings['cli']['--max-val-graphs'], help='Local ablation/smoke: cap val snapshots; default uses all graphs.')
        parser.add_argument('--max-test-graphs', type=int, default=_settings['cli']['--max-test-graphs'], help='Local ablation/smoke: cap test snapshots; default uses all graphs.')
        args = parser.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[device] {device}')
        if args.data_root:
            nonlocal GRAPH_DIRS
            GRAPH_DIRS = {'bot': os.path.join(args.data_root, 'v2', 'BoT_IoT', 'graphs_v2_701515'), 'ton': os.path.join(args.data_root, 'v2', 'ToN_IoT', 'graphs_v2_701515'), 'cic': os.path.join(args.data_root, 'v2', 'CICIDS', 'graphs_v2_701515'), 'unsw': os.path.join(args.data_root, 'v2', 'UNSW', 'graphs_v2_701515')}
            print(f'[data-root] {args.data_root}')
        os.makedirs(RESULTS_DIR, exist_ok=True)
        all_results = {}
        had_errors = False
        for ds_key in args.datasets:
            try:
                all_results[ds_key] = run_one(ds_key, args, device)
            except Exception as e:
                import traceback
                traceback.print_exc()
                all_results[ds_key] = {'error': str(e)}
                had_errors = True
        summary_method = args.out_method or ('our_supcon' if args.ablation == 'full' else f'our_supcon_ablate_{args.ablation}')
        out = os.path.join(RESULTS_DIR, f'{summary_method}_v2_seed{args.seed}.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, default=float)
        print(f'\nSaved -> {out}')
        print('\n' + '=' * 65)
        print(f"{'Dataset':<22} {'F1-macro':>10} {'PR-AUC':>10} {'ROC-AUC':>10}")
        print('=' * 65)
        for k, m in all_results.items():
            if 'error' in m:
                print(f'  {NICE.get(k, k):<20}  ERROR')
            else:
                print(f"  {m['dataset']:<20}  {m['f1_macro']:>10.4f}  {m['auprc_global']:>10.4f}  {m['roc_auc']:>10.4f}")
        print('=' * 65)
        if had_errors:
            raise SystemExit('SupCon v2 finished with at least one failed dataset; see the log above.')
    return main

def _binary_v3(_settings):
    from paths import RELEASE_ROOT
    import argparse
    import json
    import os
    import sys
    import time
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader
    SCRIPT_DIR = str(RELEASE_ROOT)
    sys.path.insert(0, SCRIPT_DIR)
    from our_model.ours_model import OursModel, SupConHNM, augment_edge_attr
    from utils.metrics_full import compute_all_metrics, compute_embedding_metrics, save_predictions, save_metrics_json, print_metrics_summary
    from utils.plots import save_all_plots
    _DATA_ROOT = os.environ.get('GRAPHIDS_DATA_ROOT', os.path.join(SCRIPT_DIR, 'data'))
    GRAPH_DIRS = {'bot': os.path.join(_DATA_ROOT, 'v3', 'NF_BoT_IoT', 'graphs_v3_unified'), 'cic': os.path.join(_DATA_ROOT, 'v3', 'NF_CICIDS2018', 'graphs_v3_unified'), 'ton': os.path.join(_DATA_ROOT, 'v3', 'NF_ToN_IoT', 'graphs_v3_unified'), 'unsw': os.path.join(_DATA_ROOT, 'v3', 'NF_UNSW_NB15', 'graphs_v3_unified')}
    NICE = {'bot': 'NF-BoT-IoT-v3', 'cic': 'NF-CICIDS2018-v3', 'ton': 'NF-ToN-IoT-v3', 'unsw': 'NF-UNSW-NB15-v3'}
    CKPT_DIR = os.path.join(SCRIPT_DIR, 'checkpoints_supcon_v3')
    ABLATION_CHOICES = ['full', 'no_hnm', 'no_motif_channel', 'no_flow_channel', 'no_tham', 'no_node_memory', 'no_link_memory', 'no_motif_memory', 'no_flow_geometry']

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def make_out_dir(ds_key, seed, method='our_supcon'):
        d = os.path.join(SCRIPT_DIR, 'results', 'v3', ds_key, method, f'seed{seed}')
        os.makedirs(os.path.join(d, 'plots'), exist_ok=True)
        return d

    def compact_graph(g):
        if g.edge_index.size(1) == 0:
            return g
        unique_nodes, new_edge_index = (g.edge_index.unique(return_inverse=False), None)
        unique_nodes = g.edge_index.reshape(-1).unique()
        n_new = unique_nodes.size(0)
        if n_new >= g.num_nodes:
            return g
        mapping = torch.full((g.num_nodes,), -1, dtype=torch.long)
        mapping[unique_nodes] = torch.arange(n_new)
        g2 = g.__copy__()
        g2.edge_index = mapping[g.edge_index]
        g2.num_nodes = n_new
        return g2

    def load_graphs(graph_dir, split):
        path = os.path.join(graph_dir, f'{split}_graphs.pt')
        graphs = torch.load(path, weights_only=False, map_location='cpu')
        return [compact_graph(g) for g in graphs]

    def limit_graphs_for_smoke(graphs, max_graphs, seed, split_name):
        if max_graphs is None or max_graphs <= 0 or max_graphs >= len(graphs):
            return graphs
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(graphs), size=max_graphs, replace=False).tolist())
        print(f'  [local cap] {split_name}: using {len(idx)}/{len(graphs)} graphs')
        return [graphs[i] for i in idx]

    def extract_embeddings(model, graphs, device):
        embs, ys = ([], [])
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
            return (torch.zeros(0), torch.zeros(0, dtype=torch.long))
        return (torch.cat(embs), torch.cat(ys))

    def run_one(ds_key, args, device, train_graphs=None, val_graphs=None, test_graphs=None):
        graph_dir = GRAPH_DIRS[ds_key]
        method = args.out_method or ('our_supcon' if args.ablation == 'full' else f'our_supcon_ablate_{args.ablation}')
        model_ablation = 'full' if args.ablation == 'no_hnm' else args.ablation
        hard_neg_topk = 0 if args.ablation == 'no_hnm' else args.hard_neg_topk
        out_dir = make_out_dir(ds_key, args.seed, method)
        ckpt_name = f'supcon_{ds_key}_seed{args.seed}.pt' if method == 'our_supcon' and args.ablation == 'full' else f'supcon_{ds_key}_{method}_seed{args.seed}.pt'
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        os.makedirs(CKPT_DIR, exist_ok=True)
        print(f"\n{'=' * 65}")
        print(f'  Notre Modele SupCon  |  {NICE[ds_key]}  |  seed={args.seed}')
        print(f'  method={method}  ablation={args.ablation}')
        print(f"{'=' * 65}")
        set_seed(args.seed)
        if train_graphs is None:
            print('  Chargement des graphs...', flush=True)
            train_graphs = load_graphs(graph_dir, 'train')
            val_graphs = load_graphs(graph_dir, 'val')
            test_graphs = load_graphs(graph_dir, 'test')
        print(f'  Train={len(train_graphs)}  Val={len(val_graphs)}  Test={len(test_graphs)}')
        edge_dim = train_graphs[0].edge_attr.shape[1]
        print(f'  edge_dim={edge_dim}  hidden={args.hidden}')
        model = OursModel(msg_dim=edge_dim, hidden=args.hidden, mode='ssl', ablation=model_ablation).to(device)
        supcon_loss = SupConHNM(temperature=args.temperature, hard_neg_topk=hard_neg_topk)
        t_train_start = time.perf_counter()
        pretrain_log = []
        start_epoch = 0
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, weights_only=False, map_location=device)
            model.load_state_dict(ck['model'])
            start_epoch = ck.get('epoch', args.pretrain_epochs)
            print(f'  Checkpoint trouve : epoch {start_epoch}', flush=True)
        if start_epoch < args.pretrain_epochs:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs, eta_min=1e-05)
            for _ in range(start_epoch):
                scheduler.step()
            best_val_loss = float('inf')
            patience_cnt = 0
            print(f'  Pretraining SupCon ({args.pretrain_epochs} epochs)...')
            for epoch in range(start_epoch + 1, args.pretrain_epochs + 1):
                model.train()
                total_loss, n_batches = (0.0, 0)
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
                        valid_mask = (g.y >= 0).to(device)
                        labels_g = (g.y > 0).long().to(device)
                        if valid_mask.sum() < 4:
                            continue
                        z1v = z1[valid_mask]
                        z2v = z2[valid_mask]
                        lg = labels_g[valid_mask]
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
                            z1s, z2s, ls = (z1v[perm], z2v[perm], lg[perm])
                        else:
                            z1s, z2s, ls = (z1v, z2v, lg)
                        loss = supcon_loss(z1s, z2s, ls)
                        if torch.isnan(loss):
                            continue
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        total_loss += loss.item()
                        n_batches += 1
                        model.detach_memory()
                    except Exception:
                        model.reset_memory()
                        continue
                scheduler.step()
                avg_loss = total_loss / max(n_batches, 1)
                pretrain_log.append({'epoch': epoch, 'loss': float(avg_loss)})
                if epoch % 5 == 0 or epoch == 1:
                    print(f'  Epoch {epoch:>3}/{args.pretrain_epochs}  loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}', flush=True)
                if epoch % 10 == 0:
                    torch.save({'model': model.state_dict(), 'epoch': epoch}, ckpt_path)
                if avg_loss < best_val_loss:
                    best_val_loss = avg_loss
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                if patience_cnt >= args.pretrain_patience:
                    print(f'  Early stopping epoch {epoch}')
                    break
            torch.save({'model': model.state_dict(), 'epoch': epoch}, ckpt_path)
            print('  Pretraining termine.')
        else:
            print('  Pretraining ignore (checkpoint present).')
        pretrain_time_s = time.perf_counter() - t_train_start
        print('  Extraction des embeddings...', flush=True)
        X_train, y_train = extract_embeddings(model, train_graphs, device)
        X_val, y_val = extract_embeddings(model, val_graphs, device)
        X_test, y_test = extract_embeddings(model, test_graphs, device)
        tr_m = y_train >= 0
        X_train, y_train = (X_train[tr_m], (y_train[tr_m] > 0).long())
        va_m = y_val >= 0
        X_val, y_val = (X_val[va_m], (y_val[va_m] > 0).long())
        te_m = y_test >= 0
        X_test, y_test = (X_test[te_m], (y_test[te_m] > 0).long())
        print(f'  Train={X_train.shape}  Val={X_val.shape}  Test={X_test.shape}')
        head = nn.Sequential(nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(args.hidden // 2, 2)).to(device)
        n_pos = y_train.sum().item()
        n_neg = len(y_train) - n_pos
        pos_w = n_neg / max(n_pos, 1)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device, dtype=torch.float32))
        head_opt = torch.optim.Adam(head.parameters(), lr=args.head_lr, weight_decay=0.0001)
        loader = DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=4096, shuffle=True)
        best_val_f1 = 0.0
        best_head_sd = None
        patience_h = 0
        print(f'  Head training ({args.head_epochs} epochs)...', flush=True)
        for ep in range(1, args.head_epochs + 1):
            head.train()
            for xb, yb in loader:
                xb, yb = (xb.to(device), yb.to(device))
                loss = criterion(head(xb), yb)
                head_opt.zero_grad()
                loss.backward()
                head_opt.step()
            head.eval()
            with torch.no_grad():
                vp = head(X_val.to(device)).argmax(1).cpu()
            vf1 = f1_score(y_val, vp, average='macro', zero_division=0)
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_head_sd = {k: v.clone() for k, v in head.state_dict().items()}
                patience_h = 0
            else:
                patience_h += 1
            if patience_h >= args.head_patience:
                print(f'  Head early stop ep={ep}  best_val_f1={best_val_f1:.4f}')
                break
        if best_head_sd:
            head.load_state_dict(best_head_sd)
        print('  Evaluation test...', flush=True)
        head.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            test_logits = head(X_test.to(device)).cpu()
            test_proba = torch.softmax(test_logits, dim=1).numpy()
            test_preds = test_logits.argmax(1).numpy()
        pred_time = time.perf_counter() - t0
        y_np = y_test.numpy()
        emb_np = X_test.numpy()
        metrics = compute_all_metrics(y_true=y_np, y_pred=test_preds, y_proba=test_proba, embeddings=emb_np)
        from sklearn.metrics import confusion_matrix as _cm
        _cmx = _cm(y_np, test_preds, labels=[0, 1])
        tn, fp, fn, tp = (int(_cmx[0, 0]), int(_cmx[0, 1]), int(_cmx[1, 0]), int(_cmx[1, 1]))
        metrics['dataset'] = NICE[ds_key]
        metrics['seed'] = int(args.seed)
        metrics['pred_time_s'] = float(pred_time)
        metrics['pretrain_time_s'] = float(pretrain_time_s)
        metrics['n_test'] = int(len(y_np))
        metrics['n_attack'] = int(y_np.sum())
        metrics['n_benign'] = int(len(y_np) - y_np.sum())
        metrics['tp'] = tp
        metrics['tn'] = tn
        metrics['fp'] = fp
        metrics['fn'] = fn
        metrics['model'] = method
        metrics['ablation'] = args.ablation
        metrics['split'] = '70/15/15'
        metrics['version'] = 'v3'
        save_metrics_json(metrics, os.path.join(out_dir, 'metrics.json'))
        np.savez_compressed(os.path.join(out_dir, 'predictions.npz'), y_true=y_np, y_pred=test_preds, y_proba=test_proba, logits=test_logits.numpy(), embeddings=emb_np)
        import shutil
        if os.path.exists(ckpt_path):
            shutil.copy2(ckpt_path, os.path.join(out_dir, 'checkpoint.pt'))
        import json as _json
        with open(os.path.join(out_dir, 'train_log.json'), 'w') as _f:
            _json.dump({'pretrain': pretrain_log}, _f, indent=2)
        save_all_plots(out_dir=os.path.join(out_dir, 'plots'), y_true=y_np, y_pred=test_preds, y_proba=test_proba, embeddings=emb_np, title_prefix=f'{NICE[ds_key]} SupCon seed{args.seed}', do_tsne=True)
        print_metrics_summary(metrics, method_name=f'SupCon {NICE[ds_key]} seed{args.seed}')
        print(f'  --> Resultats : {out_dir}', flush=True)
        return metrics

    def main():
        parser = argparse.ArgumentParser(description='Notre SupCon sur NF v3 (split 70/15/15)')
        parser.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=['bot', 'cic', 'ton', 'unsw'])
        parser.add_argument('--seed', type=int, default=_settings['cli']['--seed'])
        parser.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'], help='Lancer sur plusieurs seeds (overrides --seed)')
        parser.add_argument('--hidden', type=int, default=_settings['cli']['--hidden'])
        parser.add_argument('--pretrain-epochs', type=int, default=_settings['cli']['--pretrain-epochs'])
        parser.add_argument('--pretrain-patience', type=int, default=_settings['cli']['--pretrain-patience'])
        parser.add_argument('--pretrain-lr', type=float, default=_settings['cli']['--pretrain-lr'])
        parser.add_argument('--temperature', type=float, default=_settings['cli']['--temperature'], help='Temp SupConHNM (0.5 evite NaN a init, 0.1 apres warmup)')
        parser.add_argument('--hard-neg-topk', type=int, default=_settings['cli']['--hard-neg-topk'])
        parser.add_argument('--ablation', choices=ABLATION_CHOICES, default=_settings['cli']['--ablation'])
        parser.add_argument('--out-method', type=str, default=_settings['cli']['--out-method'], help='Results subfolder/model name. Defaults to our_supcon or our_supcon_ablate_<ablation>.')
        parser.add_argument('--max-supcon-n', type=int, default=_settings['cli']['--max-supcon-n'], help='Max edges per snapshot for SupCon loss (avoids [2N×2N] OOM)')
        parser.add_argument('--head-epochs', type=int, default=_settings['cli']['--head-epochs'])
        parser.add_argument('--head-patience', type=int, default=_settings['cli']['--head-patience'])
        parser.add_argument('--head-lr', type=float, default=_settings['cli']['--head-lr'])
        parser.add_argument('--device', type=str, default=_settings['cli']['--device'])
        parser.add_argument('--data-root', type=str, default=_settings['cli']['--data-root'], help='Path to the prepared data root.')
        parser.add_argument('--tsne', action='store_true', help='Generer plots t-SNE (lent, ~5min par dataset)')
        parser.add_argument('--max-train-graphs', type=int, default=_settings['cli']['--max-train-graphs'], help='Local ablation/smoke: cap train snapshots; default uses all graphs.')
        parser.add_argument('--max-val-graphs', type=int, default=_settings['cli']['--max-val-graphs'], help='Local ablation/smoke: cap val snapshots; default uses all graphs.')
        parser.add_argument('--max-test-graphs', type=int, default=_settings['cli']['--max-test-graphs'], help='Local ablation/smoke: cap test snapshots; default uses all graphs.')
        args = parser.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[device] {device}  |  GPU: {(torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A')}")
        if args.data_root:
            nonlocal GRAPH_DIRS
            GRAPH_DIRS = {'bot': os.path.join(args.data_root, 'v3', 'NF_BoT_IoT', 'graphs_v3_unified'), 'cic': os.path.join(args.data_root, 'v3', 'NF_CICIDS2018', 'graphs_v3_unified'), 'ton': os.path.join(args.data_root, 'v3', 'NF_ToN_IoT', 'graphs_v3_unified'), 'unsw': os.path.join(args.data_root, 'v3', 'NF_UNSW', 'graphs_v3_unified')}
            print(f'[data-root] {args.data_root}')
        seeds = args.seeds if args.seeds else [args.seed]
        summary = {}
        for ds_key in args.datasets:
            graph_dir = GRAPH_DIRS[ds_key]
            print(f'\n[Chargement {NICE[ds_key]}...]', flush=True)
            t0_load = time.perf_counter()
            train_g = load_graphs(graph_dir, 'train')
            val_g = load_graphs(graph_dir, 'val')
            test_g = load_graphs(graph_dir, 'test')
            train_g = limit_graphs_for_smoke(train_g, args.max_train_graphs, 1000 + len(ds_key), 'train')
            val_g = limit_graphs_for_smoke(val_g, args.max_val_graphs, 2000 + len(ds_key), 'val')
            test_g = limit_graphs_for_smoke(test_g, args.max_test_graphs, 3000 + len(ds_key), 'test')
            print(f'  Chargement OK en {time.perf_counter() - t0_load:.1f}s  Train={len(train_g)} Val={len(val_g)} Test={len(test_g)}', flush=True)
            for seed in seeds:
                args.seed = seed
                key = f'{ds_key}_seed{seed}'
                try:
                    m = run_one(ds_key, args, device, train_graphs=train_g, val_graphs=val_g, test_graphs=test_g)
                    summary[key] = m
                except Exception as e:
                    import traceback
                    print(f'\nERROR [{key}]: {e}')
                    traceback.print_exc()
                    summary[key] = {'error': str(e)}
            del train_g, val_g, test_g
            import gc
            gc.collect()
        print(f"\n{'=' * 85}")
        print(f"{'Dataset':<22} {'Seed':>4} {'F1-macro':>10} {'F1-w':>8} {'MCC':>8} {'ROC-AUC':>9} {'AUPRC':>8} {'Silhouette':>11}")
        print('=' * 85)
        for key, m in summary.items():
            if 'error' in m:
                print(f"  {key:<30}  ERROR: {m['error'][:40]}")
            else:
                print(f"  {m.get('dataset', '?'):<20} {m.get('seed', 0):>4}  {m.get('f1_macro', 0):>10.4f}  {m.get('f1_weighted', 0):>8.4f}  {m.get('mcc', 0):>8.4f}  {m.get('roc_auc', 0):>9.4f}  {m.get('auprc_global', 0):>8.4f}  {m.get('silhouette', 0):>11.4f}")
        print('=' * 85)
        summary_method = args.out_method or ('our_supcon' if args.ablation == 'full' else f'our_supcon_ablate_{args.ablation}')
        out_summary = os.path.join(SCRIPT_DIR, 'results', 'v3', f"summary_{summary_method}_seeds{'_'.join((str(s) for s in seeds))}.json")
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
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader, WeightedRandomSampler
    SCRIPT_DIR = RELEASE_ROOT
    sys.path.insert(0, str(SCRIPT_DIR))
    from our_model.ours_model import OursModel, SupConHNM, augment_edge_attr
    from eval_utils import compute_mc_metrics_full, save_loss_curve, save_all_artifacts
    from adapt.load_our_split import REGISTRY, override_registry_root, BENIGN_ATK, N_CLASSES_MC, CIC_V3_GROUPING
    from dids_setup import ADDITIONAL_V2, V3_DATASETS
    _ALL_DS = {**ADDITIONAL_V2, **V3_DATASETS}
    RESULTS_DIR = SCRIPT_DIR / 'results'
    CKPT_DIR_BIN = SCRIPT_DIR / 'checkpoints_supcon_v3'
    CKPT_DIR_MC = SCRIPT_DIR / 'checkpoints_supcon_mc_all'
    P1_HP = _copy_settings(_settings['values']['P1_HP'])
    P2_HP = _copy_settings(_settings['values']['P2_HP'])
    RUN_PROFILE = 'default'
    OUT_METHOD = 'our_supcon_mc'
    FORCE_PRETRAIN = False
    ABLATION = 'full'
    ABLATION_CHOICES = ['full', 'no_hnm', 'no_motif_channel', 'no_flow_channel', 'no_tham', 'no_node_memory', 'no_link_memory', 'no_motif_memory', 'no_flow_geometry']
    PROFILE_PRESETS = _copy_settings(_settings['values']['PROFILE_PRESETS'])

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def compact_graph(g):
        if g.edge_index.size(1) == 0:
            return g
        unique_nodes = g.edge_index.reshape(-1).unique()
        n_new = unique_nodes.size(0)
        if n_new >= g.num_nodes:
            return g
        mapping = torch.full((g.num_nodes,), -1, dtype=torch.long)
        mapping[unique_nodes] = torch.arange(n_new)
        g2 = g.__copy__()
        g2.edge_index = mapping[g.edge_index]
        g2.num_nodes = n_new
        return g2

    def load_snapshots(graph_dir: Path, split: str):
        path = graph_dir / f'{split}_graphs.pt'
        assert path.exists(), f'Manquant: {path}'
        graphs = torch.load(path, weights_only=False, map_location='cpu')
        return [compact_graph(g) for g in graphs]

    def limit_graphs_for_smoke(graphs, max_graphs: int | None, seed: int, split: str):
        if max_graphs is None or max_graphs <= 0 or len(graphs) <= max_graphs:
            return graphs
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(graphs), size=max_graphs, replace=False))
        print(f'  [smoke] {split}: using {len(idx)}/{len(graphs)} graphs')
        return [graphs[int(i)] for i in idx]

    def multiclass_labels_for_graph(g, ds_key: str, device: str):
        y = g.y.clone().long()
        if ds_key == 'cic_v3':
            y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()], dtype=torch.long)
        return (y.to(device), (y >= 0).to(device))

    def balanced_supcon_indices(labels: torch.Tensor, max_n: int) -> torch.Tensor:
        if labels.numel() <= max_n:
            return torch.arange(labels.numel(), device=labels.device)
        classes = labels.unique(sorted=True)
        per_cls = max(1, max_n // max(int(classes.numel()), 1))
        chunks = []
        for cls in classes:
            idx = (labels == cls).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            take = min(idx.numel(), per_cls)
            chunks.append(idx[torch.randperm(idx.numel(), device=labels.device)[:take]])
        if not chunks:
            return torch.randperm(labels.numel(), device=labels.device)[:max_n]
        out = torch.cat(chunks)
        if out.numel() < max_n:
            keep = torch.ones(labels.numel(), dtype=torch.bool, device=labels.device)
            keep[out] = False
            pool = keep.nonzero(as_tuple=True)[0]
            extra = min(pool.numel(), max_n - out.numel())
            if extra > 0:
                out = torch.cat([out, pool[torch.randperm(pool.numel(), device=labels.device)[:extra]]])
        return out[torch.randperm(out.numel(), device=labels.device)[:max_n]]

    def parse_confusion_pairs(spec: str | None, ds_key: str) -> list[tuple[int, int]]:
        if spec is None:
            return []
        spec = str(spec).strip().lower()
        if not spec:
            return []
        if spec == 'auto':
            if ds_key in {'ton_v2', 'ton_v3'}:
                return [(2, 3), (4, 9), (5, 7)]
            if ds_key in {'bot_v2', 'bot_v3'}:
                return [(1, 2), (3, 4)]
            return []
        pairs = []
        for chunk in spec.split(','):
            chunk = chunk.strip()
            if not chunk:
                continue
            sep = '-' if '-' in chunk else ':'
            a, b = chunk.split(sep, 1)
            pairs.append((int(a), int(b)))
        return pairs

    def confusion_aware_margin_loss(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor, pairs: list[tuple[int, int]], margin: float, max_per_class: int) -> torch.Tensor:
        if not pairs:
            return z1.new_tensor(0.0)
        z = torch.cat([z1, z2], dim=0)
        lab = torch.cat([labels, labels], dim=0)
        losses = []
        for a, b in pairs:
            ia = (lab == int(a)).nonzero(as_tuple=True)[0]
            ib = (lab == int(b)).nonzero(as_tuple=True)[0]
            if ia.numel() == 0 or ib.numel() == 0:
                continue
            if ia.numel() > max_per_class:
                ia = ia[torch.randperm(ia.numel(), device=ia.device)[:max_per_class]]
            if ib.numel() > max_per_class:
                ib = ib[torch.randperm(ib.numel(), device=ib.device)[:max_per_class]]
            sim = torch.mm(z[ia], z[ib].T)
            losses.append(torch.relu(sim - float(margin)).pow(2).mean())
        if not losses:
            return z1.new_tensor(0.0)
        return torch.stack(losses).mean()

    def _checkpoint_is_compatible(ck: dict, hp: dict, ds_key: str) -> bool:
        meta = ck.get('meta', {})
        if not isinstance(meta, dict):
            return False
        expected = {'ds_key': ds_key, 'profile': RUN_PROFILE, 'hidden': int(hp['hidden']), 'mc_labels': True}
        if not all((meta.get(k) == v for k, v in expected.items())):
            return False
        checks = [('binary_supcon_mix', 0.0), ('confusion_loss_weight', 0.0), ('confusion_margin', 0.15)]
        for key, default in checks:
            if abs(float(meta.get(key, default)) - float(hp.get(key, default))) >= 1e-09:
                return False
        if float(meta.get('confusion_loss_weight', 0.0)) == 0.0 and float(hp.get('confusion_loss_weight', 0.0)) == 0.0:
            return True
        return str(meta.get('confusion_pairs', '')) == str(hp.get('confusion_pairs', ''))

    def pretrain_supcon(model, train_graphs, device, hp, ckpt_path: Path, ds_key: str):
        supcon_loss = SupConHNM(temperature=hp['temperature'], hard_neg_topk=hp['hard_neg_topk'])
        confusion_pairs = parse_confusion_pairs(hp.get('confusion_pairs', ''), ds_key)
        conf_w = float(hp.get('confusion_loss_weight', 0.0))
        if conf_w > 0 and confusion_pairs:
            print(f'  Confusion-aware SupCon pairs={confusion_pairs} weight={conf_w}', flush=True)
        if ckpt_path.exists() and (not FORCE_PRETRAIN):
            ck = torch.load(ckpt_path, weights_only=False, map_location=device)
            if _checkpoint_is_compatible(ck, hp, ds_key):
                model.load_state_dict(ck['model'])
                print(f'  Phase 1 checkpoint charge ({ckpt_path.name})')
                return model
            print(f'  Phase 1 checkpoint ignore: metadata incompatible/stale ({ckpt_path.name})')
        elif ckpt_path.exists() and FORCE_PRETRAIN:
            print(f'  Phase 1 checkpoint ignore: --force-pretrain ({ckpt_path.name})')
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp['pretrain_lr'], weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp['pretrain_epochs'], eta_min=1e-05)
        best_loss = float('inf')
        patience_cnt = 0
        print(f"  Phase 1 SupCon ({hp['pretrain_epochs']} ep)...")
        for epoch in range(1, hp['pretrain_epochs'] + 1):
            model.train()
            total = 0.0
            nb = 0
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
                    labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
                    if valid_mask.sum() < 4:
                        continue
                    z1v = z1[valid_mask]
                    z2v = z2[valid_mask]
                    lg = labels_g[valid_mask]
                    N = z1v.size(0)
                    if N > hp['max_supcon_n']:
                        perm = balanced_supcon_indices(lg, hp['max_supcon_n'])
                        z1s, z2s, ls = (z1v[perm], z2v[perm], lg[perm])
                    else:
                        z1s, z2s, ls = (z1v, z2v, lg)
                    loss_mc = supcon_loss(z1s, z2s, ls)
                    mix = float(hp.get('binary_supcon_mix', 0.0))
                    if mix > 0:
                        ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != 'cic_v3' else 0
                        bin_labels = (ls != int(ben_cls)).long()
                        loss_bin = supcon_loss(z1s, z2s, bin_labels)
                        loss = (1.0 - mix) * loss_mc + mix * loss_bin
                    else:
                        loss = loss_mc
                    if conf_w > 0 and confusion_pairs:
                        loss_conf = confusion_aware_margin_loss(z1s, z2s, ls, confusion_pairs, margin=float(hp.get('confusion_margin', 0.15)), max_per_class=int(hp.get('confusion_max_per_class', 512)))
                        loss = loss + conf_w * loss_conf
                    if torch.isnan(loss):
                        continue
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total += loss.item()
                    nb += 1
                    model.detach_memory()
                except Exception:
                    model.reset_memory()
                    continue
            scheduler.step()
            avg = total / max(nb, 1)
            if epoch % 10 == 0 or epoch == 1:
                print(f'  [P1 ep{epoch:3d}] loss={avg:.4f}', flush=True)
            if avg < best_loss:
                best_loss = avg
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= hp['pretrain_patience']:
                    print(f'  Phase1 EarlyStop ep{epoch}')
                    break
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'hp': dict(hp), 'meta': {'ds_key': ds_key, 'profile': RUN_PROFILE, 'hidden': int(hp['hidden']), 'mc_labels': True, 'binary_supcon_mix': float(hp.get('binary_supcon_mix', 0.0)), 'confusion_pairs': str(hp.get('confusion_pairs', '')), 'confusion_loss_weight': float(hp.get('confusion_loss_weight', 0.0)), 'confusion_margin': float(hp.get('confusion_margin', 0.15)), 'label_source': 'multiclass_labels_for_graph'}}, ckpt_path)
        return model

    def _class_weights_from_graphs(graphs, ds_key: str, n_cls: int, power: float) -> torch.Tensor:
        counts = np.zeros(n_cls, dtype=np.float64)
        for g in graphs:
            y = g.y.clone().long()
            if ds_key == 'cic_v3':
                y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()], dtype=torch.long)
            y = y[y >= 0].cpu().numpy()
            if len(y):
                vals, cnt = np.unique(y, return_counts=True)
                for v, c in zip(vals, cnt):
                    if 0 <= int(v) < n_cls:
                        counts[int(v)] += float(c)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (n_cls * counts)
        weights = np.power(weights.astype(np.float32), float(power))
        return torch.tensor(weights, dtype=torch.float32)

    def finetune_encoder_mc(model, train_graphs, device, hp, ds_key: str, n_cls: int, class_weight_power: float):
        epochs = int(hp.get('encoder_finetune_epochs', 0))
        if epochs <= 0:
            return model
        hidden = int(hp['hidden'])
        head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(0.1), nn.Linear(hidden, n_cls)).to(device)
        cw = _class_weights_from_graphs(train_graphs, ds_key, n_cls, class_weight_power).to(device)
        criterion = nn.CrossEntropyLoss(weight=cw)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=float(hp.get('encoder_finetune_lr', 0.0001)), weight_decay=0.0001)
        max_edges = int(hp.get('encoder_finetune_max_edges', 3000))
        print(f'  Encoder MC finetune ({epochs} ep, max_edges={max_edges})...', flush=True)
        for ep in range(1, epochs + 1):
            model.train()
            head.train()
            total = 0.0
            nb = 0
            for i in torch.randperm(len(train_graphs)):
                g = train_graphs[i.item()].to(device)
                if g.edge_index.size(1) < 2:
                    continue
                try:
                    model.reset_memory()
                    emb, _ = model(g)
                    labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
                    if valid_mask.sum() < 2:
                        continue
                    X = emb[valid_mask]
                    y = labels_g[valid_mask]
                    if X.size(0) > max_edges:
                        idx = balanced_supcon_indices(y, max_edges)
                        X, y = (X[idx], y[idx])
                    loss = criterion(head(X), y)
                    if torch.isnan(loss):
                        continue
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
                    opt.step()
                    model.detach_memory()
                    total += float(loss.item())
                    nb += 1
                except Exception:
                    model.reset_memory()
                    continue
            print(f'  [FT ep{ep:3d}] loss={total / max(nb, 1):.4f}', flush=True)
        return model

    def _valid_mc_xy_from_graph(model, g, ds_key: str, device: str):
        emb, _ = model(g)
        labels_g, valid_mask = multiclass_labels_for_graph(g, ds_key, device)
        if valid_mask.sum() < 2:
            return (None, None)
        return (emb[valid_mask], labels_g[valid_mask])

    def compute_global_prototypes(model, graphs, device, hp, ds_key: str, n_cls: int):
        max_edges = int(hp.get('prototype_max_edges', 3000))
        sums = None
        counts = torch.zeros(n_cls, device=device)
        model.eval()
        model.reset_memory()
        with torch.no_grad():
            for g in graphs:
                g = g.to(device)
                if g.edge_index.size(1) < 2:
                    continue
                X, y = _valid_mc_xy_from_graph(model, g, ds_key, device)
                if X is None:
                    continue
                if X.size(0) > max_edges:
                    idx = balanced_supcon_indices(y, max_edges)
                    X, y = (X[idx], y[idx])
                if sums is None:
                    sums = torch.zeros(n_cls, X.size(1), device=device)
                for cls in y.unique(sorted=True):
                    c = int(cls.item())
                    if 0 <= c < n_cls:
                        m = y == c
                        sums[c] += X[m].sum(0)
                        counts[c] += float(m.sum().item())
                model.detach_memory()
        if sums is None:
            return (None, None)
        present = counts > 0
        protos = torch.zeros_like(sums)
        protos[present] = sums[present] / counts[present].unsqueeze(1).clamp(min=1.0)
        protos[present] = nn.functional.normalize(protos[present], dim=1)
        return (protos.detach(), present.detach())

    def prototype_refine_encoder(model, train_graphs, device, hp, ds_key: str, n_cls: int, class_weight_power: float):
        epochs = int(hp.get('prototype_refine_epochs', 0))
        if epochs <= 0:
            return model
        pairs = parse_confusion_pairs(hp.get('confusion_pairs', ''), ds_key)
        temp = float(hp.get('prototype_temperature', 0.2))
        max_edges = int(hp.get('prototype_max_edges', 3000))
        conf_w = float(hp.get('prototype_confusion_weight', 0.2))
        conf_margin = float(hp.get('prototype_confusion_margin', 0.1))
        cw_all = _class_weights_from_graphs(train_graphs, ds_key, n_cls, class_weight_power).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(hp.get('prototype_refine_lr', 8e-05)), weight_decay=0.0001)
        print(f'  Prototype-aware refine ({epochs} ep, max_edges={max_edges})...', flush=True)
        for ep in range(1, epochs + 1):
            protos, present = compute_global_prototypes(model, train_graphs, device, hp, ds_key, n_cls)
            if protos is None or present.sum() < 2:
                print('  Prototype refine skipped: not enough class prototypes.', flush=True)
                return model
            proto_classes = present.nonzero(as_tuple=True)[0]
            class_to_col = {int(c.item()): j for j, c in enumerate(proto_classes)}
            proto_mat = protos[proto_classes].detach()
            weights = cw_all[proto_classes]
            model.train()
            total = 0.0
            nb = 0
            for i in torch.randperm(len(train_graphs)):
                g = train_graphs[i.item()].to(device)
                if g.edge_index.size(1) < 2:
                    continue
                try:
                    model.reset_memory()
                    X, y = _valid_mc_xy_from_graph(model, g, ds_key, device)
                    if X is None:
                        continue
                    keep = torch.zeros_like(y, dtype=torch.bool)
                    for cls in proto_classes:
                        keep |= y == int(cls.item())
                    if keep.sum() < 2:
                        continue
                    X, y = (X[keep], y[keep])
                    if X.size(0) > max_edges:
                        idx = balanced_supcon_indices(y, max_edges)
                        X, y = (X[idx], y[idx])
                    targets = torch.tensor([class_to_col[int(v.item())] for v in y], dtype=torch.long, device=device)
                    logits = torch.mm(nn.functional.normalize(X, dim=1), proto_mat.T) / temp
                    loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                    if conf_w > 0 and pairs:
                        conf_losses = []
                        Xn = nn.functional.normalize(X, dim=1)
                        for a, b in pairs:
                            if int(a) in class_to_col and int(b) in class_to_col:
                                ma = y == int(a)
                                mb = y == int(b)
                                if ma.any():
                                    sim_ab = Xn[ma] @ protos[int(b)].detach()
                                    conf_losses.append(torch.relu(sim_ab - conf_margin).pow(2).mean())
                                if mb.any():
                                    sim_ba = Xn[mb] @ protos[int(a)].detach()
                                    conf_losses.append(torch.relu(sim_ba - conf_margin).pow(2).mean())
                        if conf_losses:
                            loss = loss + conf_w * torch.stack(conf_losses).mean()
                    if torch.isnan(loss):
                        continue
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    model.detach_memory()
                    total += float(loss.item())
                    nb += 1
                except Exception:
                    model.reset_memory()
                    continue
            print(f'  [Proto ep{ep:3d}] loss={total / max(nb, 1):.4f}', flush=True)
        return model

    def extract_embeddings_mc(model, graphs, device, ds_key, include_flow_features: bool=False):
        embs, ys = ([], [])
        model.eval()
        model.reset_memory()
        with torch.no_grad():
            for g in graphs:
                if g.edge_index.size(1) < 2:
                    continue
                g_dev = g.to(device)
                emb, _ = model(g_dev)
                if include_flow_features:
                    emb = torch.cat([emb, g_dev.edge_attr.float()], dim=1)
                y = g.y.clone()
                if ds_key == 'cic_v3':
                    y = torch.tensor([CIC_V3_GROUPING.get(int(v), 0) for v in y.tolist()], dtype=torch.long)
                embs.append(emb.cpu())
                ys.append(y.cpu())
                model.detach_memory()
        if not embs:
            return (torch.zeros(0), torch.zeros(0, dtype=torch.long))
        return (torch.cat(embs), torch.cat(ys))

    def train_head_mc(X_tr, y_tr, X_va, y_va, n_cls, device, hp):
        in_dim = X_tr.shape[1]
        hidden_dim = max(n_cls * 8, int(in_dim * float(hp.get('head_hidden_mult', 0.5))))
        n_layers = max(1, int(hp.get('head_layers', 1)))
        dropout = float(hp.get('head_dropout', 0.2))
        layers = []
        prev_dim = in_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim), nn.Dropout(dropout)])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, n_cls))
        head = nn.Sequential(*layers).to(device)
        from sklearn.utils.class_weight import compute_class_weight
        y_np = y_tr.numpy()
        present_classes = np.unique(y_np)
        _w = np.ones(n_cls, dtype=np.float32)
        if len(present_classes) > 0:
            present_w = compute_class_weight('balanced', classes=present_classes, y=y_np)
            _w[present_classes.astype(int)] = present_w.astype(np.float32)
        _w = np.power(_w.astype(np.float32), float(hp.get('class_weight_power', 1.0)))
        cw = torch.FloatTensor(_w.astype(np.float32)).to(device)
        label_smoothing = float(hp.get('label_smoothing', 0.0))
        head_loss = str(hp.get('head_loss', 'ce')).lower()
        focal_gamma = float(hp.get('focal_gamma', 1.5))
        if head_loss not in {'ce', 'focal'}:
            raise ValueError(f"Unsupported head_loss={head_loss!r}; expected 'ce' or 'focal'.")

        def criterion(logits, targets):
            ce = nn.functional.cross_entropy(logits, targets, weight=cw, label_smoothing=label_smoothing, reduction='none' if head_loss == 'focal' else 'mean')
            if head_loss == 'ce':
                return ce
            pt = torch.exp(-ce.detach()).clamp(min=1e-06, max=1.0)
            return ((1.0 - pt) ** focal_gamma * ce).mean()
        opt = torch.optim.Adam(head.parameters(), lr=hp['head_lr'], weight_decay=0.0001)
        train_ds = torch.utils.data.TensorDataset(X_tr, y_tr)
        if bool(hp.get('balanced_head_sampler', False)):
            counts = torch.bincount(y_tr.long(), minlength=n_cls).float().clamp(min=1.0)
            sample_weights = (1.0 / counts)[y_tr.long()]
            sampler = WeightedRandomSampler(weights=sample_weights.double(), num_samples=len(sample_weights), replacement=True)
            loader = DataLoader(train_ds, batch_size=hp['batch'], sampler=sampler)
        else:
            loader = DataLoader(train_ds, batch_size=hp['batch'], shuffle=True)
        best_vf1 = 0.0
        best_sd = None
        patience_h = 0
        history = []
        for ep in range(1, hp['head_epochs'] + 1):
            head.train()
            total = 0.0
            nb = 0
            for xb, yb in loader:
                xb, yb = (xb.to(device), yb.to(device))
                loss = criterion(head(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.item())
                nb += 1
            head.eval()
            with torch.no_grad():
                vp = head(X_va.to(device)).argmax(1).cpu()
            val_macro = f1_score(y_va.numpy(), vp.numpy(), average='macro', zero_division=0)
            val_weighted = f1_score(y_va.numpy(), vp.numpy(), average='weighted', zero_division=0)
            val_metric = str(hp.get('val_metric', 'macro')).lower()
            if val_metric == 'macro_weighted':
                val_score = 0.7 * val_macro + 0.3 * val_weighted
            elif val_metric == 'weighted':
                val_score = val_weighted
            else:
                val_score = val_macro
            history.append({'epoch': ep, 'loss': total / max(nb, 1), 'val_macro_f1': float(val_macro), 'val_weighted_f1': float(val_weighted), 'val_score': float(val_score)})
            if val_score > best_vf1:
                best_vf1 = val_score
                best_sd = deepcopy(head.state_dict())
                patience_h = 0
            else:
                patience_h += 1
            if patience_h >= hp['head_patience']:
                print(f'  Head EarlyStop ep={ep}  best_score={best_vf1:.4f}')
                break
        if best_sd:
            head.load_state_dict(best_sd)
        return (head, best_vf1, history)

    def _map_attack_labels(y: torch.Tensor, attack_classes: list[int]) -> torch.Tensor:
        out = torch.empty_like(y, dtype=torch.long)
        for j, cls in enumerate(attack_classes):
            out[y == int(cls)] = int(j)
        return out

    def train_hierarchical_head_mc(X_tr, y_tr, X_va, y_va, n_cls, benign_cls, device, hp):
        attack_classes = [c for c in range(n_cls) if c != int(benign_cls)]
        yb_tr = (y_tr != int(benign_cls)).long()
        yb_va = (y_va != int(benign_cls)).long()
        print('  Head mode: hierarchical binary->attack', flush=True)
        bin_head, bin_score, bin_hist = train_head_mc(X_tr, yb_tr, X_va, yb_va, 2, device, hp)
        tr_att = y_tr != int(benign_cls)
        va_att = y_va != int(benign_cls)
        if tr_att.sum() == 0 or va_att.sum() == 0:
            raise RuntimeError('Hierarchical MC head needs attack samples in train and validation.')
        ya_tr = _map_attack_labels(y_tr[tr_att], attack_classes)
        ya_va = _map_attack_labels(y_va[va_att], attack_classes)
        att_head, att_score, att_hist = train_head_mc(X_tr[tr_att], ya_tr, X_va[va_att], ya_va, len(attack_classes), device, hp)
        history = []
        for h in bin_hist:
            hh = dict(h)
            hh['stage'] = 'binary'
            history.append(hh)
        for h in att_hist:
            hh = dict(h)
            hh['stage'] = 'attack'
            history.append(hh)
        return ({'binary': bin_head, 'attack': att_head, 'attack_classes': attack_classes}, float((bin_score + att_score) / 2.0), history)

    def predict_hierarchical_head(bundle, X, n_cls, benign_cls, device):
        with torch.no_grad():
            bin_logits = bundle['binary'](X.to(device)).cpu()
            att_logits = bundle['attack'](X.to(device)).cpu()
        bin_prob = torch.softmax(bin_logits, dim=1)
        att_prob = torch.softmax(att_logits, dim=1)
        proba = torch.zeros((X.shape[0], n_cls), dtype=torch.float32)
        proba[:, int(benign_cls)] = bin_prob[:, 0]
        for j, cls in enumerate(bundle['attack_classes']):
            proba[:, int(cls)] = bin_prob[:, 1] * att_prob[:, j]
        logits = torch.log(proba.clamp(min=1e-12))
        pred = proba.argmax(1).numpy()
        return (logits, proba.numpy(), pred)

    def _mc_selection_score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
        metric = str(metric).lower()
        macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        if metric == 'weighted':
            return float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
        if metric == 'macro_weighted':
            weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            return float(0.7 * macro + 0.3 * weighted)
        return float(macro)

    def fit_validation_logit_bias(logits: torch.Tensor, labels: torch.Tensor, n_cls: int, hp: dict):
        if not bool(hp.get('calibrate_bias', False)):
            return (torch.zeros(n_cls, dtype=logits.dtype), 0.0)
        y_np = labels.cpu().numpy()
        z = logits.detach().cpu()
        bias = torch.zeros(n_cls, dtype=z.dtype)
        metric = hp.get('calib_metric', 'macro_weighted')
        best = _mc_selection_score(y_np, (z + bias).argmax(1).numpy(), metric)
        step0 = float(hp.get('calib_step', 0.5))
        rounds = int(hp.get('calib_rounds', 4))
        for r in range(max(1, rounds)):
            step = step0 / 2 ** r
            improved = True
            while improved:
                improved = False
                for c in range(n_cls):
                    for delta in (step, -step):
                        cand = bias.clone()
                        cand[c] += float(delta)
                        score = _mc_selection_score(y_np, (z + cand).argmax(1).numpy(), metric)
                        if score > best + 1e-06:
                            bias, best, improved = (cand, score, True)
        print(f'  Validation logit calibration: score={best:.4f} bias={bias.numpy().round(3).tolist()}')
        return (bias, best)

    def run_one(ds_key: str, nice_name: str, seed: int, device: str, train_graphs, val_graphs, test_graphs):
        print(f"\n{'=' * 60}")
        print(f'  SupCon MC — {nice_name}  (seed={seed})')
        print(f"{'=' * 60}")
        set_seed(seed)
        n_cls = N_CLASSES_MC[ds_key]
        ben_cls = BENIGN_ATK.get(ds_key, 0) if ds_key != 'cic_v3' else 0
        hidden = P1_HP['hidden']
        edge_dim = train_graphs[0].edge_attr.shape[1]
        model_ablation = 'full' if ABLATION == 'no_hnm' else ABLATION
        model = OursModel(msg_dim=edge_dim, hidden=hidden, mode='ssl', ablation=model_ablation).to(device)
        grp = 'v3' if 'v3' in ds_key else 'v2'
        ds_short = ds_key.replace('_v2', '').replace('_v3', '')
        if ABLATION == 'full' and OUT_METHOD in {'our_supcon_mc', 'our_supcon_mc_strong'}:
            ckpt_root = CKPT_DIR_MC / RUN_PROFILE / ds_key
        else:
            ckpt_root = CKPT_DIR_MC / RUN_PROFILE / OUT_METHOD / ds_key
        ckpt_mc = ckpt_root / f'seed{seed}_h{hidden}_mc_labels.pt'
        model = pretrain_supcon(model, train_graphs, device, P1_HP, ckpt_mc, ds_key)
        model = finetune_encoder_mc(model, train_graphs, device, P1_HP, ds_key, n_cls, float(P2_HP.get('class_weight_power', 0.5)))
        model = prototype_refine_encoder(model, train_graphs, device, P1_HP, ds_key, n_cls, float(P2_HP.get('class_weight_power', 0.5)))
        print('  Extraction embeddings MC...')
        use_flow_features = bool(P2_HP.get('head_use_flow_features', False))
        if use_flow_features:
            print('  Head input: [ST-HyMGNN embedding || flow features]', flush=True)
        X_tr, y_tr_full = extract_embeddings_mc(model, train_graphs, device, ds_key, use_flow_features)
        X_va, y_va_full = extract_embeddings_mc(model, val_graphs, device, ds_key, use_flow_features)
        X_te, y_te_full = extract_embeddings_mc(model, test_graphs, device, ds_key, use_flow_features)
        tr_m = y_tr_full >= 0
        X_tr, y_tr = (X_tr[tr_m], y_tr_full[tr_m])
        va_m = y_va_full >= 0
        X_va, y_va = (X_va[va_m], y_va_full[va_m])
        te_m = y_te_full >= 0
        X_te, y_te = (X_te[te_m], y_te_full[te_m])
        print(f'  Train={X_tr.shape}  Val={X_va.shape}  Test={X_te.shape}  n_cls={n_cls}')
        if str(P2_HP.get('head_mode', 'flat')).lower() == 'hierarchical':
            head, best_vf1, head_history = train_hierarchical_head_mc(X_tr, y_tr, X_va, y_va, n_cls, ben_cls, device, P2_HP)
            calib_score = 0.0
            calib_bias = torch.zeros(n_cls)
            te_logits, te_proba, te_pred = predict_hierarchical_head(head, X_te, n_cls, ben_cls, device)
        else:
            head, best_vf1, head_history = train_head_mc(X_tr, y_tr, X_va, y_va, n_cls, device, P2_HP)
            head.eval()
            with torch.no_grad():
                va_logits = head(X_va.to(device)).cpu()
                calib_bias, calib_score = fit_validation_logit_bias(va_logits, y_va, n_cls, P2_HP)
                te_logits = head(X_te.to(device)).cpu() + calib_bias
                te_proba = torch.softmax(te_logits, dim=1).numpy()
                te_pred = te_logits.argmax(1).numpy()
        y_np = y_te.numpy()
        metrics = compute_mc_metrics_full(y_np, te_pred, te_proba, benign_cls=ben_cls)
        metrics.update({'dataset': nice_name, 'seed': seed, 'model': OUT_METHOD, 'ablation': ABLATION, 'n_classes': n_cls, 'benign_cls': ben_cls, 'best_val_macro_f1': float(best_vf1), 'calib_val_score': float(calib_score), 'calibration_bias': calib_bias.numpy().astype(float).tolist(), 'profile': RUN_PROFILE, 'hp': {**P1_HP, **P2_HP}})
        print(f"\n  {nice_name} seed={seed}: MacroF1={metrics.get('macro_f1', 0):.4f}")
        out_dir = RESULTS_DIR / grp / ds_short / OUT_METHOD / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method=OUT_METHOD, dataset=nice_name, y_pred=te_pred, y_true=y_np, y_score=te_proba, embeddings=X_te.numpy(), logits=te_logits.numpy(), metrics_dict=metrics, extra_meta={'n_classes': n_cls, 'benign_cls': ben_cls}, history=head_history, class_names=None, benign_cls=ben_cls)
        if isinstance(head, dict):
            ck_head = {'binary': head['binary'].state_dict(), 'attack': head['attack'].state_dict(), 'attack_classes': head['attack_classes']}
        else:
            ck_head = head.state_dict()
        torch.save({'head': ck_head, 'seed': seed, 'head_mode': P2_HP.get('head_mode', 'flat')}, str(out_dir / 'checkpoint.pt'))
        return metrics

    def main():
        nonlocal RUN_PROFILE, OUT_METHOD, FORCE_PRETRAIN, ABLATION
        pa = argparse.ArgumentParser()
        pa.add_argument('--datasets', nargs='+', default=_settings['cli']['--datasets'], choices=list(REGISTRY))
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', default=_settings['cli']['--device'])
        pa.add_argument('--data-root', default=_settings['cli']['--data-root'])
        pa.add_argument('--profile', choices=sorted(PROFILE_PRESETS), default=_settings['cli']['--profile'], help='Capacity preset. strong_mc uses a wider encoder and deeper MC head.')
        pa.add_argument('--out-method', default=_settings['cli']['--out-method'], help='Results subfolder/model name. Defaults to our_supcon_mc or our_supcon_mc_strong.')
        pa.add_argument('--ablation', choices=ABLATION_CHOICES, default=_settings['cli']['--ablation'])
        pa.add_argument('--force-pretrain', action='store_true', help='Ignore existing SupCon phase-1 checkpoints and retrain them.')
        pa.add_argument('--hidden', type=int, default=_settings['cli']['--hidden'])
        pa.add_argument('--pretrain-epochs', type=int, default=_settings['cli']['--pretrain-epochs'])
        pa.add_argument('--pretrain-patience', type=int, default=_settings['cli']['--pretrain-patience'])
        pa.add_argument('--max-supcon-n', type=int, default=_settings['cli']['--max-supcon-n'])
        pa.add_argument('--hard-neg-topk', type=int, default=_settings['cli']['--hard-neg-topk'])
        pa.add_argument('--temperature', type=float, default=_settings['cli']['--temperature'])
        pa.add_argument('--binary-supcon-mix', type=float, default=_settings['cli']['--binary-supcon-mix'], help='Mix MC SupCon with binary Benign/Attack SupCon during phase 1.')
        pa.add_argument('--confusion-pairs', default=_settings['cli']['--confusion-pairs'], help="Confused class pairs for SupCon margin loss, e.g. '2-3,4-9' or 'auto'.")
        pa.add_argument('--confusion-loss-weight', type=float, default=_settings['cli']['--confusion-loss-weight'], help='Weight of confusion-aware pair margin loss during SupCon.')
        pa.add_argument('--confusion-margin', type=float, default=_settings['cli']['--confusion-margin'], help='Max allowed cosine similarity for configured confused class pairs.')
        pa.add_argument('--confusion-max-per-class', type=int, default=_settings['cli']['--confusion-max-per-class'], help='Max samples per class used by confusion-aware pair loss.')
        pa.add_argument('--encoder-finetune-epochs', type=int, default=_settings['cli']['--encoder-finetune-epochs'], help='Supervised MC fine-tuning epochs for the encoder after SupCon.')
        pa.add_argument('--encoder-finetune-lr', type=float, default=_settings['cli']['--encoder-finetune-lr'], help='Learning rate for supervised MC encoder fine-tuning.')
        pa.add_argument('--encoder-finetune-max-edges', type=int, default=_settings['cli']['--encoder-finetune-max-edges'], help='Max balanced edges per snapshot during supervised encoder fine-tuning.')
        pa.add_argument('--prototype-refine-epochs', type=int, default=_settings['cli']['--prototype-refine-epochs'], help='Prototype-aware encoder refinement epochs after SupCon.')
        pa.add_argument('--prototype-refine-lr', type=float, default=_settings['cli']['--prototype-refine-lr'], help='Learning rate for prototype-aware encoder refinement.')
        pa.add_argument('--prototype-temperature', type=float, default=_settings['cli']['--prototype-temperature'], help='Temperature for prototype classification logits.')
        pa.add_argument('--prototype-max-edges', type=int, default=_settings['cli']['--prototype-max-edges'], help='Max balanced edges per snapshot for prototype computation/refinement.')
        pa.add_argument('--prototype-confusion-weight', type=float, default=_settings['cli']['--prototype-confusion-weight'], help='Weight for pushing embeddings away from confused-class prototypes.')
        pa.add_argument('--prototype-confusion-margin', type=float, default=_settings['cli']['--prototype-confusion-margin'], help='Cosine margin for confused-class prototype repulsion.')
        pa.add_argument('--head-epochs', type=int, default=_settings['cli']['--head-epochs'])
        pa.add_argument('--head-patience', type=int, default=_settings['cli']['--head-patience'])
        pa.add_argument('--head-lr', type=float, default=_settings['cli']['--head-lr'])
        pa.add_argument('--head-layers', type=int, default=_settings['cli']['--head-layers'])
        pa.add_argument('--head-hidden-mult', type=float, default=_settings['cli']['--head-hidden-mult'])
        pa.add_argument('--head-dropout', type=float, default=_settings['cli']['--head-dropout'])
        pa.add_argument('--head-mode', choices=['flat', 'hierarchical'], default=_settings['cli']['--head-mode'], help='MC inference head: flat softmax or hierarchical Benign/Attack -> attack class.')
        pa.add_argument('--head-use-flow-features', action='store_true', help='Use [learned embedding || normalized flow features] as MC head input.')
        pa.add_argument('--label-smoothing', type=float, default=_settings['cli']['--label-smoothing'])
        pa.add_argument('--head-loss', choices=['ce', 'focal'], default=_settings['cli']['--head-loss'], help='MC head loss. Default CE preserves the existing protocol.')
        pa.add_argument('--focal-gamma', type=float, default=_settings['cli']['--focal-gamma'], help='Focal-loss gamma when --head-loss focal is used.')
        pa.add_argument('--val-metric', choices=['macro', 'macro_weighted', 'weighted'], default=_settings['cli']['--val-metric'], help='Validation score used for early stopping/head selection.')
        pa.add_argument('--calibrate-bias', action='store_true', help='Learn a per-class logit bias on validation before test inference.')
        pa.add_argument('--calib-metric', choices=['macro', 'macro_weighted', 'weighted'], default=_settings['cli']['--calib-metric'], help='Validation metric optimized by --calibrate-bias.')
        pa.add_argument('--calib-step', type=float, default=_settings['cli']['--calib-step'], help='Initial coordinate-search step for validation logit calibration.')
        pa.add_argument('--calib-rounds', type=int, default=_settings['cli']['--calib-rounds'], help='Number of step-halving rounds for validation logit calibration.')
        pa.add_argument('--balanced-head-sampler', action='store_true', help='Use a class-balanced sampler for MC head mini-batches.')
        pa.add_argument('--class-weight-power', type=float, default=_settings['cli']['--class-weight-power'], help='Power applied to balanced class weights in the MC head; 0.5=sqrt-balanced.')
        pa.add_argument('--max-train-graphs', type=int, default=_settings['cli']['--max-train-graphs'], help='Local smoke only: randomly cap train snapshots; default uses all graphs.')
        pa.add_argument('--max-val-graphs', type=int, default=_settings['cli']['--max-val-graphs'], help='Local smoke only: randomly cap val snapshots; default uses all graphs.')
        pa.add_argument('--max-test-graphs', type=int, default=_settings['cli']['--max-test-graphs'], help='Local smoke only: randomly cap test snapshots; default uses all graphs.')
        args = pa.parse_args()
        RUN_PROFILE = args.profile
        FORCE_PRETRAIN = bool(args.force_pretrain)
        preset = PROFILE_PRESETS[args.profile]
        P1_HP.update(preset.get('p1', {}))
        P2_HP.update(preset.get('p2', {}))
        override_map = [('hidden', P1_HP, 'hidden'), ('pretrain_epochs', P1_HP, 'pretrain_epochs'), ('pretrain_patience', P1_HP, 'pretrain_patience'), ('max_supcon_n', P1_HP, 'max_supcon_n'), ('hard_neg_topk', P1_HP, 'hard_neg_topk'), ('temperature', P1_HP, 'temperature'), ('binary_supcon_mix', P1_HP, 'binary_supcon_mix'), ('confusion_pairs', P1_HP, 'confusion_pairs'), ('confusion_loss_weight', P1_HP, 'confusion_loss_weight'), ('confusion_margin', P1_HP, 'confusion_margin'), ('confusion_max_per_class', P1_HP, 'confusion_max_per_class'), ('encoder_finetune_epochs', P1_HP, 'encoder_finetune_epochs'), ('encoder_finetune_lr', P1_HP, 'encoder_finetune_lr'), ('encoder_finetune_max_edges', P1_HP, 'encoder_finetune_max_edges'), ('prototype_refine_epochs', P1_HP, 'prototype_refine_epochs'), ('prototype_refine_lr', P1_HP, 'prototype_refine_lr'), ('prototype_temperature', P1_HP, 'prototype_temperature'), ('prototype_max_edges', P1_HP, 'prototype_max_edges'), ('prototype_confusion_weight', P1_HP, 'prototype_confusion_weight'), ('prototype_confusion_margin', P1_HP, 'prototype_confusion_margin'), ('head_epochs', P2_HP, 'head_epochs'), ('head_patience', P2_HP, 'head_patience'), ('head_lr', P2_HP, 'head_lr'), ('head_layers', P2_HP, 'head_layers'), ('head_hidden_mult', P2_HP, 'head_hidden_mult'), ('head_dropout', P2_HP, 'head_dropout'), ('head_mode', P2_HP, 'head_mode'), ('label_smoothing', P2_HP, 'label_smoothing'), ('head_loss', P2_HP, 'head_loss'), ('focal_gamma', P2_HP, 'focal_gamma'), ('val_metric', P2_HP, 'val_metric'), ('calib_metric', P2_HP, 'calib_metric'), ('calib_step', P2_HP, 'calib_step'), ('calib_rounds', P2_HP, 'calib_rounds')]
        for arg_name, hp, hp_key in override_map:
            value = getattr(args, arg_name)
            if value is not None:
                hp[hp_key] = value
        P2_HP['calibrate_bias'] = bool(args.calibrate_bias)
        P2_HP['balanced_head_sampler'] = bool(args.balanced_head_sampler)
        P2_HP['head_use_flow_features'] = bool(args.head_use_flow_features)
        if args.class_weight_power is not None:
            P2_HP['class_weight_power'] = float(args.class_weight_power)
        OUT_METHOD = args.out_method or ('our_supcon_mc_strong' if args.profile == 'strong_mc' else 'our_supcon_mc')
        ABLATION = args.ablation
        if ABLATION == 'no_hnm':
            P1_HP['hard_neg_topk'] = 0
        print(f'[profile] {RUN_PROFILE} -> {OUT_METHOD}')
        print(f'[ablation] {ABLATION}')
        print(f'[P1] {P1_HP}')
        print(f'[P2] {P2_HP}')
        if args.data_root:
            override_registry_root(args.data_root)
            _dr = Path(args.data_root)
            ADDITIONAL_V2['bot_v2']['our_graphs'] = _dr / 'v2' / 'BoT_IoT' / 'graphs_v2_701515'
            ADDITIONAL_V2['ton_v2']['our_graphs'] = _dr / 'v2' / 'ToN_IoT' / 'graphs_v2_701515'
            ADDITIONAL_V2['unsw_v2']['our_graphs'] = _dr / 'v2' / 'UNSW' / 'graphs_v2_701515'
            V3_DATASETS['bot_v3']['our_graphs'] = _dr / 'v3' / 'NF_BoT_IoT' / 'graphs_v3_unified'
            V3_DATASETS['cic_v3']['our_graphs'] = _dr / 'v3' / 'NF_CICIDS2018' / 'graphs_v3_unified'
            V3_DATASETS['ton_v3']['our_graphs'] = _dr / 'v3' / 'NF_ToN_IoT' / 'graphs_v3_unified'
            V3_DATASETS['unsw_v3']['our_graphs'] = _dr / 'v3' / 'NF_UNSW' / 'graphs_v3_unified'
            print(f'[data-root] {args.data_root}')
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[device] {device}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        had_errors = False
        for ds_key in args.datasets:
            nice_name = REGISTRY[ds_key][0]
            graph_dir = Path(_ALL_DS[ds_key]['our_graphs'])
            print(f"\n{'#' * 65}\n  {nice_name} [SupCon MC]\n{'#' * 65}")
            print(f'  Chargement depuis {graph_dir} ...', flush=True)
            try:
                tr_g = load_snapshots(graph_dir, 'train')
                va_g = load_snapshots(graph_dir, 'val')
                te_g = load_snapshots(graph_dir, 'test')
                tr_g = limit_graphs_for_smoke(tr_g, args.max_train_graphs, 1000 + len(ds_key), 'train')
                va_g = limit_graphs_for_smoke(va_g, args.max_val_graphs, 2000 + len(ds_key), 'val')
                te_g = limit_graphs_for_smoke(te_g, args.max_test_graphs, 3000 + len(ds_key), 'test')
                print(f'  Train={len(tr_g)} Val={len(va_g)} Test={len(te_g)}')
            except Exception as e:
                print(f'  SKIP {ds_key}: {e}')
                had_errors = True
                continue
            for seed in args.seeds:
                try:
                    run_one(ds_key, nice_name, seed, device, tr_g, va_g, te_g)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {ds_key} seed={seed}: {e}')
                    had_errors = True
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if had_errors:
            raise SystemExit('SupCon MC finished with at least one failed dataset/seed; see the log above.')
    return main

def _cse_multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, os, sys, time, random
    from pathlib import Path
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight
    DIDS_VS_OURS = RELEASE_ROOT / 'src'
    sys.path.insert(0, str(DIDS_VS_OURS))
    from torch_geometric.data import Data as PyGData

    def temporal_to_pyg(src, dst, msg, time=None, y=None, device='cuda') -> PyGData:
        all_nodes = torch.cat([src, dst])
        unique_nodes = torch.unique(all_nodes)
        n_nodes = len(unique_nodes)
        max_id = int(unique_nodes.max().item()) + 1
        remap = torch.zeros(max_id, dtype=torch.long)
        remap[unique_nodes] = torch.arange(n_nodes)
        src_l = remap[src]
        dst_l = remap[dst]
        edge_index = torch.stack([src_l, dst_l], dim=0).to(device)
        edge_attr = msg.to(device)
        g = PyGData(edge_index=edge_index, edge_attr=edge_attr, num_nodes=n_nodes)
        g.orig_nodes = unique_nodes.to(device)
        if time is not None:
            g.time = time.to(device)
        if y is not None:
            g.y = y.to(device)
        else:
            g.y = torch.ones(edge_index.size(1), dtype=torch.long, device=device)
        return g

    def split_data(data_all, test_ratio=0.15, val_ratio=0.15):
        n = data_all.num_events
        i_test = int(n * (1 - test_ratio))
        i_val = int(n * (1 - test_ratio - val_ratio))
        train = data_all[:i_val]
        val = data_all[i_val:i_test]
        test = data_all[i_test:]
        return (train, val, test)

    @torch.no_grad()
    def extract_embeddings(model, data, device, batch_size=512, label_field='attack'):
        model.eval()
        model.reset_memory()
        loader = TemporalDataLoader(data, batch_size=batch_size)
        all_emb, all_labels = ([], [])
        for batch in loader:
            g = temporal_to_pyg(batch.src, batch.dst, batch.msg, time=batch.t, device=device)
            if g.edge_index.size(1) == 0:
                continue
            emb, _ = model(g)
            all_emb.append(emb.cpu())
            lbl = getattr(batch, label_field, batch.attack)
            all_labels.append(lbl.cpu())
            model.detach_memory()
        if not all_emb:
            return (np.zeros((0, model.hidden)), np.zeros(0, dtype=int))
        return (torch.cat(all_emb).numpy(), torch.cat(all_labels).numpy())
    from our_model.cse_model import OursModel, SupConHNM, augment_edge_attr
    from torch_geometric.loader import TemporalDataLoader
    SCRIPT_DIR = RELEASE_ROOT
    sys.path.insert(0, str(SCRIPT_DIR))
    from eval_utils import compute_mc_metrics_full, save_all_artifacts
    DATA_PT = Path(str(Path(os.environ.get('CSE_DATA_PATH', str(RELEASE_ROOT / 'data' / 'dids_td' / 'NF-CSE-CIC-IDS2018-v2_grouped7.pt')))))
    RESULTS_DIR = SCRIPT_DIR / 'results' / 'v2' / 'cse' / 'our_supcon_mc_strong'
    CKPT_DIR = SCRIPT_DIR / 'checkpoints_supcon_mc_strong'
    NUM_CLASSES = _copy_settings(_settings['values']['NUM_CLASSES'])
    BENIGN_CLS = _copy_settings(_settings['values']['BENIGN_CLS'])
    CLASS_NAMES = _copy_settings(_settings['values']['CLASS_NAMES'])
    SSL_EPOCHS = _copy_settings(_settings['values']['SSL_EPOCHS'])
    HIDDEN = _copy_settings(_settings['values']['HIDDEN'])
    BATCH = _copy_settings(_settings['values']['BATCH'])
    HNM_TOPK = _copy_settings(_settings['values']['HNM_TOPK'])
    HEAD_EPOCHS = _copy_settings(_settings['values']['HEAD_EPOCHS'])
    HEAD_PATIENCE = _copy_settings(_settings['values']['HEAD_PATIENCE'])
    HEAD_LR = _copy_settings(_settings['values']['HEAD_LR'])
    HEAD_BATCH = _copy_settings(_settings['values']['HEAD_BATCH'])
    HEAD_DROPOUT = _copy_settings(_settings['values']['HEAD_DROPOUT'])
    HEAD_HIDDEN = _copy_settings(_settings['values']['HEAD_HIDDEN'])

    def set_seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    class SupConHNMSafe(SupConHNM):

        def forward(self, z1, z2, labels):
            N = z1.size(0)
            if N == 0:
                return z1.new_tensor(0.0)
            z = torch.cat([z1, z2], dim=0)
            lab = torch.cat([labels, labels], dim=0)
            sim = torch.mm(z, z.T) / self.temp
            dev = z.device
            self_mask = torch.eye(2 * N, dtype=torch.bool, device=dev)
            sim.masked_fill_(self_mask, float('-inf'))
            pos_mask = (lab.unsqueeze(0) == lab.unsqueeze(1)) & ~self_mask
            if self.topk > 0 and 2 * N > self.topk + 1:
                with torch.no_grad():
                    neg = sim.clone()
                    neg.masked_fill_(pos_mask, float('-inf'))
                    k = min(self.topk, 2 * N - 1)
                    topk_idx = neg.topk(k, dim=1).indices
                keep = pos_mask.clone()
                keep.scatter_(1, topk_idx, True)
                sim = sim.masked_fill(~keep & ~self_mask, float('-inf'))
            sim_safe = sim.masked_fill(torch.isinf(sim) & (sim < 0), -1000000000.0)
            log_prob = sim_safe - torch.logsumexp(sim_safe, dim=1, keepdim=True)
            pos_count = pos_mask.sum(1)
            valid = pos_count > 0
            if valid.sum() == 0:
                return z.new_tensor(0.0)
            mlpp = (pos_mask * log_prob).sum(1)[valid] / pos_count[valid]
            result = -mlpp.mean()
            if torch.isnan(result):
                return z.new_tensor(0.0)
            return result

    def ssl_pretrain_nan_safe(model, train_data, device, ssl_epochs, batch_size, hard_neg_topk, lr=0.0003, verbose=True, label_field='attack'):
        criterion = SupConHNMSafe(temperature=0.1, hard_neg_topk=hard_neg_topk)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ssl_epochs, eta_min=1e-05)
        loader = TemporalDataLoader(train_data, batch_size=batch_size, shuffle=False)
        model.train()
        model.reset_memory()
        nan_batches = 0
        for epoch in range(1, ssl_epochs + 1):
            total_loss = 0
            n_batches = 0
            for batch in loader:
                if batch.num_events < 4:
                    continue
                opt.zero_grad()
                g1 = temporal_to_pyg(batch.src, batch.dst, augment_edge_attr(batch.msg, 0.2), time=batch.t, device=device)
                g2 = temporal_to_pyg(batch.src, batch.dst, augment_edge_attr(batch.msg, 0.2), time=batch.t, device=device)
                if g1.edge_index.size(1) == 0:
                    continue
                z1, proj1 = model(g1)
                z2, proj2 = model(g2)
                if z1.size(0) == 0:
                    continue
                p1 = proj1 if proj1 is not None else z1
                p2 = proj2 if proj2 is not None else z2
                lbl = getattr(batch, label_field).long().to(device)
                loss = criterion(p1, p2, lbl)
                if torch.isnan(loss) or torch.isinf(loss):
                    model.detach_memory()
                    nan_batches += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                model.detach_memory()
                total_loss += loss.item()
                n_batches += 1
            scheduler.step()
            if verbose and epoch % 50 == 0:
                avg = total_loss / max(n_batches, 1)
                print(f'    SSL Epoch {epoch:>4}/{ssl_epochs}  loss={avg:.4f}  (nan_skip={nan_batches})', flush=True)
        return model

    class MLPHead(nn.Module):

        def __init__(self, in_dim, hidden, n_cls, dropout):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden), nn.Linear(hidden, n_cls))

        def forward(self, x):
            return self.net(x)

    def train_mlp_head(X_tr, y_tr, X_va, y_va, device):
        X_tr = torch.tensor(X_tr, dtype=torch.float32)
        y_tr = torch.tensor(y_tr, dtype=torch.long)
        X_va = torch.tensor(X_va, dtype=torch.float32)
        y_va = torch.tensor(y_va, dtype=torch.long)
        cw = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=y_tr.numpy())
        cw = np.clip(cw / cw.min(), 1.0, 10.0).astype(np.float32)
        cw_t = torch.tensor(cw).to(device)
        head = MLPHead(X_tr.shape[1], HEAD_HIDDEN, NUM_CLASSES, HEAD_DROPOUT).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=0.0001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HEAD_EPOCHS, eta_min=1e-05)
        crit = nn.CrossEntropyLoss(weight=cw_t)
        best_val_f1 = -1.0
        best_state = None
        patience_cnt = 0
        n = len(X_tr)
        print(f'  Phase 2 MLP head ({HEAD_EPOCHS} ep, patience={HEAD_PATIENCE})...')
        for epoch in range(1, HEAD_EPOCHS + 1):
            head.train()
            perm = torch.randperm(n)
            losses = []
            for i in range(0, n, HEAD_BATCH):
                idx = perm[i:i + HEAD_BATCH]
                xb = X_tr[idx].to(device)
                yb = y_tr[idx].to(device)
                logits = head(xb)
                loss = crit(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            sched.step()
            head.eval()
            with torch.no_grad():
                all_preds = []
                for i in range(0, len(X_va), HEAD_BATCH):
                    xb = X_va[i:i + HEAD_BATCH].to(device)
                    all_preds.append(head(xb).argmax(1).cpu())
                y_pred_va = torch.cat(all_preds).numpy()
            from sklearn.metrics import f1_score
            val_f1 = f1_score(y_va.numpy(), y_pred_va, average='macro', zero_division=0)
            if epoch % 20 == 0 or epoch == 1:
                print(f'    ep {epoch:3d}  loss={np.mean(losses):.4f}  val_macro={val_f1:.4f}', flush=True)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in head.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= HEAD_PATIENCE:
                    print(f'    Early stop ep={epoch}  best_val_macro={best_val_f1:.4f}', flush=True)
                    break
        head.load_state_dict(best_state)
        print(f'  Best val macro-F1 = {best_val_f1:.4f}', flush=True)
        return head

    def predict_mlp(head, X_te, device):
        head.eval()
        X_t = torch.tensor(X_te, dtype=torch.float32)
        all_logits = []
        with torch.no_grad():
            for i in range(0, len(X_t), HEAD_BATCH):
                xb = X_t[i:i + HEAD_BATCH].to(device)
                all_logits.append(head(xb).cpu())
        logits = torch.cat(all_logits)
        y_pred = logits.argmax(1).numpy()
        y_score = torch.softmax(logits, dim=1).numpy()
        return (y_pred, y_score)

    def run_one(seed, device, data):
        print(f"\n{'=' * 65}")
        print(f'  SupCon MC Strong — NF-CSE-CIC-IDS2018-v2  (seed={seed})')
        print(f'  device={device}  hidden={HIDDEN}  ssl_ep={SSL_EPOCHS}  hnm_topk={HNM_TOPK}')
        print(f"{'=' * 65}")
        set_seed(seed)
        train, val, test = split_data(data)
        msg_dim = int(data.msg.shape[1])
        model = OursModel(msg_dim=msg_dim, hidden=HIDDEN, mode='ssl').to(device)
        ckpt_path = CKPT_DIR / f'supcon_mc_strong_cse_seed{seed}.pt'
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, weights_only=False, map_location=device)
            if ck.get('hidden') == HIDDEN and ck.get('ssl_epochs') == SSL_EPOCHS and (ck.get('hnm_topk') == HNM_TOPK):
                model.load_state_dict(ck['model'])
                print(f'  Phase 1 checkpoint charge ({ckpt_path.name})')
            else:
                print(f'  Phase 1 checkpoint incompatible → retrain')
                ckpt_path.unlink()
        if not ckpt_path.exists():
            print(f'  Phase 1 SupCon ({SSL_EPOCHS} ep, HNM topk={HNM_TOPK})...')
            t0 = time.time()
            model = ssl_pretrain_nan_safe(model, train, device, SSL_EPOCHS, BATCH, HNM_TOPK, verbose=True, label_field='attack')
            print(f'  Phase 1 termine en {time.time() - t0:.0f}s')
            torch.save({'model': model.state_dict(), 'seed': seed, 'hidden': HIDDEN, 'ssl_epochs': SSL_EPOCHS, 'hnm_topk': HNM_TOPK}, ckpt_path)
            print(f'  Checkpoint → {ckpt_path}')
        print('  Extraction embeddings...')
        X_tr, y_tr = extract_embeddings(model, train, device, BATCH, 'attack')
        X_va, y_va = extract_embeddings(model, val, device, BATCH, 'attack')
        X_te, y_te = extract_embeddings(model, test, device, BATCH, 'attack')
        print(f'  train={X_tr.shape}  val={X_va.shape}  test={X_te.shape}')
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)
        head = train_mlp_head(X_tr_s, y_tr, X_va_s, y_va, device)
        y_pred, y_score = predict_mlp(head, X_te_s, device)
        metrics = compute_mc_metrics_full(y_te, y_pred, y_score, benign_cls=BENIGN_CLS, class_names=CLASS_NAMES)
        print(f'\n  Resultats seed={seed} :')
        print(f"    Macro-F1   = {metrics['macro_f1']:.4f}")
        print(f"    Weighted-F1= {metrics['weighted_f1']:.4f}")
        print(f"    Bal.Acc.   = {metrics['bal_acc']:.4f}")
        print(f"    MCC        = {metrics['mcc']:.4f}")
        print(f"    AUPRC      = {metrics.get('auprc_macro', float('nan')):.4f}")
        print(f"    FAR        = {metrics['far']:.4f}  G-mean={metrics['gmean']:.4f}", flush=True)
        out_dir = RESULTS_DIR / f'seed{seed}'
        save_all_artifacts(out_dir=out_dir, seed=seed, method='our_supcon_mc_strong', dataset='NF-CSE-CIC-IDS2018-v2', y_pred=y_pred, y_true=y_te, y_score=y_score, embeddings=X_te, logits=None, metrics_dict=metrics, extra_meta={'num_classes': NUM_CLASSES, 'class_names': CLASS_NAMES, 'hidden': HIDDEN, 'ssl_epochs': SSL_EPOCHS, 'hnm_topk': HNM_TOPK, 'head_epochs': HEAD_EPOCHS, 'head_lr': HEAD_LR, 'head_hidden': HEAD_HIDDEN}, history=None, class_names=CLASS_NAMES, benign_cls=BENIGN_CLS)
        return metrics

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--seeds', nargs='+', type=int, default=_settings['cli']['--seeds'])
        pa.add_argument('--device', type=str, default=_settings['cli']['--device'])
        pa.add_argument('--data-path', type=str, default=_settings['cli']['--data-path'])
        args = pa.parse_args()
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if args.data_path:
            nonlocal DATA_PT
            DATA_PT = Path(args.data_path)
        print(f'[device] {device}', flush=True)
        print('Chargement NF-CSE-CIC-IDS2018-v2_grouped7.pt ...')
        data = torch.load(str(DATA_PT), weights_only=False, map_location='cpu')
        print(f'  {data.num_events} events  msg_dim={data.msg.shape[1]}')
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary = {}
        for seed in args.seeds:
            try:
                m = run_one(seed, device, data)
                summary[seed] = {'macro_f1': m['macro_f1'], 'weighted_f1': m['weighted_f1'], 'bal_acc': m['bal_acc'], 'mcc': m['mcc'], 'auc_roc': m.get('auc_roc', float('nan')), 'auprc': m.get('auprc_macro', float('nan')), 'far': m['far'], 'gmean': m['gmean']}
            except Exception:
                import traceback
                traceback.print_exc()
                summary[seed] = {'error': 'failed'}
        print('\n' + '=' * 80)
        print(f"{'Seed':>6} {'MacroF1':>9} {'WF1':>9} {'BalAcc':>9} {'MCC':>9} {'AUPRC':>9} {'FAR':>9} {'Gmean':>9}")
        print('=' * 80)
        for s, m in summary.items():
            if 'error' in m:
                print(f'{s:>6}  FAILED')
            else:
                print(f"{s:>6} {m['macro_f1']:>9.4f} {m['weighted_f1']:>9.4f} {m['bal_acc']:>9.4f} {m['mcc']:>9.4f} {m['auprc']:>9.4f} {m['far']:>9.4f} {m['gmean']:>9.4f}")
        keys = ['macro_f1', 'weighted_f1', 'bal_acc', 'mcc', 'auc_roc', 'auprc', 'far', 'gmean']
        vals_ok = [m for m in summary.values() if 'error' not in m]
        if len(vals_ok) >= 2:
            print('\n--- Moyennes (seeds completes) ---')
            for k in keys:
                arr = [m[k] for m in vals_ok if not (isinstance(m.get(k), float) and m[k] != m[k])]
                if arr:
                    import math
                    mu = sum(arr) / len(arr)
                    sd = math.sqrt(sum(((x - mu) ** 2 for x in arr)) / len(arr))
                    print(f'  {k:15s}: {mu:.4f} ± {sd:.4f}')
    return main


def main(argv=None):
    return dispatch('sthymgnn', {'temporal': _temporal_main, 'binary_v2': _binary_v2, 'binary_v3': _binary_v3, 'multiclass': _multiclass, 'cse_multiclass': _cse_multiclass}, argv)


if __name__ == "__main__":
    main()
