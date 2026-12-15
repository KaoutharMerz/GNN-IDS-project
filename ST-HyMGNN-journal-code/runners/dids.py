from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import dispatch

def _binary(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, math, os, sys, time
    import numpy as np
    import torch
    from torch_geometric.data import TemporalData
    from torch_geometric.loader import TemporalDataLoader
    from torch_geometric.nn import TGNMemory
    from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, matthews_corrcoef, accuracy_score, confusion_matrix as cm_fn, precision_recall_fscore_support

    def _scatter_argmax_pure(src, index, dim: int=0, dim_size=None):
        if dim != 0:
            raise NotImplementedError('DIDS fallback only supports dim=0')
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        n = int(src.numel())
        sentinel = n
        device = src.device
        if n == 0:
            return torch.full((dim_size,), sentinel, dtype=torch.long, device=device)
        fill = float('-inf') if src.is_floating_point() else int(torch.iinfo(src.dtype).min)
        max_vals = torch.full((dim_size,), fill, dtype=src.dtype, device=device)
        max_vals.scatter_reduce_(0, index, src, reduce='amax', include_self=True)
        pos = torch.arange(n, dtype=torch.long, device=device)
        masked = torch.where(src == max_vals[index], pos, torch.full_like(pos, sentinel))
        out = torch.full((dim_size,), sentinel, dtype=torch.long, device=device)
        out.scatter_reduce_(0, index, masked, reduce='amin', include_self=True)
        return out

    def _expand_scatter_index(index, src, dim):
        if index.dim() == 1:
            shape = [1] * src.dim()
            shape[dim] = index.numel()
            return index.view(shape).expand_as(src)
        return index.expand_as(src) if index.shape != src.shape else index

    def _scatter_add_pure(src, index, dim: int=0, out=None, dim_size=None):
        if dim < 0:
            dim += src.dim()
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        if out is None:
            size = list(src.shape)
            size[dim] = dim_size
            out = src.new_zeros(size)
        expanded = _expand_scatter_index(index.to(src.device), src, dim)
        return out.scatter_add_(dim, expanded, src)

    def _scatter_mean_pure(src, index, dim: int=0, out=None, dim_size=None):
        summed = _scatter_add_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        ones = torch.ones_like(src)
        counts = _scatter_add_pure(ones, index, dim=dim, dim_size=summed.size(dim)).clamp_min_(1)
        return summed / counts

    def _scatter_pure(src, index, dim: int=0, out=None, dim_size=None, reduce: str='sum'):
        reduce = {'add': 'sum'}.get(reduce, reduce)
        if reduce == 'sum':
            return _scatter_add_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        if reduce == 'mean':
            return _scatter_mean_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        if dim < 0:
            dim += src.dim()
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        if out is None:
            size = list(src.shape)
            size[dim] = dim_size
            if src.is_floating_point():
                fill = float('-inf') if reduce == 'max' else float('inf')
            else:
                info = torch.iinfo(src.dtype)
                fill = info.min if reduce == 'max' else info.max
            out = src.new_full(size, fill)
        expanded = _expand_scatter_index(index.to(src.device), src, dim)
        if reduce == 'max':
            return out.scatter_reduce_(dim, expanded, src, reduce='amax', include_self=True)
        if reduce == 'min':
            return out.scatter_reduce_(dim, expanded, src, reduce='amin', include_self=True)
        raise ValueError(f'Unsupported fallback scatter reduce={reduce!r}')

    def _install_torch_scatter_fallback():
        try:
            import torch_scatter
            return
        except Exception:
            pass
        import types
        mod = types.ModuleType('torch_scatter')
        mod.scatter = _scatter_pure
        mod.scatter_add = _scatter_add_pure
        mod.scatter_mean = _scatter_mean_pure
        sys.modules['torch_scatter'] = mod
        print('[patch] installed pure PyTorch torch_scatter fallback: scatter/scatter_add/scatter_mean')
    try:
        import torch_geometric.nn.models.tgn as _tgn_mod
        import torch_geometric.utils._scatter as _pyg_scatter
        _tgn_mod.scatter_argmax = _scatter_argmax_pure
        _pyg_scatter.scatter_argmax = _scatter_argmax_pure
        print('[patch] DIDS uses pure PyTorch scatter_argmax fallback')
    except Exception as _scatter_patch_err:
        print(f'[patch] WARN scatter_argmax fallback not installed: {_scatter_patch_err}')
    _install_torch_scatter_fallback()

    def _early_arg_value(flag, default=None):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return default
    DIDS_CODE = os.environ.get('DIDS_CODE_PATH', _early_arg_value('--dids-code', 'external/dids_mfl'))
    sys.path.insert(0, DIDS_CODE)
    from model.MGD import MGD
    from utils.funcs import nodeMap, cal_norm
    from utils.MLP import MLPPredictor
    from utils.LOSS_binary import Loss
    sys.path.insert(0, str(RELEASE_ROOT))
    from dids_setup import DIDS_HP, DIDS_COMPAT, ADDITIONAL_V2, V3_DATASETS, TRAIN_FRAC, VAL_FRAC, RESULTS_DIR

    def standard_result_location(key: str) -> tuple[str, str]:
        if key.endswith('_v2'):
            return ('v2', key[:-3])
        if key.endswith('_v3'):
            return ('v3', key[:-3])
        return ('v2', key)
    from adapt.rows_to_temporaldata import load_splits_as_temporaldata

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def chrono_split_td(td: TemporalData):
        n = td.num_events
        n_tr = int(n * TRAIN_FRAC)
        n_va = int(n * VAL_FRAC)

        def sl(lo, hi):
            idx = torch.arange(lo, hi)
            return TemporalData(src=td.src[idx], dst=td.dst[idx], t=td.t[idx], msg=td.msg[idx], label=td.label[idx], attack=td.attack[idx])
        return (sl(0, n_tr), sl(n_tr, n_tr + n_va), sl(n_tr + n_va, n))

    def run_one(key: str, cfg: dict, seed: int, device):
        print(f"\n{'=' * 60}")
        print(f"  DIDS binary — {cfg['nice']}  (seed={seed})")
        print(f"{'=' * 60}")
        set_seed(seed)
        if cfg.get('pt') is not None:
            full_td = torch.load(cfg['pt'], weights_only=False, map_location='cpu')
            train_td, val_td, test_td = chrono_split_td(full_td)
        else:
            version = 'v3' if 'v3' in key else 'v2'
            train_td, val_td, test_td = load_splits_as_temporaldata(cfg['our_graphs'], version)
        print(f'  train:{train_td.num_events} val:{val_td.num_events} test:{test_td.num_events}')
        n_msg = train_td.msg.size(1)
        bs = DIDS_HP['batch_size']
        train_loader = TemporalDataLoader(train_td, batch_size=bs)
        val_loader = TemporalDataLoader(val_td, batch_size=bs)
        test_loader = TemporalDataLoader(test_td, batch_size=bs)
        all_src = torch.cat([train_td.src, val_td.src, test_td.src])
        all_dst = torch.cat([train_td.dst, val_td.dst, test_td.dst])
        num_nodes = int(max(all_src.max(), all_dst.max()).item()) + 1
        neighbor_loader = LastNeighborLoader(num_nodes, size=DIDS_HP['neighbor_size'], device=device)
        ed = DIDS_HP['emb_dim']
        memory = TGNMemory(num_nodes, n_msg, ed, ed, message_module=IdentityMessage(n_msg, ed, ed), aggregator_module=LastAggregator()).to(device)
        mgd = MGD(in_channels=ed, out_channels=ed, **DIDS_HP['gind']).to(device)
        bin_predictor = MLPPredictor(in_features=ed, out_classes=2).to(device)
        optimizer = torch.optim.Adam(set(memory.parameters()) | set(mgd.parameters()) | set(bin_predictor.parameters()), lr=DIDS_HP['lr'])
        criterion = Loss(DIDS_HP['loss_label_num'], DIDS_HP['loss_class_num'])
        assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        def train_epoch():
            memory.train()
            mgd.train()
            bin_predictor.train()
            memory.reset_state()
            neighbor_loader.reset_state()
            total_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                src, dst, t, msg, label, att = (batch.src, batch.dst, batch.t, batch.msg, batch.label, batch.attack)
                n_id = torch.cat([src, dst]).unique()
                n_id, _, _ = neighbor_loader(n_id)
                assoc[n_id] = torch.arange(n_id.size(0), device=device)
                z, _ = memory(n_id)
                ed_, _ = nodeMap(torch.stack((src, dst), dim=0))
                ed_ = ed_.to(device)
                nf, ed_ = cal_norm(ed_, num_nodes=len(z), self_loop=False)
                z = mgd(z, ed_, nf).to(device)
                out = bin_predictor(z[assoc[src]], z[assoc[dst]])
                loss = criterion(out, label, att, z)
                memory.update_state(src, dst, t, msg)
                neighbor_loader.insert(src, dst)
                loss.backward()
                optimizer.step()
                memory.detach()
                total_loss += float(loss) * batch.num_events
            return total_loss / train_td.num_events

        @torch.no_grad()
        def evaluate(loader, return_scores=False):
            memory.eval()
            mgd.eval()
            bin_predictor.eval()
            all_p, all_t, all_s, all_proba, all_emb = ([], [], [], [], [])
            for batch in loader:
                batch = batch.to(device)
                src, dst, t, msg, label = (batch.src, batch.dst, batch.t, batch.msg, batch.label)
                n_id = torch.cat([src, dst]).unique()
                n_id, _, _ = neighbor_loader(n_id)
                assoc[n_id] = torch.arange(n_id.size(0), device=device)
                z, _ = memory(n_id)
                ed_, _ = nodeMap(torch.stack((src, dst), dim=0))
                ed_ = ed_.to(device)
                nf, ed_ = cal_norm(ed_, num_nodes=len(z), self_loop=False)
                z = mgd(z, ed_, nf).to(device)
                src_z = z[assoc[src]]
                dst_z = z[assoc[dst]]
                logits = bin_predictor(src_z, dst_z)
                proba = torch.softmax(logits, dim=1)
                out = proba.argmax(1)
                all_p.extend(out.cpu().numpy())
                all_t.extend(label.cpu().numpy())
                if return_scores:
                    all_s.extend(proba[:, 1].detach().cpu().numpy())
                    all_proba.append(proba.detach().cpu())
                    all_emb.append(torch.cat([src_z, dst_z], dim=1).detach().cpu())
                memory.update_state(src, dst, t, msg)
                neighbor_loader.insert(src, dst)
            if return_scores:
                return (np.array(all_p), np.array(all_t), np.array(all_s), torch.cat(all_proba).numpy(), torch.cat(all_emb).numpy())
            return (np.array(all_p), np.array(all_t))
        best_vf1 = 0.0
        best_state = None
        patience_cnt = 0
        for epoch in range(1, DIDS_HP['epochs'] + 1):
            loss = train_epoch()
            vp, vt = evaluate(val_loader)
            vf1 = f1_score(vt, vp, average='macro', zero_division=0)
            print(f'  E{epoch:02d} loss={loss:.4f} val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                patience_cnt = 0
                best_state = {k: {n: v.clone() for n, v in m.state_dict().items()} for k, m in [('mem', memory), ('mgd', mgd), ('pred', bin_predictor)]}
            else:
                patience_cnt += 1
                if patience_cnt >= DIDS_HP['patience']:
                    print('  Early stop')
                    break
        if best_state:
            memory.load_state_dict(best_state['mem'])
            mgd.load_state_dict(best_state['mgd'])
            bin_predictor.load_state_dict(best_state['pred'])
        memory.reset_state()
        neighbor_loader.reset_state()
        for loader in [train_loader, val_loader]:
            with torch.no_grad():
                memory.eval()
                for batch in loader:
                    batch = batch.to(device)
                    src, dst, t, msg = (batch.src, batch.dst, batch.t, batch.msg)
                    n_id = torch.cat([src, dst]).unique()
                    n_id, _, _ = neighbor_loader(n_id)
                    assoc[n_id] = torch.arange(n_id.size(0), device=device)
                    memory(n_id)
                    memory.update_state(src, dst, t, msg)
                    neighbor_loader.insert(src, dst)
                    memory.detach()
        t0 = time.perf_counter()
        tp, tt, test_scores, test_proba, test_embeddings = evaluate(test_loader, return_scores=True)
        pred_time = time.perf_counter() - t0
        f1m = f1_score(tt, tp, average='macro', zero_division=0)
        f1b = f1_score(tt, tp, average='binary', zero_division=0)
        f1w = f1_score(tt, tp, average='weighted', zero_division=0)
        mcc = matthews_corrcoef(tt, tp)
        acc = accuracy_score(tt, tp)
        tn, fp, fn, tp_ = cm_fn(tt, tp, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if fp + tn > 0 else 0.0
        sens = tp_ / (tp_ + fn) if tp_ + fn > 0 else 0.0
        spec = tn / (tn + fp) if tn + fp > 0 else 0.0
        gmn = math.sqrt(sens * spec)
        bacc = (sens + spec) / 2
        try:
            roc = roc_auc_score(tt, test_scores)
        except:
            roc = float('nan')
        try:
            pr = average_precision_score(tt, test_scores)
        except:
            pr = float('nan')
        p0, r0, f0, _ = precision_recall_fscore_support(tt, tp, labels=[0], zero_division=0)
        p1, r1, f1c, _ = precision_recall_fscore_support(tt, tp, labels=[1], zero_division=0)
        metrics = dict(dataset=cfg['nice'], seed=seed, method_family='DIDS-MFL', fairness_mode='paper_aligned_temporaldata', adaptation='TemporalData stream with src/dst/t/dt/msg/label/attack, preserving the DIDS dynamic-memory input interface.', accuracy=float(acc), f1_macro=float(f1m), f1_binary=float(f1b), f1_weighted=float(f1w), mcc=float(mcc), roc_auc=float(roc), auprc_global=float(pr), far=float(far), gmean=float(gmn), bal_acc=float(bacc), pred_time_s=float(pred_time), n_test=int(len(tt)), n_attack=int((tt == 1).sum()), embedding_export='dids_edge_embedding_concat_mgd_src_dst', embedding_dim=int(test_embeddings.shape[1]), per_class={'0': dict(precision=float(p0[0]), recall=float(r0[0]), f1=float(f0[0])), '1': dict(precision=float(p1[0]), recall=float(r1[0]), f1=float(f1c[0]))})
        grp, ds_short = standard_result_location(key)
        out_dir = RESULTS_DIR / grp / ds_short / 'dids' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=tp, y_true=tt, y_score=test_scores, y_proba=test_proba, embeddings=test_embeddings)
        print(f'  F1-macro={f1m:.4f} MCC={mcc:.4f} FAR={far:.4f} G-mean={gmn:.4f}')
        return metrics

    def main():
        p = argparse.ArgumentParser()
        p.add_argument('--group', choices=['A', 'B', 'C', 'all'], default=_settings['cli']['--group'])
        p.add_argument('--datasets', nargs='*', help='Clés spécifiques (ex: unsw bot_v2 bot_v3)')
        p.add_argument('--seeds', nargs='*', type=int)
        p.add_argument('--device', default=_settings['cli']['--device'])
        p.add_argument('--dids-code', default=_settings['cli']['--dids-code'], help='Sur Narval: /path/to/external/dids_mfl')
        p.add_argument('--data-root', default=_settings['cli']['--data-root'], help='Sur Narval: /path/to/data')
        args = p.parse_args()
        if args.dids_code:
            os.environ['DIDS_CODE_PATH'] = args.dids_code
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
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
        groups = {'A': DIDS_COMPAT, 'B': ADDITIONAL_V2, 'C': V3_DATASETS}
        if args.group == 'all':
            pool = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS}
        else:
            pool = groups[args.group]
        if args.datasets:
            pool = {k: v for k, v in pool.items() if k in args.datasets}
        failures = []
        for key, cfg in pool.items():
            seeds = args.seeds or cfg['seeds']
            for seed in seeds:
                try:
                    run_one(key, cfg, seed, device)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {key} seed{seed}: {e}')
                    failures.append((key, seed, str(e)))
        if failures:
            print('\nFAILURES:')
            for key, seed, msg in failures:
                print(f'  - {key} seed={seed}: {msg}')
            raise SystemExit(1)
    return main

def _multiclass(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, math, os, sys, time
    import numpy as np
    import torch
    from torch_geometric.data import TemporalData
    from torch_geometric.loader import TemporalDataLoader
    from torch_geometric.nn import TGNMemory
    from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, accuracy_score, matthews_corrcoef, confusion_matrix as cm_fn, precision_recall_fscore_support, balanced_accuracy_score
    from sklearn.preprocessing import label_binarize

    def _scatter_argmax_pure(src, index, dim: int=0, dim_size=None):
        if dim != 0:
            raise NotImplementedError('DIDS fallback only supports dim=0')
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        n = int(src.numel())
        sentinel = n
        device = src.device
        if n == 0:
            return torch.full((dim_size,), sentinel, dtype=torch.long, device=device)
        fill = float('-inf') if src.is_floating_point() else int(torch.iinfo(src.dtype).min)
        max_vals = torch.full((dim_size,), fill, dtype=src.dtype, device=device)
        max_vals.scatter_reduce_(0, index, src, reduce='amax', include_self=True)
        pos = torch.arange(n, dtype=torch.long, device=device)
        masked = torch.where(src == max_vals[index], pos, torch.full_like(pos, sentinel))
        out = torch.full((dim_size,), sentinel, dtype=torch.long, device=device)
        out.scatter_reduce_(0, index, masked, reduce='amin', include_self=True)
        return out

    def _expand_scatter_index(index, src, dim):
        if index.dim() == 1:
            shape = [1] * src.dim()
            shape[dim] = index.numel()
            return index.view(shape).expand_as(src)
        return index.expand_as(src) if index.shape != src.shape else index

    def _scatter_add_pure(src, index, dim: int=0, out=None, dim_size=None):
        if dim < 0:
            dim += src.dim()
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        if out is None:
            size = list(src.shape)
            size[dim] = dim_size
            out = src.new_zeros(size)
        expanded = _expand_scatter_index(index.to(src.device), src, dim)
        return out.scatter_add_(dim, expanded, src)

    def _scatter_mean_pure(src, index, dim: int=0, out=None, dim_size=None):
        summed = _scatter_add_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        ones = torch.ones_like(src)
        counts = _scatter_add_pure(ones, index, dim=dim, dim_size=summed.size(dim)).clamp_min_(1)
        return summed / counts

    def _scatter_pure(src, index, dim: int=0, out=None, dim_size=None, reduce: str='sum'):
        reduce = {'add': 'sum'}.get(reduce, reduce)
        if reduce == 'sum':
            return _scatter_add_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        if reduce == 'mean':
            return _scatter_mean_pure(src, index, dim=dim, out=out, dim_size=dim_size)
        if dim < 0:
            dim += src.dim()
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        if out is None:
            size = list(src.shape)
            size[dim] = dim_size
            if src.is_floating_point():
                fill = float('-inf') if reduce == 'max' else float('inf')
            else:
                info = torch.iinfo(src.dtype)
                fill = info.min if reduce == 'max' else info.max
            out = src.new_full(size, fill)
        expanded = _expand_scatter_index(index.to(src.device), src, dim)
        if reduce == 'max':
            return out.scatter_reduce_(dim, expanded, src, reduce='amax', include_self=True)
        if reduce == 'min':
            return out.scatter_reduce_(dim, expanded, src, reduce='amin', include_self=True)
        raise ValueError(f'Unsupported fallback scatter reduce={reduce!r}')

    def _install_torch_scatter_fallback():
        try:
            import torch_scatter
            return
        except Exception:
            pass
        import types
        mod = types.ModuleType('torch_scatter')
        mod.scatter = _scatter_pure
        mod.scatter_add = _scatter_add_pure
        mod.scatter_mean = _scatter_mean_pure
        sys.modules['torch_scatter'] = mod
        print('[patch] installed pure PyTorch torch_scatter fallback: scatter/scatter_add/scatter_mean')
    try:
        import torch_geometric.nn.models.tgn as _tgn_mod
        import torch_geometric.utils._scatter as _pyg_scatter
        _tgn_mod.scatter_argmax = _scatter_argmax_pure
        _pyg_scatter.scatter_argmax = _scatter_argmax_pure
        print('[patch] DIDS uses pure PyTorch scatter_argmax fallback')
    except Exception as _scatter_patch_err:
        print(f'[patch] WARN scatter_argmax fallback not installed: {_scatter_patch_err}')
    _install_torch_scatter_fallback()

    def _early_arg_value(flag, default=None):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return default
    DIDS_CODE = os.environ.get('DIDS_CODE_PATH', _early_arg_value('--dids-code', 'external/dids_mfl'))
    sys.path.insert(0, DIDS_CODE)
    from model.MGD import MGD
    from utils.funcs import nodeMap, cal_norm
    from utils.MLP import MLPPredictor
    from utils.LOSS import Loss
    sys.path.insert(0, str(RELEASE_ROOT))
    from dids_setup import DIDS_HP, DIDS_COMPAT, ADDITIONAL_V2, V3_DATASETS, TRAIN_FRAC, VAL_FRAC, RESULTS_DIR

    def standard_result_location(key: str) -> tuple[str, str]:
        if key.endswith('_v2'):
            return ('v2', key[:-3])
        if key.endswith('_v3'):
            return ('v3', key[:-3])
        return ('v2', key)
    from adapt.rows_to_temporaldata import load_splits_as_temporaldata

    def set_seed(s):
        import random
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def chrono_split_td(td: TemporalData):
        n = td.num_events
        n_tr = int(n * TRAIN_FRAC)
        n_va = int(n * VAL_FRAC)

        def sl(lo, hi):
            idx = torch.arange(lo, hi)
            return TemporalData(src=td.src[idx], dst=td.dst[idx], t=td.t[idx], msg=td.msg[idx], label=td.label[idx], attack=td.attack[idx])
        return (sl(0, n_tr), sl(n_tr, n_tr + n_va), sl(n_tr + n_va, n))

    def remap_attacks(train_td, val_td, test_td):
        classes = torch.cat([train_td.attack, val_td.attack, test_td.attack]).unique().sort().values
        mapping = {int(c): i for i, c in enumerate(classes)}

        def remap(td):
            a = td.attack.clone()
            for old, new in mapping.items():
                a[td.attack == old] = new
            td.attack = a
            return td
        return (remap(train_td), remap(val_td), remap(test_td), mapping)

    def run_one(key: str, cfg: dict, seed: int, device):
        print(f"\n{'=' * 60}")
        print(f"  DIDS multiclass — {cfg['nice']}  (seed={seed})")
        print(f"{'=' * 60}")
        set_seed(seed)
        if cfg.get('pt') is not None:
            full_td = torch.load(cfg['pt'], weights_only=False, map_location='cpu')
            train_td, val_td, test_td = chrono_split_td(full_td)
        else:
            version = 'v3' if 'v3' in key else 'v2'
            train_td, val_td, test_td = load_splits_as_temporaldata(cfg['our_graphs'], version)
        old_benign_vals = train_td.attack[train_td.label == 0]
        old_benign = int(old_benign_vals.mode().values.item()) if old_benign_vals.numel() else 0
        train_td, val_td, test_td, mapping = remap_attacks(train_td, val_td, test_td)
        benign_cls = int(mapping.get(old_benign, 0))
        n_cls = len(mapping)
        n_msg = train_td.msg.size(1)
        print(f'  classes={n_cls} mapping={mapping} benign_cls={benign_cls}')
        print(f'  train:{train_td.num_events} val:{val_td.num_events} test:{test_td.num_events}')
        bs = DIDS_HP['batch_size']
        train_loader = TemporalDataLoader(train_td, batch_size=bs)
        val_loader = TemporalDataLoader(val_td, batch_size=bs)
        test_loader = TemporalDataLoader(test_td, batch_size=bs)
        all_src = torch.cat([train_td.src, val_td.src, test_td.src])
        all_dst = torch.cat([train_td.dst, val_td.dst, test_td.dst])
        num_nodes = int(max(all_src.max(), all_dst.max()).item()) + 1
        neighbor_loader = LastNeighborLoader(num_nodes, size=DIDS_HP['neighbor_size'], device=device)
        ed = DIDS_HP['emb_dim']
        memory = TGNMemory(num_nodes, n_msg, ed, ed, message_module=IdentityMessage(n_msg, ed, ed), aggregator_module=LastAggregator()).to(device)
        mgd = MGD(in_channels=ed, out_channels=ed, **DIDS_HP['gind']).to(device)
        bin_predictor = MLPPredictor(in_features=ed, out_classes=2).to(device)
        mul_predictor = MLPPredictor(in_features=ed, out_classes=n_cls).to(device)
        optimizer = torch.optim.Adam(set(memory.parameters()) | set(mgd.parameters()) | set(bin_predictor.parameters()) | set(mul_predictor.parameters()), lr=DIDS_HP['lr'])
        criterion = Loss(2, n_cls)
        assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        def train_epoch():
            memory.train()
            mgd.train()
            bin_predictor.train()
            mul_predictor.train()
            memory.reset_state()
            neighbor_loader.reset_state()
            total = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                src, dst, t, msg, label, att = (batch.src, batch.dst, batch.t, batch.msg, batch.label, batch.attack)
                n_id = torch.cat([src, dst]).unique()
                n_id, _, _ = neighbor_loader(n_id)
                assoc[n_id] = torch.arange(n_id.size(0), device=device)
                z, _ = memory(n_id)
                ed_, _ = nodeMap(torch.stack((src, dst), dim=0))
                ed_ = ed_.to(device)
                nf, ed_ = cal_norm(ed_, num_nodes=len(z), self_loop=False)
                z = mgd(z, ed_, nf)
                b_out = bin_predictor(z[assoc[src]], z[assoc[dst]])
                m_out = mul_predictor(z[assoc[src]], z[assoc[dst]])
                loss = criterion(b_out, m_out, label, att, z)
                memory.update_state(src, dst, t, msg)
                neighbor_loader.insert(src, dst)
                loss.backward()
                optimizer.step()
                memory.detach()
                total += float(loss) * batch.num_events
            return total / train_td.num_events

        @torch.no_grad()
        def evaluate(loader, return_scores=False):
            memory.eval()
            mgd.eval()
            mul_predictor.eval()
            all_p, all_t, all_proba, all_emb = ([], [], [], [])
            for batch in loader:
                batch = batch.to(device)
                src, dst, t, msg, label, att = (batch.src, batch.dst, batch.t, batch.msg, batch.label, batch.attack)
                n_id = torch.cat([src, dst]).unique()
                n_id, _, _ = neighbor_loader(n_id)
                assoc[n_id] = torch.arange(n_id.size(0), device=device)
                z, _ = memory(n_id)
                ed_, _ = nodeMap(torch.stack((src, dst), dim=0))
                ed_ = ed_.to(device)
                nf, ed_ = cal_norm(ed_, num_nodes=len(z), self_loop=False)
                z = mgd(z, ed_, nf)
                src_z = z[assoc[src]]
                dst_z = z[assoc[dst]]
                logits = mul_predictor(src_z, dst_z)
                proba = torch.softmax(logits, dim=1)
                out = proba.argmax(1)
                all_p.extend(out.cpu().numpy())
                all_t.extend(att.cpu().numpy())
                if return_scores:
                    all_proba.append(proba.detach().cpu())
                    all_emb.append(torch.cat([src_z, dst_z], dim=1).detach().cpu())
                memory.update_state(src, dst, t, msg)
                neighbor_loader.insert(src, dst)
            if return_scores:
                return (np.array(all_p), np.array(all_t), torch.cat(all_proba).numpy(), torch.cat(all_emb).numpy())
            return (np.array(all_p), np.array(all_t))
        best_vf1 = 0.0
        best_state = None
        patience_cnt = 0
        for epoch in range(1, DIDS_HP['epochs'] + 1):
            loss = train_epoch()
            vp, vt = evaluate(val_loader)
            vf1 = f1_score(vt, vp, average='macro', zero_division=0)
            print(f'  E{epoch:02d} loss={loss:.4f} val_F1={vf1:.4f}', flush=True)
            if vf1 > best_vf1:
                best_vf1 = vf1
                patience_cnt = 0
                best_state = {k: {n: v.clone() for n, v in m.state_dict().items()} for k, m in [('mem', memory), ('mgd', mgd), ('mul', mul_predictor)]}
            else:
                patience_cnt += 1
                if patience_cnt >= DIDS_HP['patience']:
                    print('  EarlyStop')
                    break
        if best_state:
            memory.load_state_dict(best_state['mem'])
            mgd.load_state_dict(best_state['mgd'])
            mul_predictor.load_state_dict(best_state['mul'])
        memory.reset_state()
        neighbor_loader.reset_state()
        for loader in [train_loader, val_loader]:
            with torch.no_grad():
                memory.eval()
                for batch in loader:
                    batch = batch.to(device)
                    src, dst, t, msg = (batch.src, batch.dst, batch.t, batch.msg)
                    n_id = torch.cat([src, dst]).unique()
                    n_id, _, _ = neighbor_loader(n_id)
                    assoc[n_id] = torch.arange(n_id.size(0), device=device)
                    memory(n_id)
                    memory.update_state(src, dst, t, msg)
                    neighbor_loader.insert(src, dst)
                    memory.detach()
        t0 = time.perf_counter()
        tp, tt, test_proba, test_embeddings = evaluate(test_loader, return_scores=True)
        pred_time = time.perf_counter() - t0
        f1m = f1_score(tt, tp, average='macro', zero_division=0)
        f1w = f1_score(tt, tp, average='weighted', zero_division=0)
        mcc = matthews_corrcoef(tt, tp)
        acc = accuracy_score(tt, tp)
        bacc = balanced_accuracy_score(tt, tp)
        bin_tt = (tt != benign_cls).astype(int)
        bin_tp = (tp != benign_cls).astype(int)
        cm2 = cm_fn(bin_tt, bin_tp, labels=[0, 1])
        if cm2.shape == (2, 2):
            tn, fp, fn, tpos = cm2.ravel()
            far = fp / (fp + tn) if fp + tn > 0 else 0.0
            sens = tpos / (tpos + fn) if tpos + fn > 0 else 0.0
            spec = tn / (tn + fp) if tn + fp > 0 else 0.0
            gmn = float(np.sqrt(sens * spec))
        else:
            far = gmn = 0.0
        try:
            classes = sorted(list(mapping.values()))
            yb = label_binarize(tt, classes=classes)
            roc = roc_auc_score(yb, test_proba, multi_class='ovr', average='macro')
        except Exception:
            roc = float('nan')
        try:
            pr = average_precision_score(yb, test_proba, average='macro')
        except Exception:
            pr = float('nan')
        per_class = {}
        for cid in sorted(mapping.values()):
            p_, r_, f_, _ = precision_recall_fscore_support(tt, tp, labels=[cid], zero_division=0)
            per_class[str(cid)] = dict(precision=float(p_[0]), recall=float(r_[0]), f1=float(f_[0]))
        metrics = dict(dataset=cfg['nice'], seed=seed, n_classes=n_cls, method_family='DIDS-MFL', fairness_mode='paper_aligned_temporaldata', adaptation='TemporalData stream with src/dst/t/dt/msg/label/attack, preserving the DIDS dynamic-memory input interface.', class_mapping={str(k): v for k, v in mapping.items()}, benign_cls=int(benign_cls), accuracy=float(acc), f1_macro=float(f1m), f1_weighted=float(f1w), mcc=float(mcc), roc_auc=float(roc), bal_acc=float(bacc), auprc_macro=float(pr), far=float(far), gmean=float(gmn), pred_time_s=float(pred_time), n_test=int(len(tt)), embedding_export='dids_edge_embedding_concat_mgd_src_dst', embedding_dim=int(test_embeddings.shape[1]), per_class=per_class)
        grp, ds_short = standard_result_location(key)
        out_dir = RESULTS_DIR / grp / ds_short / 'dids_multiclass' / f'seed{seed}'
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2, default=float)
        np.savez_compressed(str(out_dir / 'predictions.npz'), y_pred=tp, y_true=tt, y_score=test_proba, embeddings=test_embeddings)
        print(f'  F1-macro={f1m:.4f} MCC={mcc:.4f} FAR={far:.4f} G-mean={gmn:.4f}')
        return metrics

    def main():
        p = argparse.ArgumentParser()
        p.add_argument('--group', choices=['A', 'B', 'C', 'all'], default=_settings['cli']['--group'])
        p.add_argument('--datasets', nargs='*')
        p.add_argument('--seeds', nargs='*', type=int)
        p.add_argument('--device', default=_settings['cli']['--device'])
        p.add_argument('--dids-code', default=_settings['cli']['--dids-code'], help='Sur Narval: /path/to/external/dids_mfl')
        p.add_argument('--data-root', default=_settings['cli']['--data-root'], help='Sur Narval: /path/to/data')
        args = p.parse_args()
        if args.dids_code:
            os.environ['DIDS_CODE_PATH'] = args.dids_code
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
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
        groups = {'A': DIDS_COMPAT, 'B': ADDITIONAL_V2, 'C': V3_DATASETS}
        pool = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS} if args.group == 'all' else groups[args.group]
        if args.datasets:
            pool = {k: v for k, v in pool.items() if k in args.datasets}
        failures = []
        for key, cfg in pool.items():
            seeds = args.seeds or cfg['seeds']
            for seed in seeds:
                try:
                    run_one(key, cfg, seed, device)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'  ERROR {key} seed{seed}: {e}')
                    failures.append((key, seed, str(e)))
        if failures:
            print('\nFAILURES:')
            for key, seed, msg in failures:
                print(f'  - {key} seed={seed}: {msg}')
            raise SystemExit(1)
    return main


def main(argv=None):
    return dispatch('dids', {'binary': _binary, 'multiclass': _multiclass}, argv)


if __name__ == "__main__":
    main()
