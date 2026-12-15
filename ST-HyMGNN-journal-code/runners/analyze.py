from __future__ import annotations
from copy import deepcopy as _copy_settings
from runners import invoke

import argparse
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation import BINARY_COLUMNS, MULTICLASS_COLUMNS
import numpy as np

def load_metrics(path):
    obj = json.loads(path.read_text(encoding='utf-8'))
    return obj.get('metrics', obj)

def summarize(root, seeds, task):
    columns = BINARY_COLUMNS if task == 'binary' else MULTICLASS_COLUMNS
    aliases = {'macro_f1': ['macro_f1', 'f1_macro'], 'weighted_f1': ['weighted_f1', 'f1_weighted'], 'auc_roc': ['auc_roc', 'roc_auc'], 'auprc': ['auprc', 'auprc_macro'], 'auprc_macro': ['auprc_macro', 'auprc'], 'gmean': ['gmean', 'g_mean'], 'bal_acc': ['bal_acc', 'balanced_accuracy']}
    rows, present = ([], [])
    for seed in seeds:
        path = root / f'seed{seed}' / 'metrics.json'
        if path.exists():
            rows.append(load_metrics(path))
            present.append(seed)
    summary = {}
    for key in columns:
        values = []
        for row in rows:
            value = next((row[k] for k in aliases.get(key, [key]) if row.get(k) is not None), None)
            if isinstance(value, (int, float)) and math.isfinite(value):
                values.append(value)
        summary[key] = dict(mean=float(np.mean(values)) if values else None, std=float(np.std(values, ddof=1)) if len(values) > 1 else None, n=len(values))
    return dict(seeds=present, missing_seeds=[s for s in seeds if s not in present], metrics=summary)

def separability(paths, key, per_class, seed):
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    loaded = []
    for path in paths:
        with np.load(path, allow_pickle=False) as obj:
            if key not in obj:
                raise ValueError(f'{path}: missing {key}; scores are not substituted for embeddings')
            if 'event_index' not in obj:
                raise ValueError(f'{path}: missing event_index; shared test identities cannot be verified')
            ids = obj['event_index']
            if len(np.unique(ids)) != len(ids):
                raise ValueError(f'{path}: duplicate event IDs')
            order = np.argsort(ids)
            loaded.append((ids[order], obj['y_true'][order], obj[key][order]))
    ids, labels, _ = loaded[0]
    for other_ids, other_labels, _ in loaded[1:]:
        if not np.array_equal(ids, other_ids) or not np.array_equal(labels, other_labels):
            raise ValueError('All methods must contain identical test IDs and labels')
    rng = np.random.default_rng(seed)
    count = min(per_class, min((int((labels == c).sum()) for c in np.unique(labels))))
    if count < 2:
        raise ValueError('At least two observations per class are required')
    selected = np.concatenate([rng.choice(np.flatnonzero(labels == c), count, replace=False) for c in np.unique(labels)])
    y = labels[selected]
    reports = []
    for path, (_, _, features) in zip(paths, loaded):
        x = np.asarray(features[selected], dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError(f'{path}: invalid representation')
        centers = np.stack([x[y == c].mean(0) for c in np.unique(y)])
        within = sum((np.square(x[y == c] - centers[i]).sum() for i, c in enumerate(np.unique(y))))
        between = sum(((y == c).sum() * np.square(centers[i] - x.mean(0)).sum() for i, c in enumerate(np.unique(y))))
        intra = np.mean([np.linalg.norm(x[y == c] - centers[i], axis=1).mean() for i, c in enumerate(np.unique(y))])
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        inter = distances[np.triu_indices(len(centers), 1)].mean()
        reports.append(dict(path=str(path), representation=key, n=len(y), dimension=x.shape[1], silhouette=float(silhouette_score(x, y)), dbi=float(davies_bouldin_score(x, y)), chi=float(calinski_harabasz_score(x, y)), fdr=float(between / within), intra_inter=float(intra / inter)))
    return reports

def _analysis_main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    aggregate = sub.add_parser('aggregate')
    aggregate.add_argument('--root', type=Path, required=True)
    aggregate.add_argument('--task', choices=['binary', 'multiclass'], required=True)
    aggregate.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 47, 45, 46])
    recompute = sub.add_parser('metrics')
    recompute.add_argument('--predictions', type=Path, required=True)
    recompute.add_argument('--benign-class', type=int, required=True)
    sep = sub.add_parser('separability')
    sep.add_argument('--predictions', type=Path, nargs='+', required=True)
    sep.add_argument('--representation', choices=['embeddings', 'logits'], default='embeddings')
    sep.add_argument('--per-class', type=int, default=500)
    sep.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.command == 'aggregate':
        output = summarize(args.root, args.seeds, args.task)
    elif args.command == 'metrics':
        from evaluation import compute_mc_metrics_full
        with np.load(args.predictions, allow_pickle=False) as obj:
            output = compute_mc_metrics_full(obj['y_true'], obj['y_pred'], obj['y_score'], benign_cls=args.benign_class)
    else:
        output = separability(args.predictions, args.representation, args.per_class, args.seed)
    print(json.dumps(output, indent=2))

def multiclass_metrics(y_true, y_pred, y_score, benign_cls=0):
    from evaluation import compute_mc_metrics_full
    metrics = compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=benign_cls)
    return dict(macro_f1=metrics['macro_f1'], weighted_f1=metrics['weighted_f1'], roc_auc=metrics['auc_roc'], mcc=metrics['mcc'], auprc=metrics['auprc_macro'], bal_acc=metrics['bal_acc'], gmean=metrics['gmean'], far=metrics['far'])

def _audit(_settings):
    import argparse
    import math
    from pathlib import Path
    import numpy as np
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score
    from sklearn.preprocessing import label_binarize
    DEFAULT_SEEDS = ['42', '43', '47', '45', '46']
    BINARY_METHODS = ['our_supcon', 'dids', 'dlgnn', 'dlgnn_sup', 'graphids', 'euler_sup', 'dmgi_sup', 'ssdcm_sup', 'egraphsage', 'eresgat']
    MULTICLASS_METHODS = ['our_supcon_mc', 'dids_multiclass', 'dlgnn_mc', 'dlgnn_sup_mc', 'graphids_mc', 'euler_mc', 'dmgi_mc', 'ssdcm_mc', 'egraphsage_mc', 'eresgat_mc']
    DISPLAY = {'our_supcon': 'ST-HyMGNN', 'our_supcon_mc': 'ST-HyMGNN', 'dids': 'DIDS', 'dids_multiclass': 'DIDS', 'dlgnn': 'DLGNN', 'dlgnn_sup': 'DLGNN-Sup', 'dlgnn_mc': 'DLGNN', 'dlgnn_sup_mc': 'DLGNN-Sup', 'graphids': 'GraphIDS', 'graphids_mc': 'GraphIDS', 'euler_sup': 'EULER', 'euler_mc': 'EULER', 'dmgi_sup': 'DMGI', 'dmgi_mc': 'DMGI', 'ssdcm_sup': 'SSDCM', 'ssdcm_mc': 'SSDCM', 'egraphsage': 'E-GraphSAGE', 'egraphsage_mc': 'E-GraphSAGE', 'eresgat': 'E-ResGAT', 'eresgat_mc': 'E-ResGAT'}

    def finite(values):
        return np.array([v for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))], dtype=float)

    def fmt_mean_std(values, digits=4):
        arr = finite(values)
        if arr.size == 0:
            return '--'
        mu = float(arr.mean())
        if arr.size == 1:
            return f'{mu:.{digits}f}'
        sd = float(arr.std(ddof=1))
        return f'{mu:.{digits}f}±{sd:.{digits}f}'

    def get_score_for_binary(y_score):
        y_score = np.asarray(y_score)
        if y_score.ndim == 2:
            if y_score.shape[1] == 1:
                return y_score[:, 0]
            return y_score[:, 1]
        return y_score.reshape(-1)

    def safe_auc(y_true, score):
        try:
            return float(roc_auc_score(y_true, score))
        except Exception:
            return float('nan')

    def safe_ap(y_true, score):
        try:
            return float(average_precision_score(y_true, score))
        except Exception:
            return float('nan')

    def binary_metrics(y_true, y_pred, y_score):
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        score = get_score_for_binary(y_score)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        far = fp / (fp + tn) if fp + tn else 0.0
        return {'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)), 'roc_auc': safe_auc(y_true, score), 'mcc': float(matthews_corrcoef(y_true, y_pred)), 'auprc': safe_ap(y_true, score), 'bal_acc': float(balanced_accuracy_score(y_true, y_pred)), 'gmean': float(np.sqrt(tpr * tnr)), 'far': float(far), 'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)}

    def multiclass_metrics(y_true, y_pred, y_score, benign_cls=0):
        from evaluation import compute_mc_metrics_full
        metrics = compute_mc_metrics_full(y_true, y_pred, y_score, benign_cls=benign_cls)
        return dict(macro_f1=metrics['macro_f1'], weighted_f1=metrics['weighted_f1'], roc_auc=metrics['auc_roc'], mcc=metrics['mcc'], auprc=metrics['auprc_macro'], bal_acc=metrics['bal_acc'], gmean=metrics['gmean'], far=metrics['far'])

    def load_run(pred_path):
        data = np.load(pred_path)
        y_true = data['y_true']
        y_pred = data['y_pred']
        files = set(data.files)
        for key in ('y_score', 'y_proba', 'y_prob', 'proba', 'probs', 'probabilities', 'scores', 'score'):
            if key in files:
                y_score = data[key]
                break
        else:
            if 'logits' in files:
                logits = np.asarray(data['logits'], dtype=np.float64)
                if logits.ndim == 1:
                    y_score = 1.0 / (1.0 + np.exp(-logits))
                else:
                    logits = logits - logits.max(axis=1, keepdims=True)
                    exp = np.exp(logits)
                    y_score = exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)
            else:
                classes = sorted(np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()])).tolist())
                if len(classes) <= 2:
                    y_score = np.asarray(y_pred, dtype=float)
                else:
                    cls_to_col = {c: i for i, c in enumerate(classes)}
                    y_score = np.zeros((len(y_pred), len(classes)), dtype=float)
                    for i, pred in enumerate(y_pred):
                        y_score[i, cls_to_col[int(pred)]] = 1.0
        return (y_true, y_pred, y_score)

    def collect(results_dir: Path, dataset: str, methods: list[str], seeds: list[str], multiclass: bool):
        root = results_dir / dataset
        rows = []
        per_seed = []
        for method in methods:
            vals = {k: [] for k in ['macro_f1', 'weighted_f1', 'roc_auc', 'mcc', 'auprc', 'bal_acc', 'gmean', 'far']}
            found = []
            for seed in seeds:
                pred_path = root / method / f'seed{seed}' / 'predictions.npz'
                if not pred_path.exists():
                    continue
                y_true, y_pred, y_score = load_run(pred_path)
                m = multiclass_metrics(y_true, y_pred, y_score) if multiclass else binary_metrics(y_true, y_pred, y_score)
                found.append(seed)
                for key in vals:
                    vals[key].append(m[key])
                per_seed.append({'method': method, 'seed': seed, **m})
            if found:
                rows.append({'method': method, 'label': DISPLAY.get(method, method), 'runs': len(found), 'found': found, **{key: fmt_mean_std(vals[key]) for key in vals}})
        return (rows, per_seed)

    def print_table(title, rows):
        print(f'\n## {title}')
        print('| Dataset | Method | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | AUPRC | Bal. Acc. | G-Mean | FAR | Runs |')
        print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for r in rows:
            print(f"| {title.split()[0]} | {r['label']} | {r['macro_f1']} | {r['weighted_f1']} | {r['roc_auc']} | {r['mcc']} | {r['auprc']} | {r['bal_acc']} | {r['gmean']} | {r['far']} | {r['runs']} |")

    def audit_our_auprc(results_dir: Path, dataset: str, seeds: list[str]):
        print('\n## AUPRC audit for ST-HyMGNN binary')
        print('| Seed | AUPRC exact | ROC-AUC exact | max benign score | min attack score | AP=1 plausible? | FP | FN |')
        print('|---:|---:|---:|---:|---:|---|---:|---:|')
        for seed in seeds:
            pred_path = results_dir / dataset / 'our_supcon' / f'seed{seed}' / 'predictions.npz'
            if not pred_path.exists():
                continue
            y_true, y_pred, y_score = load_run(pred_path)
            score = get_score_for_binary(y_score)
            m = binary_metrics(y_true, y_pred, score)
            benign_scores = score[np.asarray(y_true) == 0]
            attack_scores = score[np.asarray(y_true) == 1]
            max_b = float(np.max(benign_scores)) if benign_scores.size else float('nan')
            min_a = float(np.min(attack_scores)) if attack_scores.size else float('nan')
            plausible = 'yes' if math.isfinite(max_b) and math.isfinite(min_a) and (min_a > max_b) else 'rounded/partial'
            print(f"| {seed} | {m['auprc']:.10f} | {m['roc_auc']:.10f} | {max_b:.10f} | {min_a:.10f} | {plausible} | {m['fp']} | {m['fn']} |")

    def write_markdown(path: Path, dataset: str, bin_rows, mc_rows):
        lines = []
        lines.append(f'# Complete Metrics From Predictions: {dataset}\n')
        for title, rows in [(f'{dataset} binary', bin_rows), (f'{dataset} multiclass', mc_rows)]:
            lines.append(f'## {title}\n')
            lines.append('| Dataset | Method | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | AUPRC | Bal. Acc. | G-Mean | FAR | Runs |')
            lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
            for r in rows:
                lines.append(f"| {dataset} | {r['label']} | {r['macro_f1']} | {r['weighted_f1']} | {r['roc_auc']} | {r['mcc']} | {r['auprc']} | {r['bal_acc']} | {r['gmean']} | {r['far']} | {r['runs']} |")
            lines.append('')
        path.write_text('\n'.join(lines), encoding='utf-8')

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument('--results-dir', default=_settings['cli']['--results-dir'], type=Path)
        parser.add_argument('--dataset', default=_settings['cli']['--dataset'])
        parser.add_argument('--seeds', nargs='+', default=DEFAULT_SEEDS)
        parser.add_argument('--out', default=_settings['cli']['--out'], type=Path)
        args = parser.parse_args()
        bin_rows, _ = collect(args.results_dir, args.dataset, BINARY_METHODS, args.seeds, multiclass=False)
        mc_rows, _ = collect(args.results_dir, args.dataset, MULTICLASS_METHODS, args.seeds, multiclass=True)
        audit_our_auprc(args.results_dir, args.dataset, args.seeds)
        print_table(f'{args.dataset} binary', bin_rows)
        print_table(f'{args.dataset} multiclass', mc_rows)
        out = args.out or args.results_dir / args.dataset / 'complete_table_from_predictions.md'
        out.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(out, args.dataset, bin_rows, mc_rows)
        print(f'\nwrote: {out}')
    return main

def _latex(_settings):
    import argparse
    import csv
    import math
    import re
    from pathlib import Path
    METHOD_NAMES = {'our_supcon': 'ST-HyMGNN', 'our_supcon_mc': 'ST-HyMGNN', 'dmgi_sup': 'DMGI', 'dmgi_mc': 'DMGI', 'graphids': 'GraphIDS', 'graphids_mc': 'GraphIDS', 'graphids_sup': 'GraphIDS-Sup', 'graphids_sup_mc': 'GraphIDS-Sup', 'egraphsage': 'E-GraphSAGE', 'egraphsage_mc': 'E-GraphSAGE', 'euler_sup': 'EULER', 'euler_sup_mc': 'EULER', 'euler': 'EULER', 'euler_mc': 'EULER', 'dids': 'DIDS-MFL', 'dids_multiclass': 'DIDS-MFL', 'dlgnn': 'DLGNN', 'dlgnn_mc': 'DLGNN', 'dlgnn_sup': 'DLGNN-Sup', 'dlgnn_sup_mc': 'DLGNN-Sup', 'dlgnn_mc_cw': 'DLGNN-CW', 'ssdcm_sup': 'SSDCM', 'ssdcm_mc': 'SSDCM', 'eresgat': 'E-ResGAT', 'eresgat_mc': 'E-ResGAT'}
    DATASET_NAMES = {'v2/bot': 'NF-BoT-IoT-v2', 'v2/ton': 'NF-ToN-IoT-v2', 'v2/unsw': 'NF-UNSW-NB15-v2', 'v2/cse': 'NF-CSE-CIC-IDS2018-v2', 'v2/cic': 'NF-CSE-CIC-IDS2018-v2', 'v2/edge': 'EdgeIoT', 'v2/ton_v2': 'NF-ToN-IoT-v2', 'v3/bot': 'NF-BoT-IoT-v3', 'v3/cic': 'NF-CSE-CIC-IDS2018-v3', 'v3/cse': 'NF-CSE-CIC-IDS2018-v3', 'v3/ton': 'NF-ToN-IoT-v3', 'v3/unsw': 'NF-UNSW-NB15-v3'}
    METRICS = [('macro_f1', 'Macro-F1'), ('weighted_f1', 'Weighted-F1'), ('roc_auc', 'ROC-AUC'), ('mcc', 'MCC'), ('auprc', 'AUPRC'), ('bal_acc', 'Bal. Acc.'), ('gmean', 'G-Mean'), ('far', 'FAR')]

    def latex_escape(text: str) -> str:
        repl = {'&': '\\&', '%': '\\%', '$': '\\$', '#': '\\#', '_': '\\_', '{': '\\{', '}': '\\}', '~': '\\textasciitilde{}', '^': '\\textasciicircum{}', '\\': '\\textbackslash{}'}
        return ''.join((repl.get(ch, ch) for ch in text))

    def to_float(value: str) -> float:
        try:
            return float(value)
        except Exception:
            return float('nan')

    def fmt_mean_std(row: dict, metric: str, bold: bool=False) -> str:
        mean = to_float(row.get(f'{metric}_mean', 'nan'))
        std = to_float(row.get(f'{metric}_std', 'nan'))
        if not math.isfinite(mean):
            return '--'
        cell = f'{mean:.4f}'
        if math.isfinite(std):
            cell += f'$\\pm${std:.4f}'
        if bold:
            return f'\\textbf{{{cell}}}'
        return cell

    def is_multiclass_method(method: str) -> bool:
        method = method.lower()
        return method.endswith('_mc') or '_mc_' in method or 'multiclass' in method or (method in {'dids_multiclass', 'dlgnn_mc_cw', 'euler_sup_mc', 'graphids_sup_mc'})

    def display_method(method: str) -> str:
        return METHOD_NAMES.get(method, method.replace('_', '-'))

    def dataset_key(row: dict) -> str:
        return f"{row['version']}/{row['dataset']}"

    def display_dataset(key: str) -> str:
        return DATASET_NAMES.get(key, key)

    def load_summary(path: Path) -> list[dict]:
        with path.open('r', encoding='utf-8', newline='') as handle:
            return list(csv.DictReader(handle))

    def sort_rows(rows: list[dict]) -> list[dict]:

        def macro(row: dict) -> float:
            value = to_float(row.get('macro_f1_mean', 'nan'))
            return value if math.isfinite(value) else -1.0
        return sorted(rows, key=lambda r: (dataset_key(r), -macro(r), r['method']))

    def make_table(rows: list[dict], task_name: str, caption: str, label: str) -> str:
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(dataset_key(row), []).append(row)
        lines = ['\\begin{table*}[t]', '\\centering', '\\scriptsize', f'\\caption{{{latex_escape(caption)}}}', f'\\label{{{label}}}', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{llccccccccc}', '\\toprule', 'Dataset & Method & Macro-F1 & Weighted-F1 & ROC-AUC & MCC & AUPRC & Bal. Acc. & G-Mean & FAR & Runs \\\\', '\\midrule']
        for group_idx, (ds_key, ds_rows) in enumerate(sorted(grouped.items())):
            if group_idx > 0:
                lines.append('\\midrule')
            ds_rows = sort_rows(ds_rows)
            best_macro = max((to_float(r.get('macro_f1_mean', 'nan')) for r in ds_rows), default=float('nan'))
            ds_name = latex_escape(display_dataset(ds_key))
            n_rows = len(ds_rows)
            for row_idx, row in enumerate(ds_rows):
                method = latex_escape(display_method(row['method']))
                dataset_cell = f'\\multirow{{{n_rows}}}{{*}}{{{ds_name}}}' if row_idx == 0 else ''
                macro = to_float(row.get('macro_f1_mean', 'nan'))
                is_best = math.isfinite(macro) and math.isfinite(best_macro) and (abs(macro - best_macro) < 1e-12)
                metric_cells = [fmt_mean_std(row, metric, bold=metric == 'macro_f1' and is_best) for metric, _ in METRICS]
                runs = str(row.get('n', ''))
                lines.append(' & '.join([dataset_cell, method, *metric_cells, runs]) + ' \\\\')
        lines += ['\\bottomrule', '\\end{tabular}', f'\\vspace{{1mm}}\\footnotesize{{Macro-F1 is the primary ranking metric for the {latex_escape(task_name)} task. Best Macro-F1 per dataset is highlighted in bold.}}', '\\end{table*}', '']
        return '\n'.join(lines)

    def write_per_dataset(rows: list[dict], out_dir: Path, task: str):
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(dataset_key(row), []).append(row)
        per_dir = out_dir / 'per_dataset'
        per_dir.mkdir(parents=True, exist_ok=True)
        for ds_key, ds_rows in grouped.items():
            safe = re.sub('[^A-Za-z0-9]+', '_', ds_key).strip('_').lower()
            caption = f'{task.capitalize()} classification results on {display_dataset(ds_key)}.'
            label = f'tab:{task}_{safe}'
            tex = make_table(ds_rows, task, caption, label)
            (per_dir / f'{safe}_{task}.tex').write_text(tex, encoding='utf-8')

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument('--summary-csv', type=Path, default=Path('results/all_results_summary.csv'))
        parser.add_argument('--out-dir', type=Path, default=Path('results/latex_tables'))
        parser.add_argument('--min-runs', type=int, default=_settings['cli']['--min-runs'], help='Keep rows with at least this number of runs.')
        args = parser.parse_args()
        rows = [r for r in load_summary(args.summary_csv) if int(r.get('n', 0)) >= args.min_runs]
        binary = [r for r in rows if not is_multiclass_method(r['method'])]
        multiclass = [r for r in rows if is_multiclass_method(r['method'])]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        binary_tex = make_table(binary, 'binary', 'Binary classification comparison under the unified local evaluation protocol.', 'tab:binary_results')
        multiclass_tex = make_table(multiclass, 'multiclass', 'Global multiclass classification comparison under the unified local evaluation protocol.', 'tab:multiclass_results')
        (args.out_dir / 'binary_results_table.tex').write_text(binary_tex, encoding='utf-8')
        (args.out_dir / 'multiclass_results_table.tex').write_text(multiclass_tex, encoding='utf-8')
        write_per_dataset(binary, args.out_dir, 'binary')
        write_per_dataset(multiclass, args.out_dir, 'multiclass')
        print(f'binary rows: {len(binary)}')
        print(f'multiclass rows: {len(multiclass)}')
        print(f"wrote: {args.out_dir / 'binary_results_table.tex'}")
        print(f"wrote: {args.out_dir / 'multiclass_results_table.tex'}")
        print(f"wrote per-dataset tables in: {args.out_dir / 'per_dataset'}")
    return main

def _postprocess(_settings):
    import argparse
    import csv
    import json
    import math
    from collections import defaultdict
    from pathlib import Path
    import numpy as np
    METRIC_ALIASES = {'accuracy': ('accuracy', 'acc'), 'macro_f1': ('macro_f1', 'f1_macro'), 'weighted_f1': ('weighted_f1', 'f1_weighted', 'f1'), 'mcc': ('mcc',), 'bal_acc': ('bal_acc', 'balanced_accuracy'), 'auprc': ('auprc_macro', 'auprc_global', 'auprc'), 'roc_auc': ('auc_roc', 'roc_auc'), 'far': ('far', 'FAR_benign', 'FPR_benign'), 'gmean': ('gmean', 'g_mean'), 'silhouette': ('silhouette',), 'dbi': ('dbi', 'davies_bouldin'), 'chi': ('chi', 'calinski_harabasz'), 'sep_idr': ('sep_idr', 'idr_ratio'), 'sep_fdr': ('sep_fdr', 'fdr_ratio'), 'fisher_ratio': ('fisher_ratio', 'fisher_discriminant_ratio')}

    def finite(values):
        return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]

    def mean(values):
        values = finite(values)
        return sum(values) / len(values) if values else float('nan')

    def std(values):
        values = finite(values)
        if not values:
            return float('nan')
        if len(values) == 1:
            return 0.0
        mu = sum(values) / len(values)
        return (sum(((v - mu) ** 2 for v in values)) / (len(values) - 1)) ** 0.5

    def get_metric(top_level: dict, nested_metrics: dict, aliases: tuple[str, ...]):
        for source in (nested_metrics, top_level):
            if not isinstance(source, dict):
                continue
            for key in aliases:
                if key in source and source[key] is not None:
                    try:
                        return float(source[key])
                    except (TypeError, ValueError):
                        return float('nan')
        return float('nan')

    def load_prediction_embeddings(metrics_path: Path, max_samples: int=20000, seed: int=0):
        pred_path = metrics_path.with_name('predictions.npz')
        if not pred_path.exists():
            return (None, None)
        try:
            data = np.load(pred_path)
            if 'embeddings' not in data or 'y_true' not in data:
                return (None, None)
            emb = np.asarray(data['embeddings'], dtype=np.float32)
            labels = np.asarray(data['y_true'])
            if emb.ndim != 2 or labels.ndim != 1 or len(emb) != len(labels):
                return (None, None)
            if len(labels) > max_samples:
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(labels), size=max_samples, replace=False)
                emb, labels = (emb[idx], labels[idx])
            return (emb, labels)
        except Exception:
            return (None, None)

    def compute_embedding_separability(metrics_path: Path, max_samples: int=2000, seed: int=0):
        emb, labels = load_prediction_embeddings(metrics_path, max_samples=max_samples, seed=seed)
        if emb is None:
            return {'silhouette': float('nan'), 'dbi': float('nan'), 'chi': float('nan'), 'sep_idr': float('nan'), 'sep_fdr': float('nan')}
        uniq = np.unique(labels)
        if len(uniq) < 2:
            return {'silhouette': float('nan'), 'dbi': float('nan'), 'chi': float('nan'), 'sep_idr': float('nan'), 'sep_fdr': float('nan')}
        try:
            from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, pairwise_distances, silhouette_score
        except Exception:
            return {'silhouette': float('nan'), 'dbi': float('nan'), 'chi': float('nan'), 'sep_idr': float('nan'), 'sep_fdr': float('nan')}
        try:
            silhouette = float(silhouette_score(emb, labels, metric='euclidean'))
        except Exception:
            silhouette = float('nan')
        try:
            dbi = float(davies_bouldin_score(emb, labels))
        except Exception:
            dbi = float('nan')
        try:
            chi = float(calinski_harabasz_score(emb, labels))
        except Exception:
            chi = float('nan')
        try:
            intra, inter = ([], [])
            for cls in uniq:
                cls_emb = emb[labels == cls]
                if len(cls_emb) < 2:
                    continue
                distances = pairwise_distances(cls_emb, metric='euclidean')
                np.fill_diagonal(distances, np.nan)
                intra.append(float(np.nanmean(distances)))
            for i, cls_i in enumerate(uniq):
                for cls_j in uniq[i + 1:]:
                    distances = pairwise_distances(emb[labels == cls_i], emb[labels == cls_j], metric='euclidean')
                    inter.append(float(distances.mean()))
            sep_idr = float(np.mean(intra) / np.mean(inter)) if inter else float('nan')
            sep_fdr = 1.0 - sep_idr if math.isfinite(sep_idr) else float('nan')
        except Exception:
            sep_idr = float('nan')
            sep_fdr = float('nan')
        return {'silhouette': silhouette, 'dbi': dbi, 'chi': chi, 'sep_idr': sep_idr, 'sep_fdr': sep_fdr}

    def compute_fisher_ratio_from_predictions(metrics_path: Path, max_samples: int=20000, seed: int=0):
        emb, labels = load_prediction_embeddings(metrics_path, max_samples=max_samples, seed=seed)
        if emb is None:
            return float('nan')
        try:
            classes = np.unique(labels)
            if len(classes) < 2:
                return float('nan')
            global_mean = emb.mean(axis=0)
            between = 0.0
            within = 0.0
            for cls in classes:
                cls_emb = emb[labels == cls]
                if len(cls_emb) == 0:
                    continue
                cls_mean = cls_emb.mean(axis=0)
                between += len(cls_emb) * float(np.sum((cls_mean - global_mean) ** 2))
                within += float(np.sum((cls_emb - cls_mean) ** 2))
            return between / (within + 1e-12)
        except Exception:
            return float('nan')

    def normalize_dataset_key(version: str, dataset: str) -> tuple[str, str]:
        legacy = {'bot_v2': ('v2', 'bot'), 'ton_v2': ('v2', 'ton'), 'cse': ('v2', 'cse'), 'unsw': ('v2', 'unsw'), 'bot_v3': ('v3', 'bot'), 'cic_v3': ('v3', 'cic'), 'ton_v3': ('v3', 'ton'), 'unsw_v3': ('v3', 'unsw')}
        return legacy.get(dataset, (version, dataset))

    def parse_result_path(results_dir: Path, metrics_path: Path):
        rel = metrics_path.relative_to(results_dir)
        parts = rel.parts
        if len(parts) < 4:
            return None
        if parts[0] == 'dids_binary' and len(parts) >= 3:
            version, dataset = normalize_dataset_key('v2', parts[1])
            seed = parts[2].replace('seed', '')
            return (version, dataset, 'dids', seed)
        version, dataset, method, seed_dir = parts[:4]
        version, dataset = normalize_dataset_key(version, dataset)
        seed = seed_dir.replace('seed', '')
        return (version, dataset, method, seed)

    def load_rows(results_dir: Path, exclude_seeds: set[str] | None=None):
        exclude_seeds = exclude_seeds or set()
        rows = []
        for path in sorted(results_dir.rglob('metrics.json')):
            parsed = parse_result_path(results_dir, path)
            if parsed is None:
                continue
            version, dataset, method, seed = parsed
            if seed in exclude_seeds:
                continue
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except Exception as exc:
                rows.append({'version': version, 'dataset': dataset, 'method': method, 'seed': seed, 'error': f'read_error: {exc}', 'path': str(path)})
                continue
            nested = data.get('metrics') if isinstance(data.get('metrics'), dict) else data
            row = {'version': version, 'dataset': dataset, 'method': method, 'seed': seed, 'path': str(path)}
            for metric, aliases in METRIC_ALIASES.items():
                row[metric] = get_metric(data, nested, aliases)
            sep = compute_embedding_separability(path)
            for metric in ('silhouette', 'dbi', 'chi', 'sep_idr', 'sep_fdr'):
                if not math.isfinite(row[metric]) and math.isfinite(sep[metric]):
                    row[metric] = sep[metric]
            has_clustering_keys = any((math.isfinite(row[m]) for m in ('silhouette', 'dbi', 'chi')))
            if has_clustering_keys:
                if not math.isfinite(row['sep_idr']):
                    row['sep_idr'] = get_metric(data, nested, ('idr',))
                if not math.isfinite(row['sep_fdr']):
                    row['sep_fdr'] = get_metric(data, nested, ('fdr',))
            if not math.isfinite(row['fisher_ratio']):
                row['fisher_ratio'] = compute_fisher_ratio_from_predictions(path)
            rows.append(row)
        return rows

    def aggregate(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[row['version'], row['dataset'], row['method']].append(row)
        aggregated = []
        for (version, dataset, method), items in sorted(groups.items()):
            out = {'version': version, 'dataset': dataset, 'method': method, 'n': len(items), 'seeds': ','.join(sorted({item['seed'] for item in items}))}
            for metric in METRIC_ALIASES:
                values = [item.get(metric, float('nan')) for item in items]
                out[f'{metric}_mean'] = mean(values)
                out[f'{metric}_std'] = std(values)
            aggregated.append(out)
        return aggregated

    def fmt(value):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return 'nan'
        return f'{value:.4f}'

    def write_csv(path: Path, rows: list[dict]):
        if not rows:
            path.write_text('', encoding='utf-8')
            return
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)

    def write_markdown(path: Path, rows: list[dict]):
        lines = ['# Completed Results Summary', '', '| Dataset | Method | Seeds | Accuracy | Macro-F1 | Weighted-F1 | MCC | Balanced Acc | AUPRC | FAR | Silhouette | DBI | CHI | Sep-FDR | Fisher |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for row in sorted(rows, key=lambda r: (r['version'], r['dataset'], -(r.get('macro_f1_mean', float('nan')) if math.isfinite(r.get('macro_f1_mean', float('nan'))) else -1), r['method'])):
            dataset = f"{row['version']}/{row['dataset']}"
            lines.append('| ' + ' | '.join([dataset, row['method'], str(row['n']), fmt(row['accuracy_mean']), fmt(row['macro_f1_mean']), fmt(row['weighted_f1_mean']), fmt(row['mcc_mean']), fmt(row['bal_acc_mean']), fmt(row['auprc_mean']), fmt(row['far_mean']), fmt(row['silhouette_mean']), fmt(row['dbi_mean']), fmt(row['chi_mean']), fmt(row['sep_fdr_mean']), fmt(row['fisher_ratio_mean'])]) + ' |')
        lines += ['', 'Separability note: higher Silhouette, CHI, Sep-FDR, and Fisher are better; lower DBI and Sep-IDR are better. Fisher is computed from saved `predictions.npz` embeddings when available.']
        suspicious = []
        for row in rows:
            reasons = []
            if row['n'] < 3:
                reasons.append('few seeds')
            if not math.isfinite(row['macro_f1_mean']):
                reasons.append('missing standard metrics')
            if math.isfinite(row['macro_f1_mean']) and row['macro_f1_mean'] < 0.05:
                reasons.append('macro-F1 near zero')
            if math.isfinite(row['mcc_mean']) and abs(row['mcc_mean']) < 0.01 and math.isfinite(row['accuracy_mean']) and (row['accuracy_mean'] > 0.7):
                reasons.append('high accuracy but MCC near zero')
            if reasons:
                suspicious.append((row, reasons))
        lines += ['', '## Suspicious / Check Before Reporting', '']
        if not suspicious:
            lines.append('No obvious suspicious aggregate found.')
        else:
            for row, reasons in suspicious:
                lines.append(f"- `{row['version']}/{row['dataset']}/{row['method']}`: n={row['n']}, acc={fmt(row['accuracy_mean'])}, macro-F1={fmt(row['macro_f1_mean'])}, MCC={fmt(row['mcc_mean'])} -> {', '.join(reasons)}")
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument('--results-dir', type=Path, default=Path('results'))
        parser.add_argument('--out-dir', type=Path, default=_settings['cli']['--out-dir'])
        parser.add_argument('--exclude-seeds', nargs='*', default=_settings['cli']['--exclude-seeds'], help='Seeds to ignore in summaries; default excludes smoke-test seed 999.')
        args = parser.parse_args()
        results_dir = args.results_dir.resolve()
        out_dir = (args.out_dir or results_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = load_rows(results_dir, exclude_seeds={str(s) for s in args.exclude_seeds})
        aggregated = aggregate(rows)
        write_csv(out_dir / 'all_results_per_seed.csv', rows)
        write_csv(out_dir / 'all_results_summary.csv', aggregated)
        write_markdown(out_dir / 'all_results_summary.md', aggregated)
        print(f'metrics files: {len(rows)}')
        print(f'groups: {len(aggregated)}')
        print(f"wrote: {out_dir / 'all_results_per_seed.csv'}")
        print(f"wrote: {out_dir / 'all_results_summary.csv'}")
        print(f"wrote: {out_dir / 'all_results_summary.md'}")
    return main

def _postprocess_mc(_settings):
    from paths import RELEASE_ROOT
    import argparse, json, warnings
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    warnings.filterwarnings('ignore')

    def _load_json(p: Path):
        with open(p) as f:
            return json.load(f)

    def _safe_cm(metrics: dict):
        cm = np.array(metrics.get('confusion_matrix', []))
        lbl = metrics.get('confusion_labels', None)
        return (cm, lbl)

    def _plot_cm(cm: np.ndarray, labels, out_png: Path, title: str=''):
        if cm.size == 0:
            return
        fig, ax = plt.subplots(figsize=(max(5, len(labels) * 0.8 + 1), max(4, len(labels) * 0.7 + 1)))
        row_sum = cm.sum(axis=1, keepdims=True).clip(1)
        cm_norm = cm / row_sum
        im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if labels:
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=8)
        thresh = 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f'{cm_norm[i, j]:.2f}\n({cm[i, j]})', ha='center', va='center', fontsize=6, color='white' if cm_norm[i, j] > thresh else 'black')
        ax.set_xlabel('Prédit')
        ax.set_ylabel('Réel')
        if title:
            ax.set_title(title, fontsize=9)
        plt.tight_layout()
        fig.savefig(out_png, dpi=120)
        plt.close(fig)

    def _clf_report_csv(metrics: dict, out_csv: Path):
        pc = metrics.get('per_class', {})
        if not pc:
            return
        rows = []
        for cls_name, vals in pc.items():
            rows.append({'class': cls_name, 'precision': vals.get('precision', float('nan')), 'recall': vals.get('recall', float('nan')), 'f1': vals.get('f1', float('nan')), 'support': vals.get('n', 0)})
        df = pd.DataFrame(rows)
        df = pd.concat([df, pd.DataFrame([{'class': 'macro avg', 'precision': float('nan'), 'recall': float('nan'), 'f1': metrics.get('macro_f1', float('nan')), 'support': metrics.get('n_test', 0)}, {'class': 'weighted avg', 'precision': float('nan'), 'recall': float('nan'), 'f1': metrics.get('weighted_f1', float('nan')), 'support': metrics.get('n_test', 0)}])], ignore_index=True)
        df.to_csv(out_csv, index=False, float_format='%.6f')

    def _summary_row(ds_key: str, method: str, seed: int, metrics: dict) -> dict:
        return {'dataset': ds_key, 'method': method, 'seed': seed, 'macro_f1': metrics.get('macro_f1', float('nan')), 'weighted_f1': metrics.get('weighted_f1', float('nan')), 'accuracy': metrics.get('accuracy', float('nan')), 'mcc': metrics.get('mcc', float('nan')), 'bal_acc': metrics.get('bal_acc', float('nan')), 'auc_roc': metrics.get('auc_roc', float('nan')), 'auprc_macro': metrics.get('auprc_macro', float('nan')), 'far': metrics.get('far', float('nan')), 'gmean': metrics.get('gmean', float('nan')), 'idr': metrics.get('idr', float('nan')), 'n_test': metrics.get('n_test', 0), 'n_benign': metrics.get('n_benign', 0), 'n_attack': metrics.get('n_attack', 0)}

    def _embedding_metrics(npz_path: Path, seed: int, out_csv: Path):
        if not npz_path.exists():
            return
        data = np.load(str(npz_path), allow_pickle=True)
        if 'embeddings' not in data:
            return
        emb = data['embeddings']
        labels = data.get('y_true', None)
        if labels is None or len(np.unique(labels)) < 2:
            return
        try:
            from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
            n = min(len(emb), 8000)
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(emb), n, replace=False) if len(emb) > n else np.arange(len(emb))
            sil = float(silhouette_score(emb[idx], labels[idx], metric='cosine'))
            dbi = float(davies_bouldin_score(emb[idx], labels[idx]))
            chi = float(calinski_harabasz_score(emb[idx], labels[idx]))
            pd.DataFrame([{'seed': seed, 'silhouette': sil, 'dbi': dbi, 'chi': chi}]).to_csv(out_csv, index=False, float_format='%.6f')
        except Exception as e:
            print(f'    [emb] skip ({e})')
    MC_SUFFIXES = ('_mc', '_mc_cw', '_mc_rebalanced', '_multiclass', '_sup_mc')

    def is_mc_dir(name: str) -> bool:
        return any((name.endswith(s) for s in MC_SUFFIXES))

    def process_all(results_dir: Path, force: bool=False):
        results_dir = results_dir.resolve()
        all_rows = []
        n_done = 0
        for version_dir in sorted(results_dir.iterdir()):
            if not version_dir.is_dir() or version_dir.name.startswith('.'):
                continue
            for ds_dir in sorted(version_dir.iterdir()):
                if not ds_dir.is_dir():
                    continue
                ds_key = f'{ds_dir.name}_{version_dir.name}'
                for method_dir in sorted(ds_dir.iterdir()):
                    if not method_dir.is_dir() or not is_mc_dir(method_dir.name):
                        continue
                    method = method_dir.name
                    seed_rows_pc = []
                    for seed_dir in sorted(method_dir.iterdir()):
                        if not seed_dir.is_dir() or not seed_dir.name.startswith('seed'):
                            continue
                        metrics_path = seed_dir / 'metrics.json'
                        if not metrics_path.exists():
                            continue
                        try:
                            seed = int(seed_dir.name.replace('seed', ''))
                        except ValueError:
                            seed = -1
                        metrics = _load_json(metrics_path)
                        clf_csv = seed_dir / 'classification_report.csv'
                        cm_png = seed_dir / 'confusion_matrix.png'
                        emb_csv = seed_dir / 'embedding_metrics.csv'
                        npz_p = seed_dir / 'predictions.npz'
                        if force or not clf_csv.exists():
                            _clf_report_csv(metrics, clf_csv)
                        if force or not cm_png.exists():
                            cm, lbl = _safe_cm(metrics)
                            if cm.size > 0:
                                title = f'{ds_key} | {method} | seed{seed}'
                                _plot_cm(cm, lbl or [], cm_png, title)
                        if force or not emb_csv.exists():
                            _embedding_metrics(npz_p, seed, emb_csv)
                        all_rows.append(_summary_row(ds_key, method, seed, metrics))
                        pc = metrics.get('per_class', {})
                        for cls_name, vals in pc.items():
                            seed_rows_pc.append({'dataset': ds_key, 'method': method, 'seed': seed, 'class': cls_name, 'f1': vals.get('f1', float('nan')), 'recall': vals.get('recall', float('nan')), 'precision': vals.get('precision', float('nan')), 'support': vals.get('n', 0)})
                        n_done += 1
                    if seed_rows_pc:
                        pc_df = pd.DataFrame(seed_rows_pc)
                        pc_out = method_dir / 'per_class_f1.csv'
                        if force or not pc_out.exists():
                            pc_df.to_csv(pc_out, index=False, float_format='%.6f')
        print(f'\nTraité {n_done} runs MC.')
        if not all_rows:
            print('Aucun résultat MC trouvé.')
            return
        summary_df = pd.DataFrame(all_rows)
        out_summary = results_dir / 'mc_summary_all.csv'
        summary_df.to_csv(out_summary, index=False, float_format='%.6f')
        print(f'Écrit: {out_summary}  ({len(summary_df)} lignes)')
        key_metrics = ['macro_f1', 'weighted_f1', 'mcc', 'bal_acc', 'auc_roc', 'auprc_macro', 'far', 'gmean', 'idr']
        grp = summary_df.groupby(['dataset', 'method'])
        rank_rows = []
        for (ds, mth), sub in grp:
            row = {'dataset': ds, 'method': mth, 'n_seeds': len(sub)}
            for m in key_metrics:
                vals = sub[m].dropna()
                row[f'{m}_mean'] = float(vals.mean()) if len(vals) else float('nan')
                row[f'{m}_std'] = float(vals.std(ddof=1)) if len(vals) > 1 else float('nan')
            rank_rows.append(row)
        rank_df = pd.DataFrame(rank_rows)
        rank_df = rank_df.sort_values(['dataset', 'macro_f1_mean'], ascending=[True, False])
        out_rank = results_dir / 'mc_ranking.csv'
        rank_df.to_csv(out_rank, index=False, float_format='%.6f')
        print(f'Écrit: {out_rank}  ({len(rank_df)} lignes)')
        print('\n── Top-3 par dataset (macro_f1 mean) ──────────────────────────────')
        for ds, sub in rank_df.groupby('dataset'):
            top = sub.nlargest(3, 'macro_f1_mean')[['method', 'macro_f1_mean', 'macro_f1_std', 'mcc_mean', 'gmean_mean']]
            print(f'\n  {ds}:')
            print(top.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    def main():
        pa = argparse.ArgumentParser()
        pa.add_argument('--results-dir', default=_settings['cli']['--results-dir'], help='Chemin vers results/. Défaut: ./results')
        pa.add_argument('--force', action='store_true', help='Re-génère même si les fichiers existent déjà')
        args = pa.parse_args()
        base = RELEASE_ROOT
        results_dir = Path(args.results_dir) if args.results_dir else base / 'results'
        if not results_dir.exists():
            print(f'[ERR] results_dir introuvable: {results_dir}')
            return
        print(f'Scan: {results_dir}')
        process_all(results_dir, force=args.force)
    return main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    pipelines = {"audit": _audit, "latex": _latex, "postprocess": _postprocess, "postprocess-mc": _postprocess_mc}
    if args and args[0] in pipelines:
        name = args.pop(0)
        return invoke("analyze", name.replace("-", "_"), pipelines[name], args)
    previous = sys.argv
    try:
        sys.argv = ["runners.analyze", *args]
        return _analysis_main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
