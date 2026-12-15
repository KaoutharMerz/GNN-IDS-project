import argparse
import ast
import io
import importlib
import hashlib
import copy
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
import tempfile
import tokenize
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
import numpy as np
from sklearn.metrics import average_precision_score
from evaluation import BINARY_COLUMNS, MULTICLASS_COLUMNS, compute_mc_metrics_full, format_mean_std
from runners.analyze import summarize, separability
from run import commands_for, environment, load_experiments


def normalize_calculation(node):
    if node is Ellipsis:
        return {'constant':'ellipsis'}
    if isinstance(node,bytes):
        return {'bytes':node.hex()}
    if isinstance(node,(ast.Global,ast.Nonlocal)):
        return ['Global',list(node.names)]
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
        node=copy.deepcopy(node)
        for keyword in node.keywords:
            if keyword.arg!='default':
                continue
            configured=isinstance(keyword.value,ast.Subscript) and isinstance(keyword.value.value,ast.Subscript)
            if configured:
                inner=keyword.value.value
                configured=isinstance(inner.value,ast.Name) and inner.value.id=='_settings'
            if configured:
                keyword.value=ast.Constant(value='<configuration>')
                continue
            try:
                ast.literal_eval(keyword.value)
                keyword.value=ast.Constant(value='<configuration>')
            except (ValueError,TypeError,SyntaxError):
                pass
    if isinstance(node,ast.AST):
        return [type(node).__name__,{field:normalize_calculation(value) for field,value in ast.iter_fields(node) if field!='type_params'}]
    if isinstance(node,list):
        return [normalize_calculation(value) for value in node]
    return node


class ReleaseTests(unittest.TestCase):
    def test_method_entrypoint_accepts_task_and_dataset(self):
        from runners import dlgnn
        output=io.StringIO()
        with redirect_stdout(output):
            dlgnn.main(['--task','multiclass','--dataset','ton_v3','--seeds','42','--device','cpu','--dry-run'])
        self.assertIn('runners.dlgnn --pipeline multiclass',output.getvalue())
        self.assertIn('--datasets ton_v3',output.getvalue())

    def test_cse_recipe_selects_the_same_method_file(self):
        args=argparse.Namespace(method='euler',task='multiclass',dataset='cse_v2',data_root=ROOT/'data',
                                seeds=[42,43],device='cpu',dry_run=True,allow_unverified=False)
        command=commands_for(args)[0]
        self.assertEqual(command[2],'runners.euler')
        self.assertEqual(command[command.index('--pipeline')+1],'cse_multiclass')
        self.assertIn('--data-path',command)

    def test_one_runner_per_method(self):
        expected={'__init__','analyze','sthymgnn','dids','dlgnn','dmgi','egraphsage','eresgat','euler','graphids','ssdcm'}
        self.assertEqual({p.stem for p in (ROOT/'runners').glob('*.py')},expected)

    def test_calculation_bodies_are_preserved(self):
        defaults=json.loads((ROOT/'configs/defaults.json').read_text())
        checked=0
        for method,pipelines in defaults.items():
            module=ast.parse((ROOT/'runners'/(method+'.py')).read_text(encoding='utf-8'))
            factories={n.name:n for n in module.body if isinstance(n,ast.FunctionDef)}
            for pipeline,settings in pipelines.items():
                factory=factories['_'+pipeline]
                definitions={n.name:n for n in factory.body if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef))}
                for name,expected in settings['calculations'].items():
                    digest=hashlib.sha256(json.dumps(normalize_calculation(definitions[name]),sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    self.assertEqual(digest,expected,f'{method}.{pipeline}.{name}')
                    checked+=1
        self.assertEqual(checked,296)

    def test_method_defaults_are_configured_not_duplicated(self):
        from runners import load_defaults
        cse=load_defaults('sthymgnn','cse_multiclass')
        self.assertEqual(cse['values']['NUM_CLASSES'],7)
        self.assertEqual(cse['values']['HEAD_BATCH'],4096)
        self.assertEqual(load_defaults('dmgi','binary')['values']['DMGI_HP']['hid'],64)

    def test_cpu_selection_is_enforced_in_the_child_environment(self):
        self.assertEqual(environment(ROOT/'data','cpu')['CUDA_VISIBLE_DEVICES'],'')

    def test_single_seed_is_not_reported_as_zero_variance(self):
        self.assertEqual(format_mean_std([.5]),'0.5000')
        self.assertEqual(format_mean_std([.4,.6]),'0.5000\u00b10.1414')

    def test_legacy_multiclass_audit_uses_the_common_definition(self):
        from runners.analyze import multiclass_metrics
        true = np.array([0,2,0,2])
        scores = np.array([[.8,.05,.1,.05],[.1,.05,.8,.05],[.3,.1,.5,.1],[.1,.1,.7,.1]])
        direct = compute_mc_metrics_full(true,scores.argmax(1),scores,benign_cls=0)
        legacy = multiclass_metrics(true,scores.argmax(1),scores,benign_cls=0)
        self.assertEqual(direct['auprc_macro'],legacy['auprc'])

    def test_main_runners_import_from_the_source_layout(self):
        for name in ['sthymgnn','dids','dlgnn','dmgi','egraphsage','eresgat','euler','graphids','ssdcm']:
            module = importlib.import_module('runners.'+name)
            self.assertTrue(callable(module.main),name)

    def test_publication_link_does_not_use_the_previous_branch(self):
        link = 'https://github.com/KaoutharMerz/GNN-IDS-project/tree/journal/sthymgnn-release/ST-HyMGNN-journal-code'
        for relative in ['README.md','docs/code_availability.tex']:
            text = (ROOT/relative).read_text(encoding='utf-8')
            self.assertIn(link,text)
            self.assertIn('/tree/journal/sthymgnn-release/',text)

    def test_python_files_compile_and_have_no_explanatory_comments(self):
        for path in ROOT.rglob('*.py'):
            source = path.read_text(encoding='utf-8')
            ast.parse(source,feature_version=(3,11))
            compile(source,str(path),'exec')
            comments = [t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)
                        if t.type == tokenize.COMMENT and not any(w in t.string.lower() for w in ['spdx','copyright','licensed'])]
            self.assertEqual(comments,[],str(path))

    def test_recipe_options_exist_in_their_runners(self):
        for key,recipe in load_experiments()['experiments'].items():
            path = ROOT/'runners'/(recipe['runner']+'.py')
            self.assertTrue(path.is_file(),key)
            options = set()
            module=ast.parse(path.read_text(encoding='utf-8'))
            factory=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='_'+recipe['pipeline'])
            for node in ast.walk(factory):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr == 'add_argument':
                    options.update(a.value for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str))
            passed = [a for a in recipe.get('args',[]) if a.startswith('--')]
            passed.append(recipe.get('seed_option','--seeds'))
            if recipe.get('device',True):
                passed.append('--device')
            if recipe.get('data_root',True):
                passed.append('--data-root')
            if recipe.get('data_file'):
                passed.append('--data-path')
            self.assertTrue(set(passed).issubset(options),(key,set(passed)-options))

    def test_cic_profile_matches_recorded_parameters(self):
        args = argparse.Namespace(method='sthymgnn',task='multiclass',dataset='cic_v3',data_root=ROOT/'data',
                                  seeds=[42],device='cpu',dry_run=True,allow_unverified=False)
        command = commands_for(args)[0]
        for option,value in [('--pretrain-patience','25'),('--head-patience','15'),('--head-lr','0.0003'),('--class-weight-power','0.35')]:
            self.assertEqual(command[command.index(option)+1],value)
        self.assertIn('--head-use-flow-features',command)

    def test_metric_column_orders(self):
        self.assertEqual(BINARY_COLUMNS[2],'auc_roc')
        self.assertEqual(MULTICLASS_COLUMNS[2],'bal_acc')
        self.assertEqual(MULTICLASS_COLUMNS[-2:],('far','gmean'))

    def test_noncontiguous_observed_classes_use_correct_score_columns(self):
        true = np.array([0,2,0,2])
        scores = np.array([[.8,.05,.1,.05],[.1,.05,.8,.05],[.3,.1,.5,.1],[.1,.1,.7,.1]])
        result = compute_mc_metrics_full(true,scores.argmax(1),scores,benign_cls=0)
        expected = np.mean([average_precision_score(true == c,scores[:,c]) for c in [0,2]])
        self.assertAlmostEqual(result['auprc_macro'],expected)
        self.assertAlmostEqual(result['far'],.5)
        self.assertAlmostEqual(result['gmean'],math.sqrt(.5))

    def test_missing_benign_population_is_undefined(self):
        result = compute_mc_metrics_full([1,2],[1,2],[[.1,.8,.1],[.1,.1,.8]],benign_cls=0)
        self.assertTrue(math.isnan(result['far']))

    def test_aggregation_exposes_missing_seeds_and_sample_std(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed,value in [(42,.4),(43,.6)]:
                folder = root/f'seed{seed}'
                folder.mkdir()
                (folder/'metrics.json').write_text(json.dumps({'metrics':{'macro_f1':value}}))
            result = summarize(root,[42,43,47],'multiclass')
            self.assertEqual(result['missing_seeds'],[47])
            self.assertAlmostEqual(result['metrics']['macro_f1']['std'],np.std([.4,.6],ddof=1))

    def test_separability_rejects_unidentified_test_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'predictions.npz'
            np.savez(path,y_true=[0,0,1,1],embeddings=np.arange(8).reshape(4,2))
            with self.assertRaisesRegex(ValueError,'event_index'):
                separability([path],'embeddings',2,42)


if __name__ == '__main__':
    unittest.main()
