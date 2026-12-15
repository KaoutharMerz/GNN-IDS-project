import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
import numpy as np
import torch
from torch_geometric.data import TemporalData
from runners.sthymgnn import triangle_mask


class PipelineTests(unittest.TestCase):
    def test_self_loops_do_not_create_triangle_closures(self):
        edges = torch.tensor([[0,0,1],[0,1,2]])
        self.assertFalse(triangle_mask(edges,3).any())
        triangle = torch.tensor([[0,1,0],[1,2,2]])
        self.assertEqual(triangle_mask(triangle,3).tolist(),[False,False,True])

    def test_two_stage_cpu_pipeline_preserves_test_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            labels = torch.arange(30)%3
            data = TemporalData(src=torch.tensor([0,1,0]*10),dst=torch.tensor([1,2,2]*10),
                                msg=torch.randn(30,4),t=torch.arange(30)*10,attack=labels)
            source = folder/'data.pt'
            torch.save(data,source)
            config = json.loads((ROOT/'configs/temporal.json').read_text())
            config.update(hidden=8,window=30,pretrain_epochs=1,head_epochs=2,max_supcon_n=8,hard_neg_topk=4)
            settings = folder/'config.json'
            settings.write_text(json.dumps(config))
            command = [sys.executable,'-m','runners.sthymgnn','--pipeline','temporal','--data',str(source),
                       '--config',str(settings),'--output',str(folder/'output'),
                       '--time-axis','recorded','--benign-class','0','--device','cpu']
            environment = os.environ.copy()
            environment.update(CUDA_VISIBLE_DEVICES='',KMP_DUPLICATE_LIB_OK='TRUE',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            result = subprocess.run(command,cwd=ROOT,env=environment,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout)
            output = folder/'output/full/seed42'
            with np.load(output/'predictions.npz') as obj:
                np.testing.assert_array_equal(obj['y_true'],labels[25:].numpy())
                self.assertEqual(obj['y_score'].shape,(5,3))
                self.assertTrue(np.isfinite(obj['embeddings']).all())
            result = subprocess.run(command,cwd=ROOT,env=environment,capture_output=True,text=True,timeout=120)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('not overwritten',result.stderr)


if __name__ == '__main__':
    unittest.main()
