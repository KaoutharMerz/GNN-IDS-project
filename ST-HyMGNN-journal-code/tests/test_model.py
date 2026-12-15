from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from our_model.contrastive import SupConHNM
from our_model.temporal import PaperModel


def setUpModule():
    torch.set_num_threads(1)


def graph(time):
    return Data(edge_index=torch.tensor([[0,1,0],[1,2,2]]),edge_attr=torch.randn(3,4),num_nodes=3,
                orig_nodes=torch.tensor([100,200,300]),time=torch.tensor([time,time+1,time+2],dtype=torch.float64),
                motif_mask=torch.tensor([False,False,True]),y=torch.tensor([0,1,2]))


class ModelTests(unittest.TestCase):
    def test_contrastive_denominator_contains_all_positives(self):
        torch.manual_seed(42)
        first = F.normalize(torch.randn(4,8),dim=1).requires_grad_()
        second = F.normalize(torch.randn(4,8),dim=1).requires_grad_()
        labels = torch.tensor([0,0,1,1])
        criterion = SupConHNM(.2,0)
        value = criterion(first,second,labels)
        z = F.normalize(torch.cat([first,second]),dim=1)
        y = torch.cat([labels,labels])
        sim = z @ z.T / .2
        pos = (y[:,None] == y[None,:]) & ~torch.eye(8,dtype=torch.bool)
        log_prob = sim-torch.logsumexp(sim.masked_fill(torch.eye(8,dtype=torch.bool),-torch.inf),dim=1)[:,None]
        expected = -(log_prob.masked_fill(~pos,0).sum(1)/pos.sum(1)).mean()
        self.assertTrue(torch.allclose(value,expected))
        value.backward()
        self.assertTrue(torch.isfinite(first.grad).all())

    def test_read_before_write_and_five_sources(self):
        model = PaperModel(4,'full',hidden=8).eval()
        g = graph(10)
        _,_,first = model(g)
        _,_,second = model(g)
        self.assertEqual(model.tham.summary()['node_entries'],0)
        self.assertEqual(first['attention'].shape,(3,5))
        self.assertTrue(torch.allclose(first['attention'].sum(1),torch.ones(3)))
        model.commit([first,second])
        state = model.tham.summary()
        self.assertEqual(state['snapshots'],1)
        self.assertEqual(state['node_entries'],3)
        self.assertEqual(state['link_entries'],3)
        self.assertEqual(state['role_entries'],2)
        _,_,packet = model(graph(30))
        self.assertEqual(packet['delta'],(20.0,20.0,20.0))
        with self.assertRaisesRegex(ValueError,'already committed'):
            model.commit([first])

    def test_all_memory_banks_receive_cross_snapshot_gradients(self):
        torch.manual_seed(43)
        model = PaperModel(4,'full',hidden=8)
        _,_,packet = model(graph(10))
        model.commit([packet])
        _,projection,_ = model(graph(30))
        (projection[0,0]+projection[1,1]).backward()
        for name in ['node_gru','link_gru','role_gru']:
            grads = [p.grad for p in getattr(model.tham,name).parameters()]
            self.assertTrue(any(g is not None and torch.count_nonzero(g) for g in grads),name)

    def test_no_tham_has_no_memory_updates(self):
        model = PaperModel(4,'no_tham',hidden=8)
        _,_,packet = model(graph(10))
        self.assertIsNone(packet)
        model.commit([])
        self.assertEqual(model.tham.summary()['snapshots'],0)

    def test_reset_clears_every_memory_and_pair_time(self):
        model = PaperModel(4,'full',hidden=8)
        _,_,packet = model(graph(10))
        model.commit([packet])
        model.reset_memory()
        self.assertTrue(all(value == 0 for value in model.tham.summary().values()))


if __name__ == '__main__':
    unittest.main()
