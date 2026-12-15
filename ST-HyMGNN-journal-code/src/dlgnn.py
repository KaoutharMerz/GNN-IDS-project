from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv
from torch_geometric.utils import dropout_edge

class GCNIIEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 50,
        num_layers: int = 10,
        alpha: float = 0.1,
        theta: float = 0.5,
        dropout: float = 0.1,
        drop_edge: float = 0.1,
    ):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [
                GCN2Conv(
                    hidden,
                    alpha=alpha,
                    theta=theta,
                    layer=l + 1,
                    shared_weights=True,
                    normalize=True,
                )
                for l in range(num_layers)
            ]
        )
        self.dropout = dropout
        self.drop_edge = drop_edge

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:

        if self.training and self.drop_edge > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.drop_edge)

        x = F.dropout(x, self.dropout, training=self.training)
        x = x_0 = F.relu(self.lin_in(x))
        for conv in self.convs:
            x = F.dropout(x, self.dropout, training=self.training)
            x = F.relu(conv(x, x_0, edge_index))
        return x

class GCNIIGRUCell(nn.Module):
    def __init__(self, channels: int, alpha: float = 0.1, theta: float = 0.5, layer: int = 1):
        super().__init__()

        def gconv():
            return GCN2Conv(channels, alpha=alpha, theta=theta, layer=layer,
                            shared_weights=True, normalize=True)

        self.z_x, self.z_h = gconv(), gconv()
        self.r_x, self.r_h = gconv(), gconv()
        self.h_x, self.h_h = gconv(), gconv()

    def forward(self, x, h, edge_index, x0, h0):

        z = torch.sigmoid(self.z_x(x, x0, edge_index) + self.z_h(h, h0, edge_index))
        r = torch.sigmoid(self.r_x(x, x0, edge_index) + self.r_h(h, h0, edge_index))
        rh = r * h
        h_tilde = torch.tanh(self.h_x(x, x0, edge_index) + self.h_h(rh, h0, edge_index))
        h_new = z * h + (1.0 - z) * h_tilde
        return h_new

class DLGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden: int = 50,
        gcnii_layers: int = 10,
        gru_layers: int = 2,
        alpha: float = 0.1,
        theta: float = 0.5,
        dropout: float = 0.1,
        drop_edge: float = 0.1,
    ):
        super().__init__()
        self.spatial = GCNIIEncoder(in_dim, hidden, gcnii_layers,
                                    alpha, theta, dropout, drop_edge)
        self.gru_cells = nn.ModuleList(
            [GCNIIGRUCell(hidden, alpha, theta, layer=l + 1) for l in range(gru_layers)]
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.hidden = hidden

    def forward(self, snapshots: list) -> list:

        spatials = [self.spatial(s.x, s.edge_index) for s in snapshots]

        h_states = [None] * len(self.gru_cells)
        outputs = []
        for t, s in enumerate(snapshots):
            x = spatials[t]
            for li, cell in enumerate(self.gru_cells):

                if h_states[li] is None or h_states[li].size(0) != x.size(0):
                    h_states[li] = torch.zeros_like(x)
                h_states[li] = cell(x, h_states[li], s.edge_index, x0=x, h0=h_states[li])
                x = h_states[li]
            outputs.append(self.classifier(x))
        return outputs

def semisupervised_loss(logits_list, snapshots, class_weights=None):

    all_logits, all_targets = [], []
    for logits, s in zip(logits_list, snapshots):
        mask = s.is_labeled
        if mask.any():
            all_logits.append(logits[mask])
            all_targets.append(s.y[mask])
    if not all_logits:
        return torch.tensor(0.0, requires_grad=True)
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    return F.cross_entropy(logits, targets, weight=class_weights)

if __name__ == "__main__":

    from torch_geometric.data import Data

    torch.manual_seed(0)
    IN_DIM, NUM_CLASSES, N_NODES = 43, 6, 200
    model = DLGNN(in_dim=IN_DIM, num_classes=NUM_CLASSES)

    snaps = []
    for _ in range(4):
        x = torch.randn(N_NODES, IN_DIM)
        ei = torch.randint(0, N_NODES, (2, 800))
        d = Data(x=x, edge_index=ei)
        d.y = torch.randint(0, NUM_CLASSES, (N_NODES,))
        d.is_labeled = torch.rand(N_NODES) < 0.30
        snaps.append(d)

    out = model(snaps)
    loss = semisupervised_loss(out, snaps)
    loss.backward()
    print("snapshots:", len(out), "| logits shape:", out[0].shape, "| loss:", float(loss))
