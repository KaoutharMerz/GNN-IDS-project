"""
DLGNN — Dynamic Line Graph Neural Network for Intrusion Detection
Re-implementation from:
    Duan, Lv, Wang, Feng, "Application of a Dynamic Line Graph Neural Network
    for Intrusion Detection With Semisupervised Learning", IEEE TIFS, 2023.

SCOPE OF THIS FILE
------------------
This is the MODEL only. It assumes preprocessing already turned each temporal
snapshot into a LINE GRAPH where:
    - each network flow  -> one node
    - node features      -> the NetFlow statistics of that flow (43 for V2)
    - node label         -> the flow's class (benign / attack type)
    - two flows that share an IP -> connected by an edge in the line graph

The model has 3 blocks (paper sections III.C / III.D / III.E):
    1) GCNIIEncoder   : spatial features per snapshot      (Algorithm 1, eq. 2)
    2) GCNIIGRUCell   : spatiotemporal fusion across time  (Algorithm 2, eq. 4-7)
    3) classifier     : semi-supervised node classification (eq. 8)

FAITHFULNESS NOTES  (places where the paper is ambiguous are marked [PAPER?])
    - GCNII alpha/theta are not given exactly in Table III. We use the standard
      GCNII defaults (alpha=0.1, theta=0.5). Tune if needed.
    - The paper shares GCNII weights across groups of 5 consecutive snapshots.
      Here the spatial encoder is shared across ALL snapshots (a common, simpler
      and slightly more aggressive choice). [PAPER?]
    - The GCNII initial-residual anchor (x_0) inside the GRU gates is not made
      explicit in the paper. We anchor each conv on its own input. [PAPER?]
    - DropEdge is applied during propagation (paper uses DropEdge [51]).

Tested logic against PyTorch Geometric >= 2.3 (uses `dropout_edge`; for older
PyG replace it with `dropout_adj`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv
from torch_geometric.utils import dropout_edge


# ---------------------------------------------------------------------------
# Block 1 — Spatial encoder (Algorithm 1)
# Eq. (2):  X^{l+1} = ((1-a) P_hat X^l + a X^0) ((1-b) I + b Theta^l)
# PyG's GCN2Conv implements exactly this; it needs the initial features x_0.
# ---------------------------------------------------------------------------
class GCNIIEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 50,          # Table III: 50-dim hidden units
        num_layers: int = 10,      # Table III: 10 GCNII layers
        alpha: float = 0.1,        # initial residual strength
        theta: float = 0.5,        # identity mapping strength (lambda)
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
                    layer=l + 1,            # used to compute beta_l = log(theta/l + 1)
                    shared_weights=True,
                    normalize=True,
                )
                for l in range(num_layers)
            ]
        )
        self.dropout = dropout
        self.drop_edge = drop_edge

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # DropEdge (Algorithm 3, line 4)
        if self.training and self.drop_edge > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.drop_edge)

        x = F.dropout(x, self.dropout, training=self.training)
        x = x_0 = F.relu(self.lin_in(x))           # X^0 = initial residual anchor
        for conv in self.convs:
            x = F.dropout(x, self.dropout, training=self.training)
            x = F.relu(conv(x, x_0, edge_index))
        return x                                   # edge (flow) embeddings X^{(l)}


# ---------------------------------------------------------------------------
# Block 2 — GCNII-GRU cell (eqs. 4-7)
# A GRU where every weight multiply is replaced by a graph convolution.
# ---------------------------------------------------------------------------
class GCNIIGRUCell(nn.Module):
    def __init__(self, channels: int, alpha: float = 0.1, theta: float = 0.5, layer: int = 1):
        super().__init__()

        def gconv():
            return GCN2Conv(channels, alpha=alpha, theta=theta, layer=layer,
                            shared_weights=True, normalize=True)

        # one graph conv on the input x and one on the previous hidden h, per gate
        self.z_x, self.z_h = gconv(), gconv()      # update gate
        self.r_x, self.r_h = gconv(), gconv()      # reset gate
        self.h_x, self.h_h = gconv(), gconv()      # candidate state

    def forward(self, x, h, edge_index, x0, h0):
        # [PAPER?] x0 / h0 are the GCNII initial-residual anchors.
        z = torch.sigmoid(self.z_x(x, x0, edge_index) + self.z_h(h, h0, edge_index))   # eq.4
        r = torch.sigmoid(self.r_x(x, x0, edge_index) + self.r_h(h, h0, edge_index))   # eq.5
        rh = r * h
        h_tilde = torch.tanh(self.h_x(x, x0, edge_index) + self.h_h(rh, h0, edge_index))  # eq.6
        h_new = z * h + (1.0 - z) * h_tilde                                            # eq.7
        return h_new


# ---------------------------------------------------------------------------
# Block 3 — Full DLGNN
# ---------------------------------------------------------------------------
class DLGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden: int = 50,
        gcnii_layers: int = 10,    # Table III
        gru_layers: int = 2,       # Table III: 2 GCNII-GRU layers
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
        """
        snapshots : list of PyG `Data`, one per time slice (each is a LINE GRAPH).
                    Each must expose `.x` (flow features) and `.edge_index`.
        returns   : list of logits tensors, one per snapshot, aligned to its nodes.
        """
        # spatial features per snapshot (Algorithm 1)
        spatials = [self.spatial(s.x, s.edge_index) for s in snapshots]

        # temporal fusion through stacked GCNII-GRU cells (Algorithm 2)
        h_states = [None] * len(self.gru_cells)    # H_0 = 0 (Algorithm 2, line 1)
        outputs = []
        for t, s in enumerate(snapshots):
            x = spatials[t]
            for li, cell in enumerate(self.gru_cells):
                # Real traffic snapshots usually contain different flow sets, so
                # their line graphs can have different numbers of flow-nodes.
                # The paper's placeholder mechanism can keep temporal tensors
                # aligned; our no-placeholder reproduction resets the recurrent
                # state when the node count changes instead of padding unrelated
                # flow identities.
                if h_states[li] is None or h_states[li].size(0) != x.size(0):
                    h_states[li] = torch.zeros_like(x)
                h_states[li] = cell(x, h_states[li], s.edge_index, x0=x, h0=h_states[li])
                x = h_states[li]
            outputs.append(self.classifier(x))     # logits per flow-node
        return outputs


# ---------------------------------------------------------------------------
# Semi-supervised loss (eq. 8): cross-entropy on LABELED nodes only.
# `is_labeled` is the 30% mask decided once in the canonical preprocessing.
# ---------------------------------------------------------------------------
def semisupervised_loss(logits_list, snapshots, class_weights=None):
    """
    logits_list : output of DLGNN.forward
    snapshots   : same list; each Data must have `.y` and `.is_labeled` (bool)
                  (and `.split == train` for the training pass)
    class_weights : optional tensor for imbalanced data (focal loss is an
                    alternative the paper uses for NF-BoT-IoT-V2).
    """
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
    # tiny smoke test on random line-graph snapshots
    from torch_geometric.data import Data

    torch.manual_seed(0)
    IN_DIM, NUM_CLASSES, N_NODES = 43, 6, 200
    model = DLGNN(in_dim=IN_DIM, num_classes=NUM_CLASSES)

    snaps = []
    for _ in range(4):  # 4 time slices
        x = torch.randn(N_NODES, IN_DIM)
        ei = torch.randint(0, N_NODES, (2, 800))
        d = Data(x=x, edge_index=ei)
        d.y = torch.randint(0, NUM_CLASSES, (N_NODES,))
        d.is_labeled = torch.rand(N_NODES) < 0.30      # 30% labeled
        snaps.append(d)

    out = model(snaps)
    loss = semisupervised_loss(out, snaps)
    loss.backward()
    print("snapshots:", len(out), "| logits shape:", out[0].shape, "| loss:", float(loss))
