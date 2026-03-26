from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    ARMAConv,
    ClusterGCNConv,
    GATConv,
    GATv2Conv,
    GCNConv,
    GINConv,
    SAGEConv,
    SuperGATConv,
)


class GCNBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class GATBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.conv3 = GATConv(hidden_dim, output_dim, heads=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class GraphSAGEBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class CAGNGATFusionBaseline(nn.Module):
    """
    Baseline extracted from the user's reference code:
    cagn_conv1 (GAT, 8 heads) -> gat_conv2 (GAT, 4 heads) -> final GAT
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.cagn_conv1 = GATConv(input_dim, hidden_dim, heads=8, dropout=dropout)
        self.gat_conv2 = GATConv(hidden_dim * 8, hidden_dim, heads=4, dropout=dropout)
        self.final_conv = GATConv(hidden_dim * 4, output_dim, heads=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.cagn_conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat_conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.final_conv(x, edge_index)


class MultiScaleGATBaseline(nn.Module):
    """
    Simplified stable version of the MultiScaleGAT baseline in the provided notebook.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.gat1 = GATConv(input_dim, hidden_dim, heads=4, concat=True, dropout=dropout)
        self.gat2 = GATConv(hidden_dim * 4, hidden_dim, heads=2, concat=False, dropout=dropout)
        self.sage = SAGEConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x1 = F.leaky_relu(self.gat1(x, edge_index))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = F.leaky_relu(self.gat2(x1, edge_index))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x3 = F.leaky_relu(self.sage(x2, edge_index))
        x3 = F.dropout(x3, p=self.dropout, training=self.training)
        return self.classifier(torch.cat([x2, x3], dim=1))


class CAGNBaseline(nn.Module):
    """
    Three-layer GAT stack mirroring the CAGN skeleton in the user's code.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.conv3 = GATConv(hidden_dim, output_dim, heads=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class GINBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GINConv(
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        )
        self.conv2 = GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        )
        self.conv3 = GINConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
            )
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class SuperGATBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, heads: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = SuperGATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = SuperGATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.conv3 = SuperGATConv(hidden_dim, output_dim, heads=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class ClusterGCNBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = ClusterGCNConv(input_dim, hidden_dim)
        self.conv2 = ClusterGCNConv(hidden_dim, hidden_dim)
        self.conv3 = ClusterGCNConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class ARMABaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = ARMAConv(input_dim, hidden_dim, num_stacks=2, num_layers=1, dropout=dropout)
        self.conv2 = ARMAConv(hidden_dim, hidden_dim, num_stacks=2, num_layers=1, dropout=dropout)
        self.conv3 = ARMAConv(hidden_dim, output_dim, num_stacks=2, num_layers=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)


class _RelationBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        relation_names: list[str],
        *,
        use_hetero: bool,
        use_gated_fusion: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.relation_names = relation_names
        self.use_hetero = use_hetero
        self.use_gated_fusion = use_gated_fusion
        self.dropout = dropout
        self.out_dim = out_dim

        if use_hetero:
            self.rel_gat = nn.ModuleDict(
                {rel: GATv2Conv(in_dim, out_dim, heads=2, concat=False, dropout=dropout) for rel in relation_names}
            )
            self.rel_sage = nn.ModuleDict(
                {rel: SAGEConv(in_dim, out_dim) for rel in relation_names}
            )
            # Learn relation importance instead of averaging all edge types equally.
            prior = torch.full((len(relation_names),), -1.0)
            if "knn" in relation_names:
                prior[relation_names.index("knn")] = 2.0
            self.rel_gat_logits = nn.Parameter(prior.clone())
            self.rel_sage_logits = nn.Parameter(prior.clone())
        else:
            self.shared_gat = GATv2Conv(in_dim, out_dim, heads=2, concat=False, dropout=dropout)
            self.shared_sage = SAGEConv(in_dim, out_dim)

        if use_gated_fusion:
            self.gate = nn.Sequential(
                nn.Linear(out_dim * 2 + in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, 1),
            )
        else:
            self.alpha = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(out_dim)

    def _aggregate_relations(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None,
        branch: str,
    ) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        rel_indices: list[int] = []

        if self.use_hetero and edge_dict:
            for rel_idx, rel in enumerate(self.relation_names):
                rel_edge = edge_dict.get(rel)
                if rel_edge is None or rel_edge.numel() == 0:
                    continue
                if branch == "gat":
                    out = self.rel_gat[rel](x, rel_edge)
                else:
                    out = self.rel_sage[rel](x, rel_edge)
                outputs.append(out)
                rel_indices.append(rel_idx)
        else:
            if branch == "gat":
                outputs.append(self.shared_gat(x, edge_index))
            else:
                outputs.append(self.shared_sage(x, edge_index))

        if not outputs:
            if branch == "gat":
                return self.shared_gat(x, edge_index) if not self.use_hetero else x.new_zeros((x.size(0), self.out_dim))
            return self.shared_sage(x, edge_index) if not self.use_hetero else x.new_zeros((x.size(0), self.out_dim))

        stacked = torch.stack(outputs, dim=0)
        if not self.use_hetero:
            return stacked.mean(dim=0)

        logits = self.rel_gat_logits if branch == "gat" else self.rel_sage_logits
        idx = torch.tensor(rel_indices, dtype=torch.long, device=stacked.device)
        weights = torch.softmax(logits[idx], dim=0)
        return (stacked * weights.view(-1, 1, 1)).sum(dim=0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        h_gat = F.elu(self._aggregate_relations(x, edge_index, edge_dict, branch="gat"))
        h_sage = F.relu(self._aggregate_relations(x, edge_index, edge_dict, branch="sage"))

        if self.use_gated_fusion:
            gate_input = torch.cat([h_gat, h_sage, x], dim=1)
            g = torch.sigmoid(self.gate(gate_input))  # [N,1]
            h = g * h_gat + (1.0 - g) * h_sage
        else:
            alpha = torch.sigmoid(self.alpha)
            h = alpha * h_gat + (1.0 - alpha) * h_sage

        h = self.norm(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h


@dataclass
class DSTGNNv2Config:
    input_dim: int
    hidden_dim: int
    output_dim: int
    relation_names: tuple[str, ...] = ("knn", "temp", "session")
    use_hetero: bool = True
    use_gated_fusion: bool = True
    use_attention_readout: bool = True
    dropout: float = 0.2


class DSTGNNv2(nn.Module):
    """
    DST-GNN v2:
    - relation-aware message passing (optional)
    - node-wise gated fusion between GATv2 and GraphSAGE branches
    - attention reweighting before classification
    """

    def __init__(self, cfg: DSTGNNv2Config) -> None:
        super().__init__()
        rels = list(cfg.relation_names)
        self.relation_names = rels
        self.use_hetero = cfg.use_hetero
        self.use_gated_fusion = cfg.use_gated_fusion
        self.use_attention_readout = cfg.use_attention_readout

        self.block1 = _RelationBlock(
            cfg.input_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.block2 = _RelationBlock(
            cfg.hidden_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.node_attn = nn.Linear(cfg.hidden_dim, 1)
        # Start as identity (scale=0), then learn if attention helps.
        self.attn_scale = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h1 = self.block1(x, edge_index, edge_dict)
        h2 = self.block2(h1, edge_index, edge_dict)
        return h1 + h2

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.encode(x, edge_index, edge_dict=edge_dict)
        if self.use_attention_readout:
            scores = torch.sigmoid(self.node_attn(h))
            h = h + self.attn_scale * (h * scores)
        return self.classifier(h)


class _TemporalDepthwiseBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.dw_conv_local = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
        )
        self.dw_conv_dilated = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=hidden_dim,
        )
        self.mix = nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [N, H] -> temporal conv over N (node order)
        x = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
        z1 = F.gelu(self.dw_conv_local(x))
        z2 = F.gelu(self.dw_conv_dilated(x))
        z = self.mix(torch.cat([z1, z2], dim=1))
        z = z.squeeze(0).transpose(0, 1)  # [N, H]
        z = self.norm(z)
        return F.dropout(z, p=self.dropout, training=self.training)


@dataclass
class DSTGNNv3Config:
    input_dim: int
    hidden_dim: int
    output_dim: int
    relation_names: tuple[str, ...] = ("knn", "temp", "session")
    use_hetero: bool = True
    use_gated_fusion: bool = True
    use_attention_readout: bool = True
    use_temporal_module: bool = True
    dropout: float = 0.2


class DSTGNNv3(nn.Module):
    """
    DST-GNN v3 (final spatio-temporal version):
    - relation-aware spatial graph encoder
    - explicit temporal depthwise module over ordered nodes
    - adaptive fusion between spatial and temporal streams
    """

    def __init__(self, cfg: DSTGNNv3Config) -> None:
        super().__init__()
        rels = list(cfg.relation_names)
        self.relation_names = rels
        self.use_hetero = cfg.use_hetero
        self.use_gated_fusion = cfg.use_gated_fusion
        self.use_attention_readout = cfg.use_attention_readout
        self.use_temporal_module = cfg.use_temporal_module

        self.block1 = _RelationBlock(
            cfg.input_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.block2 = _RelationBlock(
            cfg.hidden_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )

        self.temporal_block = _TemporalDepthwiseBlock(cfg.hidden_dim, dropout=cfg.dropout)
        self.temporal_gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, 1),
        )
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

        self.node_attn = nn.Linear(cfg.hidden_dim, 1)
        self.attn_scale = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h1 = self.block1(x, edge_index, edge_dict)
        h2 = self.block2(h1, edge_index, edge_dict)
        h = h1 + h2

        if self.use_temporal_module:
            h_temp = self.temporal_block(h)
            gate = torch.sigmoid(self.temporal_gate(torch.cat([h, h_temp], dim=1)))
            # Residual temporal refinement: keep spatial backbone and add temporal correction.
            h = self.temporal_norm(h + gate * h_temp)
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.encode(x, edge_index, edge_dict=edge_dict)
        if self.use_attention_readout:
            scores = torch.sigmoid(self.node_attn(h))
            h = h + self.attn_scale * (h * scores)
        return self.classifier(h)


@dataclass
class DSTGNNv4Config:
    input_dim: int
    hidden_dim: int
    output_dim: int
    relation_names: tuple[str, ...] = ("knn", "temp", "session")
    use_hetero: bool = True
    use_gated_fusion: bool = True
    use_attention_readout: bool = True
    use_temporal_module: bool = True
    use_prototype_head: bool = True
    use_relation_residual: bool = True
    dropout: float = 0.2


class DSTGNNv4(nn.Module):
    """
    DST-GNN v4 (research candidate):
    - relation-aware spatial encoder (heterogeneous or shared)
    - temporal mixer combining BiGRU + temporal convolution
    - prototype metric head to increase minority-class separation
    """

    def __init__(self, cfg: DSTGNNv4Config) -> None:
        super().__init__()
        rels = list(cfg.relation_names)
        self.relation_names = rels
        self.use_hetero = cfg.use_hetero
        self.use_gated_fusion = cfg.use_gated_fusion
        self.use_attention_readout = cfg.use_attention_readout
        self.use_temporal_module = cfg.use_temporal_module
        self.use_prototype_head = cfg.use_prototype_head and cfg.output_dim > 1
        self.use_relation_residual = cfg.use_relation_residual

        self.block1 = _RelationBlock(
            cfg.input_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.block2 = _RelationBlock(
            cfg.hidden_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )

        self.input_residual = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.spatial_norm = nn.LayerNorm(cfg.hidden_dim)

        # Temporal branch over node order (sequence proxy for traffic stream).
        self.temporal_gru = nn.GRU(
            input_size=cfg.hidden_dim,
            hidden_size=max(1, cfg.hidden_dim // 2),
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.temporal_conv = nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, kernel_size=5, padding=2)
        self.temporal_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.temporal_gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)
        self.dropout = cfg.dropout

        self.node_attn = nn.Linear(cfg.hidden_dim, 1)
        self.attn_scale = nn.Parameter(torch.tensor(0.0))

        self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

        if self.use_prototype_head:
            self.prototype_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
            self.prototypes = nn.Parameter(torch.empty(cfg.output_dim, cfg.hidden_dim))
            nn.init.xavier_uniform_(self.prototypes)
            self.prototype_scale = nn.Parameter(torch.tensor(10.0))

    def _temporal_refine(self, h: torch.Tensor) -> torch.Tensor:
        seq = h.unsqueeze(0)  # [1, N, H]
        gru_out, _ = self.temporal_gru(seq)
        gru_out = self.temporal_proj(gru_out.squeeze(0))  # [N, H]

        conv_in = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
        conv_out = self.temporal_conv(conv_in).squeeze(0).transpose(0, 1)  # [N, H]
        t = F.gelu(gru_out + conv_out)
        gate = torch.sigmoid(self.temporal_gate(torch.cat([h, t], dim=1)))
        h = self.temporal_norm(h + gate * t)
        return F.dropout(h, p=self.dropout, training=self.training)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h1 = self.block1(x, edge_index, edge_dict)
        h2 = self.block2(h1, edge_index, edge_dict)
        h = h1 + h2
        if self.use_relation_residual:
            h = self.spatial_norm(h + self.input_residual(x))
        else:
            h = self.spatial_norm(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        if self.use_temporal_module:
            h = self._temporal_refine(h)
        return h

    def _prototype_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_proj = self.prototype_proj(h)
        h_norm = F.normalize(h_proj, p=2, dim=1)
        p_norm = F.normalize(self.prototypes, p=2, dim=1)
        return self.prototype_scale * (h_norm @ p_norm.t())

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.encode(x, edge_index, edge_dict=edge_dict)
        if self.use_attention_readout:
            scores = torch.sigmoid(self.node_attn(h))
            h = h + self.attn_scale * (h * scores)
        logits = self.classifier(h)
        if self.use_prototype_head:
            logits = logits + self._prototype_logits(h)
        return logits


@dataclass
class DSTGNNv5Config:
    input_dim: int
    hidden_dim: int
    output_dim: int
    relation_names: tuple[str, ...] = ("knn", "temp", "session")
    use_hetero: bool = True
    use_gated_fusion: bool = True
    use_attention_readout: bool = True
    use_temporal_module: bool = True
    use_hierarchical_fusion: bool = True
    use_prototype_head: bool = True
    use_relation_residual: bool = True
    use_tabular_shortcut: bool = True
    dropout: float = 0.2


class DSTGNNv5(nn.Module):
    """
    DST-GNN v5:
    - deeper relation-aware spatial encoder (3 stages)
    - hierarchical layer fusion (learned contribution per stage)
    - multi-scale temporal mixer (BiGRU + short/long temporal conv)
    - optional prototype metric head for multiclass separation
    """

    def __init__(self, cfg: DSTGNNv5Config) -> None:
        super().__init__()
        rels = list(cfg.relation_names)
        self.relation_names = rels
        self.use_attention_readout = cfg.use_attention_readout
        self.use_temporal_module = cfg.use_temporal_module
        self.use_hierarchical_fusion = cfg.use_hierarchical_fusion
        self.use_prototype_head = cfg.use_prototype_head and cfg.output_dim > 1
        self.use_relation_residual = cfg.use_relation_residual
        self.use_tabular_shortcut = cfg.use_tabular_shortcut
        self.dropout = cfg.dropout

        self.block1 = _RelationBlock(
            cfg.input_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.block2 = _RelationBlock(
            cfg.hidden_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )
        self.block3 = _RelationBlock(
            cfg.hidden_dim,
            cfg.hidden_dim,
            rels,
            use_hetero=cfg.use_hetero,
            use_gated_fusion=cfg.use_gated_fusion,
            dropout=cfg.dropout,
        )

        self.input_residual = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.spatial_norm = nn.LayerNorm(cfg.hidden_dim)
        self.layer_fusion_logits = nn.Parameter(torch.zeros(3))

        self.temporal_gru = nn.GRU(
            input_size=cfg.hidden_dim,
            hidden_size=max(1, cfg.hidden_dim // 2),
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.temporal_gru_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.temporal_conv_short = nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, kernel_size=3, padding=1)
        self.temporal_conv_long = nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, kernel_size=9, padding=4)
        self.temporal_mix = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 3, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.temporal_gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

        self.node_attn = nn.Linear(cfg.hidden_dim, 1)
        self.attn_scale = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)
        if self.use_tabular_shortcut:
            self.tabular_shortcut = nn.Sequential(
                nn.Linear(cfg.input_dim, cfg.hidden_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden_dim, cfg.output_dim),
            )
            # Learned blend between graph logits and tabular shortcut logits.
            self.shortcut_gate_logit = nn.Parameter(torch.tensor(0.0))

        if self.use_prototype_head:
            self.prototype_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
            self.prototypes = nn.Parameter(torch.empty(cfg.output_dim, cfg.hidden_dim))
            nn.init.xavier_uniform_(self.prototypes)
            self.prototype_scale = nn.Parameter(torch.tensor(10.0))

    def _multi_scale_temporal(self, h: torch.Tensor) -> torch.Tensor:
        seq = h.unsqueeze(0)  # [1, N, H]
        gru_out, _ = self.temporal_gru(seq)
        gru_out = self.temporal_gru_proj(gru_out.squeeze(0))  # [N, H]

        conv_in = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
        conv_short = F.gelu(self.temporal_conv_short(conv_in)).squeeze(0).transpose(0, 1)
        conv_long = F.gelu(self.temporal_conv_long(conv_in)).squeeze(0).transpose(0, 1)

        temporal = self.temporal_mix(torch.cat([gru_out, conv_short, conv_long], dim=1))
        gate = torch.sigmoid(self.temporal_gate(torch.cat([h, temporal], dim=1)))
        h = self.temporal_norm(h + gate * temporal)
        return F.dropout(h, p=self.dropout, training=self.training)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h1 = self.block1(x, edge_index, edge_dict)
        h2 = self.block2(h1, edge_index, edge_dict)
        h3 = self.block3(h2, edge_index, edge_dict)

        if self.use_hierarchical_fusion:
            w = torch.softmax(self.layer_fusion_logits, dim=0)
            h = w[0] * h1 + w[1] * h2 + w[2] * h3
        else:
            h = h1 + h2 + h3

        if self.use_relation_residual:
            h = self.spatial_norm(h + self.input_residual(x))
        else:
            h = self.spatial_norm(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        if self.use_temporal_module:
            h = self._multi_scale_temporal(h)
        return h

    def _prototype_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_proj = self.prototype_proj(h)
        h_norm = F.normalize(h_proj, p=2, dim=1)
        p_norm = F.normalize(self.prototypes, p=2, dim=1)
        return self.prototype_scale * (h_norm @ p_norm.t())

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.encode(x, edge_index, edge_dict=edge_dict)
        if self.use_attention_readout:
            scores = torch.sigmoid(self.node_attn(h))
            h = h + self.attn_scale * (h * scores)
        logits = self.classifier(h)
        if self.use_tabular_shortcut:
            g = torch.sigmoid(self.shortcut_gate_logit)
            logits = (1.0 - g) * logits + g * self.tabular_shortcut(x)
        if self.use_prototype_head:
            logits = logits + self._prototype_logits(h)
        return logits


def build_model(
    model_name: str,
    *,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dst_cfg_overrides: dict[str, object] | None = None,
) -> nn.Module:
    key = model_name.lower()
    if key == "gcn":
        return GCNBaseline(input_dim, hidden_dim, output_dim)
    if key == "gat":
        return GATBaseline(input_dim, hidden_dim, output_dim)
    if key == "graphsage":
        return GraphSAGEBaseline(input_dim, hidden_dim, output_dim)
    if key in {"cagn_fusion", "cagn_gat_fusion"}:
        return CAGNGATFusionBaseline(input_dim, hidden_dim, output_dim)
    if key in {"multiscale_gat", "multiscalegat"}:
        return MultiScaleGATBaseline(input_dim, hidden_dim, output_dim)
    if key == "cagn":
        return CAGNBaseline(input_dim, hidden_dim, output_dim)
    if key == "gin":
        return GINBaseline(input_dim, hidden_dim, output_dim)
    if key == "supergat":
        return SuperGATBaseline(input_dim, hidden_dim, output_dim)
    if key == "clustergcn":
        return ClusterGCNBaseline(input_dim, hidden_dim, output_dim)
    if key == "arma":
        return ARMABaseline(input_dim, hidden_dim, output_dim)
    if key in {"dstgnn_proposed", "proposed_stgformer"}:
        cfg = DSTGNNv5Config(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
        if dst_cfg_overrides:
            for k, v in dst_cfg_overrides.items():
                if not hasattr(cfg, k):
                    raise ValueError(f"Invalid DSTGNNv5Config key: {k}")
                setattr(cfg, k, v)
        return DSTGNNv5(cfg)

    raise ValueError(f"Unsupported model name: {model_name}")
