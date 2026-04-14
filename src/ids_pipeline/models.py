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
        self.contrastive_proj = nn.Linear(hidden_dim, hidden_dim)
        self.contrastive_loss_weight = 0.5
        self.dropout = dropout

    def _encode_multiscale(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        apply_dropout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = F.leaky_relu(self.gat1(x, edge_index))
        if apply_dropout:
            x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = F.leaky_relu(self.gat2(x1, edge_index))
        if apply_dropout:
            x2 = F.dropout(x2, p=self.dropout, training=self.training)
        x3 = F.leaky_relu(self.sage(x2, edge_index))
        if apply_dropout:
            x3 = F.dropout(x3, p=self.dropout, training=self.training)
        return x2, x3

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x2, x3 = self._encode_multiscale(x, edge_index, apply_dropout=True)
        return self.classifier(torch.cat([x2, x3], dim=1))

    @staticmethod
    def _reference_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
        if z.ndim == 1:
            z = z.unsqueeze(1)
        labels = labels.view(-1)
        norm_z = F.normalize(z, p=2, dim=1)
        sim_matrix = torch.mm(norm_z, norm_z.t())
        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        neg_mask = 1.0 - pos_mask
        pos_loss = (1.0 - sim_matrix) * pos_mask
        neg_loss = F.relu(sim_matrix - margin) * neg_mask
        return (pos_loss + neg_loss).mean()

    def reference_aux_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None,
        labels: torch.Tensor,
        *,
        logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Mirrors reference idea for MultiScaleGAT: cls + 0.5 * contrastive.
        _, x3 = self._encode_multiscale(x, edge_index, apply_dropout=False)
        z = self.contrastive_proj(x3)
        contrast = self._reference_contrastive_loss(z, labels, margin=2.0)
        return self.contrastive_loss_weight * contrast


class CAGNBaseline(nn.Module):
    """
    Three-layer GAT stack mirroring the CAGN skeleton in the user's code.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.conv3 = GATConv(hidden_dim, output_dim, heads=1, dropout=dropout)
        self.contrastive_loss_weight = 0.5
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_dict: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv3(x, edge_index)

    @staticmethod
    def _reference_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
        if z.ndim == 1:
            z = z.unsqueeze(1)
        labels = labels.view(-1)
        norm_z = F.normalize(z, p=2, dim=1)
        sim_matrix = torch.mm(norm_z, norm_z.t())
        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        neg_mask = 1.0 - pos_mask
        pos_loss = (1.0 - sim_matrix) * pos_mask
        neg_loss = F.relu(sim_matrix - margin) * neg_mask
        return (pos_loss + neg_loss).mean()

    def reference_aux_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None,
        labels: torch.Tensor,
        *,
        logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Mirrors reference idea for CAGN: cls + 0.5 * contrastive.
        if logits is None:
            logits = self.forward(x, edge_index, edge_dict=edge_dict)
        contrast = self._reference_contrastive_loss(logits, labels, margin=1.0)
        return self.contrastive_loss_weight * contrast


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
        # Match the reference notebook setup (deeper ARMA stacks).
        self.conv1 = ARMAConv(input_dim, hidden_dim, num_stacks=3, num_layers=2, dropout=dropout)
        self.conv2 = ARMAConv(hidden_dim, hidden_dim, num_stacks=3, num_layers=2, dropout=dropout)
        self.conv3 = ARMAConv(hidden_dim, output_dim, num_stacks=3, num_layers=2, dropout=dropout)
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


# @dataclass
# class DSTGNNv2Config:
#     input_dim: int
#     hidden_dim: int
#     output_dim: int
#     relation_names: tuple[str, ...] = ("knn", "temp", "session")
#     use_hetero: bool = True
#     use_gated_fusion: bool = True
#     use_attention_readout: bool = True
#     dropout: float = 0.2


# class DSTGNNv2(nn.Module):
#     """
#     DST-GNN v2:
#     - relation-aware message passing (optional)
#     - node-wise gated fusion between GATv2 and GraphSAGE branches
#     - attention reweighting before classification
#     """

#     def __init__(self, cfg: DSTGNNv2Config) -> None:
#         super().__init__()
#         rels = list(cfg.relation_names)
#         self.relation_names = rels
#         self.use_hetero = cfg.use_hetero
#         self.use_gated_fusion = cfg.use_gated_fusion
#         self.use_attention_readout = cfg.use_attention_readout

#         self.block1 = _RelationBlock(
#             cfg.input_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )
#         self.block2 = _RelationBlock(
#             cfg.hidden_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )
#         self.node_attn = nn.Linear(cfg.hidden_dim, 1)
#         # Start as identity (scale=0), then learn if attention helps.
#         self.attn_scale = nn.Parameter(torch.tensor(0.0))
#         self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

#     def encode(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h1 = self.block1(x, edge_index, edge_dict)
#         h2 = self.block2(h1, edge_index, edge_dict)
#         return h1 + h2

#     def forward(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h = self.encode(x, edge_index, edge_dict=edge_dict)
#         if self.use_attention_readout:
#             scores = torch.sigmoid(self.node_attn(h))
#             h = h + self.attn_scale * (h * scores)
#         return self.classifier(h)


# class _TemporalDepthwiseBlock(nn.Module):
#     def __init__(self, hidden_dim: int, dropout: float) -> None:
#         super().__init__()
#         self.dw_conv_local = nn.Conv1d(
#             hidden_dim,
#             hidden_dim,
#             kernel_size=3,
#             padding=1,
#             groups=hidden_dim,
#         )
#         self.dw_conv_dilated = nn.Conv1d(
#             hidden_dim,
#             hidden_dim,
#             kernel_size=3,
#             padding=2,
#             dilation=2,
#             groups=hidden_dim,
#         )
#         self.mix = nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=1)
#         self.norm = nn.LayerNorm(hidden_dim)
#         self.dropout = dropout

#     def forward(self, h: torch.Tensor) -> torch.Tensor:
#         # h: [N, H] -> temporal conv over N (node order)
#         x = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
#         z1 = F.gelu(self.dw_conv_local(x))
#         z2 = F.gelu(self.dw_conv_dilated(x))
#         z = self.mix(torch.cat([z1, z2], dim=1))
#         z = z.squeeze(0).transpose(0, 1)  # [N, H]
#         z = self.norm(z)
#         return F.dropout(z, p=self.dropout, training=self.training)


# @dataclass
# class DSTGNNv3Config:
#     input_dim: int
#     hidden_dim: int
#     output_dim: int
#     relation_names: tuple[str, ...] = ("knn", "temp", "session")
#     use_hetero: bool = True
#     use_gated_fusion: bool = True
#     use_attention_readout: bool = True
#     use_temporal_module: bool = True
#     dropout: float = 0.2


# class DSTGNNv3(nn.Module):
#     """
#     DST-GNN v3 (final spatio-temporal version):
#     - relation-aware spatial graph encoder
#     - explicit temporal depthwise module over ordered nodes
#     - adaptive fusion between spatial and temporal streams
#     """

#     def __init__(self, cfg: DSTGNNv3Config) -> None:
#         super().__init__()
#         rels = list(cfg.relation_names)
#         self.relation_names = rels
#         self.use_hetero = cfg.use_hetero
#         self.use_gated_fusion = cfg.use_gated_fusion
#         self.use_attention_readout = cfg.use_attention_readout
#         self.use_temporal_module = cfg.use_temporal_module

#         self.block1 = _RelationBlock(
#             cfg.input_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )
#         self.block2 = _RelationBlock(
#             cfg.hidden_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )

#         self.temporal_block = _TemporalDepthwiseBlock(cfg.hidden_dim, dropout=cfg.dropout)
#         self.temporal_gate = nn.Sequential(
#             nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
#             nn.ReLU(),
#             nn.Linear(cfg.hidden_dim, 1),
#         )
#         self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

#         self.node_attn = nn.Linear(cfg.hidden_dim, 1)
#         self.attn_scale = nn.Parameter(torch.tensor(0.0))
#         self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

#     def encode(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h1 = self.block1(x, edge_index, edge_dict)
#         h2 = self.block2(h1, edge_index, edge_dict)
#         h = h1 + h2

#         if self.use_temporal_module:
#             h_temp = self.temporal_block(h)
#             gate = torch.sigmoid(self.temporal_gate(torch.cat([h, h_temp], dim=1)))
#             # Residual temporal refinement: keep spatial backbone and add temporal correction.
#             h = self.temporal_norm(h + gate * h_temp)
#         return h

#     def forward(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h = self.encode(x, edge_index, edge_dict=edge_dict)
#         if self.use_attention_readout:
#             scores = torch.sigmoid(self.node_attn(h))
#             h = h + self.attn_scale * (h * scores)
#         return self.classifier(h)


# @dataclass
# class DSTGNNv4Config:
#     input_dim: int
#     hidden_dim: int
#     output_dim: int
#     relation_names: tuple[str, ...] = ("knn", "temp", "session")
#     use_hetero: bool = True
#     use_gated_fusion: bool = True
#     use_attention_readout: bool = True
#     use_temporal_module: bool = True
#     use_prototype_head: bool = True
#     use_relation_residual: bool = True
#     dropout: float = 0.2


# class DSTGNNv4(nn.Module):
#     """
#     DST-GNN v4 (research candidate):
#     - relation-aware spatial encoder (heterogeneous or shared)
#     - temporal mixer combining BiGRU + temporal convolution
#     - prototype metric head to increase minority-class separation
#     """

#     def __init__(self, cfg: DSTGNNv4Config) -> None:
#         super().__init__()
#         rels = list(cfg.relation_names)
#         self.relation_names = rels
#         self.use_hetero = cfg.use_hetero
#         self.use_gated_fusion = cfg.use_gated_fusion
#         self.use_attention_readout = cfg.use_attention_readout
#         self.use_temporal_module = cfg.use_temporal_module
#         self.use_prototype_head = cfg.use_prototype_head and cfg.output_dim > 1
#         self.use_relation_residual = cfg.use_relation_residual

#         self.block1 = _RelationBlock(
#             cfg.input_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )
#         self.block2 = _RelationBlock(
#             cfg.hidden_dim,
#             cfg.hidden_dim,
#             rels,
#             use_hetero=cfg.use_hetero,
#             use_gated_fusion=cfg.use_gated_fusion,
#             dropout=cfg.dropout,
#         )

#         self.input_residual = nn.Linear(cfg.input_dim, cfg.hidden_dim)
#         self.spatial_norm = nn.LayerNorm(cfg.hidden_dim)

#         # Temporal branch over node order (sequence proxy for traffic stream).
#         self.temporal_gru = nn.GRU(
#             input_size=cfg.hidden_dim,
#             hidden_size=max(1, cfg.hidden_dim // 2),
#             num_layers=1,
#             batch_first=True,
#             bidirectional=True,
#         )
#         self.temporal_conv = nn.Conv1d(cfg.hidden_dim, cfg.hidden_dim, kernel_size=5, padding=2)
#         self.temporal_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
#         self.temporal_gate = nn.Sequential(
#             nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
#             nn.GELU(),
#             nn.Linear(cfg.hidden_dim, 1),
#         )
#         self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)
#         self.dropout = cfg.dropout

#         self.node_attn = nn.Linear(cfg.hidden_dim, 1)
#         self.attn_scale = nn.Parameter(torch.tensor(0.0))

#         self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)

#         if self.use_prototype_head:
#             self.prototype_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
#             self.prototypes = nn.Parameter(torch.empty(cfg.output_dim, cfg.hidden_dim))
#             nn.init.xavier_uniform_(self.prototypes)
#             self.prototype_scale = nn.Parameter(torch.tensor(10.0))

#     def _temporal_refine(self, h: torch.Tensor) -> torch.Tensor:
#         seq = h.unsqueeze(0)  # [1, N, H]
#         gru_out, _ = self.temporal_gru(seq)
#         gru_out = self.temporal_proj(gru_out.squeeze(0))  # [N, H]

#         conv_in = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
#         conv_out = self.temporal_conv(conv_in).squeeze(0).transpose(0, 1)  # [N, H]
#         t = F.gelu(gru_out + conv_out)
#         gate = torch.sigmoid(self.temporal_gate(torch.cat([h, t], dim=1)))
#         h = self.temporal_norm(h + gate * t)
#         return F.dropout(h, p=self.dropout, training=self.training)

#     def encode(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h1 = self.block1(x, edge_index, edge_dict)
#         h2 = self.block2(h1, edge_index, edge_dict)
#         h = h1 + h2
#         if self.use_relation_residual:
#             h = self.spatial_norm(h + self.input_residual(x))
#         else:
#             h = self.spatial_norm(h)
#         h = F.dropout(h, p=self.dropout, training=self.training)
#         if self.use_temporal_module:
#             h = self._temporal_refine(h)
#         return h

#     def _prototype_logits(self, h: torch.Tensor) -> torch.Tensor:
#         h_proj = self.prototype_proj(h)
#         h_norm = F.normalize(h_proj, p=2, dim=1)
#         p_norm = F.normalize(self.prototypes, p=2, dim=1)
#         return self.prototype_scale * (h_norm @ p_norm.t())

#     def forward(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_dict: dict[str, torch.Tensor] | None = None,
#     ) -> torch.Tensor:
#         h = self.encode(x, edge_index, edge_dict=edge_dict)
#         if self.use_attention_readout:
#             scores = torch.sigmoid(self.node_attn(h))
#             h = h + self.attn_scale * (h * scores)
#         logits = self.classifier(h)
#         if self.use_prototype_head:
#             logits = logits + self._prototype_logits(h)
#         return logits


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
    use_confidence_temporal_bypass: bool = True
    confidence_detach: bool = True
    temporal_confidence_target: float = 0.70
    temporal_confidence_slope_init: float = 8.0
    temporal_confidence_min_scale: float = 0.20
    temporal_distill_weight: float = 0.00
    temporal_distill_temperature: float = 2.0
    temporal_positive_gain_weight: float = 0.00
    temporal_positive_gain_margin: float = 0.02
    aux_supervision_weight: float = 0.10
    aux_temporal_weight: float = 0.10
    aux_prototype_weight: float = 0.05
    min_module_strength: float = 0.25
    strength_reg_weight: float = 0.20
    hierarchy_entropy_weight: float = 0.02
    temporal_strength_init: float = -1.2
    prototype_strength_init: float = -1.5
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
        self.use_confidence_temporal_bypass = cfg.use_confidence_temporal_bypass and cfg.use_temporal_module
        self.confidence_detach = cfg.confidence_detach
        self.temporal_confidence_min_scale = float(cfg.temporal_confidence_min_scale)
        self.temporal_distill_weight = cfg.temporal_distill_weight
        self.temporal_distill_temperature = cfg.temporal_distill_temperature
        self.temporal_positive_gain_weight = cfg.temporal_positive_gain_weight
        self.temporal_positive_gain_margin = cfg.temporal_positive_gain_margin
        self.dropout = cfg.dropout
        self.aux_supervision_weight = cfg.aux_supervision_weight
        self.aux_temporal_weight = cfg.aux_temporal_weight
        self.aux_prototype_weight = cfg.aux_prototype_weight
        self.min_module_strength = cfg.min_module_strength
        self.strength_reg_weight = cfg.strength_reg_weight
        self.hierarchy_entropy_weight = cfg.hierarchy_entropy_weight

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
        # Dataset-adaptive global strength for temporal refinement.
        self.temporal_strength_logit = nn.Parameter(torch.tensor(cfg.temporal_strength_init))
        self.temporal_confidence_target = nn.Parameter(torch.tensor(float(cfg.temporal_confidence_target)))
        self.temporal_confidence_slope = nn.Parameter(torch.tensor(float(cfg.temporal_confidence_slope_init)))
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

        self.node_attn = nn.Linear(cfg.hidden_dim, 1)
        self.attn_scale = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.output_dim)
        self.spatial_aux_head = nn.Linear(cfg.hidden_dim, cfg.output_dim)
        self.temporal_aux_head = nn.Linear(cfg.hidden_dim, cfg.output_dim)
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
            # Keep prototype head as soft auxiliary signal unless the model learns otherwise.
            self.prototype_gate_logit = nn.Parameter(torch.tensor(cfg.prototype_strength_init))
        self._forward_cache: dict[str, torch.Tensor | None] | None = None

    def _multi_scale_temporal(
        self,
        h: torch.Tensor,
        *,
        confidence_scale: torch.Tensor | None = None,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seq = h.unsqueeze(0)  # [1, N, H]
        gru_out, _ = self.temporal_gru(seq)
        gru_out = self.temporal_gru_proj(gru_out.squeeze(0))  # [N, H]

        conv_in = h.transpose(0, 1).unsqueeze(0)  # [1, H, N]
        conv_short = F.gelu(self.temporal_conv_short(conv_in)).squeeze(0).transpose(0, 1)
        conv_long = F.gelu(self.temporal_conv_long(conv_in)).squeeze(0).transpose(0, 1)

        temporal = self.temporal_mix(torch.cat([gru_out, conv_short, conv_long], dim=1))
        node_gate = torch.sigmoid(self.temporal_gate(torch.cat([h, temporal], dim=1)))
        strength = torch.sigmoid(self.temporal_strength_logit)
        temporal_gate = strength * node_gate
        if confidence_scale is not None:
            temporal_gate = temporal_gate * confidence_scale
        h = self.temporal_norm(h + temporal_gate * temporal)
        h = F.dropout(h, p=self.dropout, training=self.training)
        if return_gate:
            return h, temporal_gate
        return h

    def _compute_spatial_confidence(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1):
            p = torch.sigmoid(logits.view(-1))
            conf = torch.abs(p - 0.5) * 2.0
            return torch.clamp(conf, min=0.0, max=1.0)
        probs = torch.softmax(logits, dim=1)
        return torch.clamp(probs.max(dim=1).values, min=0.0, max=1.0)

    def _confidence_to_temporal_scale(self, confidence: torch.Tensor) -> torch.Tensor:
        c = confidence.detach() if self.confidence_detach else confidence
        target = torch.clamp(self.temporal_confidence_target, min=0.05, max=0.95)
        slope = F.softplus(self.temporal_confidence_slope) + 1e-3
        # Low confidence -> high temporal correction; high confidence -> mostly bypass temporal.
        gate = torch.sigmoid(slope * (target - c))
        min_scale = float(self.temporal_confidence_min_scale)
        return min_scale + (1.0 - min_scale) * gate

    def _encode_spatial(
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
        return F.dropout(h, p=self.dropout, training=self.training)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
        *,
        return_parts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_spatial = self._encode_spatial(x, edge_index, edge_dict=edge_dict)
        spatial_aux_logits = self.spatial_aux_head(h_spatial)
        confidence_scale = h_spatial.new_ones((h_spatial.size(0), 1))
        temporal_gate: torch.Tensor | None = None
        h_final = h_spatial
        if self.use_temporal_module:
            if self.use_confidence_temporal_bypass:
                conf = self._compute_spatial_confidence(spatial_aux_logits)
                confidence_scale = self._confidence_to_temporal_scale(conf).unsqueeze(1)
            h_final, temporal_gate = self._multi_scale_temporal(
                h_spatial,
                confidence_scale=confidence_scale,
                return_gate=True,
            )
        if return_parts:
            if temporal_gate is None:
                temporal_gate = h_spatial.new_zeros((h_spatial.size(0), 1))
            return h_final, h_spatial, temporal_gate, spatial_aux_logits, confidence_scale
        return h_final

    def _prototype_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_proj = self.prototype_proj(h)
        h_norm = F.normalize(h_proj, p=2, dim=1)
        p_norm = F.normalize(self.prototypes, p=2, dim=1)
        return self.prototype_scale * (h_norm @ p_norm.t())

    def _branch_supervised_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1):
            return F.binary_cross_entropy_with_logits(logits.view(-1), y.float().view(-1))
        return F.cross_entropy(logits, y.long())

    def _distill_temporal_from_spatial(
        self,
        temporal_logits: torch.Tensor,
        spatial_logits: torch.Tensor,
    ) -> torch.Tensor:
        t = max(float(self.temporal_distill_temperature), 1e-3)
        if temporal_logits.ndim == 1 or (temporal_logits.ndim == 2 and temporal_logits.size(1) == 1):
            teacher_prob = torch.sigmoid(spatial_logits.detach().view(-1) / t)
            student_logit = temporal_logits.view(-1) / t
            loss = F.binary_cross_entropy_with_logits(student_logit, teacher_prob)
            return loss * (t * t)
        teacher_prob = F.softmax(spatial_logits.detach() / t, dim=1)
        student_log_prob = F.log_softmax(temporal_logits / t, dim=1)
        loss = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
        return loss * (t * t)

    def _true_class_margin(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1):
            yb = y.float().view(-1)
            sign = yb * 2.0 - 1.0
            return sign * logits.view(-1)
        y_long = y.long().view(-1)
        true_logit = logits.gather(1, y_long.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, y_long.unsqueeze(1), float("-inf"))
        max_other = masked.max(dim=1).values
        return true_logit - max_other

    def _positive_gain_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        y: torch.Tensor,
        *,
        margin: float,
    ) -> torch.Tensor:
        m_student = self._true_class_margin(student_logits, y)
        m_teacher = self._true_class_margin(teacher_logits.detach(), y)
        return F.relu((m_teacher + margin) - m_student).mean()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        encoded = self.encode(x, edge_index, edge_dict=edge_dict, return_parts=True)
        h, h_spatial, temporal_gate, spatial_aux_logits, confidence_scale = encoded  # type: ignore[misc]
        if self.use_attention_readout:
            scores = torch.sigmoid(self.node_attn(h))
            h = h + self.attn_scale * (h * scores)
        graph_logits = self.classifier(h)
        temporal_aux_logits = self.temporal_aux_head(h)
        logits = graph_logits
        shortcut_gate: torch.Tensor | None = None
        if self.use_tabular_shortcut:
            shortcut_gate = torch.sigmoid(self.shortcut_gate_logit)
            logits = (1.0 - shortcut_gate) * logits + shortcut_gate * self.tabular_shortcut(x)
        proto_logits: torch.Tensor | None = None
        proto_strength: torch.Tensor | None = None
        if self.use_prototype_head:
            proto_strength = torch.sigmoid(self.prototype_gate_logit)
            proto_logits = self._prototype_logits(h)
            logits = logits + proto_strength * proto_logits
        self._forward_cache = {
            "final_logits": logits,
            "spatial_aux_logits": spatial_aux_logits,
            "temporal_aux_logits": temporal_aux_logits,
            "prototype_logits": proto_logits,
            "temporal_gate": temporal_gate,
            "temporal_confidence_scale": confidence_scale,
            "shortcut_gate": shortcut_gate,
            "temporal_strength": torch.sigmoid(self.temporal_strength_logit) if self.use_temporal_module else None,
            "temporal_confidence_target": torch.clamp(self.temporal_confidence_target, min=0.05, max=0.95)
            if self.use_temporal_module
            else None,
            "temporal_confidence_slope": (F.softplus(self.temporal_confidence_slope) + 1e-3)
            if self.use_temporal_module
            else None,
            "prototype_strength": proto_strength,
        }
        return logits

    def reference_aux_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dict: dict[str, torch.Tensor] | None,
        y: torch.Tensor,
        *,
        logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._forward_cache is None:
            _ = self.forward(x, edge_index, edge_dict=edge_dict)
        if self._forward_cache is None:
            return y.new_tensor(0.0, dtype=torch.float32)

        cache = self._forward_cache
        aux = y.new_tensor(0.0, dtype=torch.float32)

        spatial_logits = cache.get("spatial_aux_logits")
        temporal_logits = cache.get("temporal_aux_logits")
        if spatial_logits is not None:
            aux = aux + self.aux_supervision_weight * self._branch_supervised_loss(spatial_logits, y)
        if temporal_logits is not None:
            aux = aux + self.aux_temporal_weight * self._branch_supervised_loss(temporal_logits, y)
            if spatial_logits is not None and self.temporal_distill_weight > 0.0:
                aux = aux + self.temporal_distill_weight * self._distill_temporal_from_spatial(
                    temporal_logits,
                    spatial_logits,
                )
            if spatial_logits is not None and self.temporal_positive_gain_weight > 0.0:
                aux = aux + self.temporal_positive_gain_weight * self._positive_gain_loss(
                    temporal_logits,
                    spatial_logits,
                    y,
                    margin=float(self.temporal_positive_gain_margin),
                )

        proto_logits = cache.get("prototype_logits")
        if self.use_prototype_head and proto_logits is not None:
            aux = aux + self.aux_prototype_weight * self._branch_supervised_loss(proto_logits, y)

        if self.use_temporal_module:
            temporal_strength = cache.get("temporal_strength")
            if temporal_strength is not None:
                aux = aux + self.strength_reg_weight * F.relu(self.min_module_strength - temporal_strength).pow(2)
            temporal_gate = cache.get("temporal_gate")
            if temporal_gate is not None:
                gate_mean = temporal_gate.mean()
                aux = aux + 0.5 * self.strength_reg_weight * F.relu(self.min_module_strength - gate_mean).pow(2)
            confidence_scale = cache.get("temporal_confidence_scale")
            if confidence_scale is not None:
                scale_mean = confidence_scale.mean()
                aux = aux + 0.5 * self.strength_reg_weight * F.relu(self.min_module_strength - scale_mean).pow(2)

        if self.use_prototype_head:
            prototype_strength = cache.get("prototype_strength")
            if prototype_strength is not None:
                aux = aux + self.strength_reg_weight * F.relu(self.min_module_strength - prototype_strength).pow(2)

        if self.use_hierarchical_fusion:
            w = torch.softmax(self.layer_fusion_logits, dim=0)
            entropy = -(w * torch.log(torch.clamp(w, min=1e-8))).sum()
            max_entropy = torch.log(torch.tensor(float(w.numel()), device=w.device))
            aux = aux + self.hierarchy_entropy_weight * (max_entropy - entropy)

        return aux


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
