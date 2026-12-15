from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from our_model import ours_model as ref

class StateBank:
    def __init__(self, width):
        self.width = width
        self.rows = {}
        self.dirty = set()

    def read(self, keys, like):
        if not keys:
            return like.new_empty(0, self.width)
        zero = like.new_zeros(self.width)
        return torch.stack([self.rows.get(key, zero) for key in keys])

    def write(self, keys, values):
        for key, value in zip(keys, values.unbind(0)):
            self.rows[key] = value
        self.dirty.update(keys)

    def detach(self):
        for key in self.dirty:
            self.rows[key] = self.rows[key].detach()
        self.dirty.clear()

    def export(self):
        keys = sorted(self.rows)
        values = torch.stack([self.rows[key].detach() for key in keys]).cpu() if keys else torch.empty(0, self.width)
        return dict(keys=keys, values=values)

    def restore(self, state, device):
        values = state["values"].to(device)
        self.rows = dict(zip(state["keys"], values.unbind(0)))
        self.dirty.clear()

def grouped_mean(keys, messages):
    unique = sorted(set(keys))
    lookup = {key: i for i, key in enumerate(unique)}
    indices = torch.tensor([lookup[key] for key in keys], device=messages.device)
    sums = messages.new_zeros(len(unique), messages.shape[1]).index_add(0, indices, messages)
    counts = messages.new_zeros(len(unique)).index_add(0, indices, messages.new_ones(len(keys)))
    return unique, sums / counts[:, None]

class PaperTHAM(nn.Module):
    def __init__(self, hidden=256, unseen_delta=60.0):
        super().__init__()
        self.hidden = hidden
        self.unseen_delta = unseen_delta
        self.role_embedding = nn.Embedding(2, hidden)
        self.spatial_readout = nn.Sequential(nn.Linear(hidden * 4, hidden * 2), nn.GELU(),
                                              nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden))
        self.message = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.time_gate = nn.Linear(hidden + 1, hidden)
        self.attention = nn.Linear(hidden, hidden)
        self.query = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.query, std=hidden ** -0.5)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.node_gru = nn.GRUCell(hidden, hidden)
        self.link_gru = nn.GRUCell(hidden, hidden)
        self.role_gru = nn.GRUCell(hidden, hidden)
        self.reset_state()

    def reset_state(self):
        self.nodes = StateBank(self.hidden)
        self.links = StateBank(self.hidden)
        self.roles = StateBank(self.hidden)
        self.last_time = {}
        self.snapshot_end = None
        self.revision = 0

    def detach_state(self):
        for bank in (self.nodes, self.links, self.roles):
            bank.detach()

    def export_state(self):
        return dict(nodes=self.nodes.export(), links=self.links.export(), roles=self.roles.export(),
                    last_time=self.last_time.copy(), snapshot_end=self.snapshot_end, revision=self.revision)

    def restore_state(self, state, device):
        self.reset_state()
        for name in ("nodes", "links", "roles"):
            getattr(self, name).restore(state[name], device)
        self.last_time = state["last_time"].copy()
        self.snapshot_end = state["snapshot_end"]
        self.revision = state["revision"]

    def forward(self, graph, node_emb, edge_h):
        src, dst = graph.edge_index
        source = tuple(graph.orig_nodes[src].detach().cpu().tolist())
        target = tuple(graph.orig_nodes[dst].detach().cpu().tolist())
        pairs = tuple(zip(source, target))
        times = tuple(graph.time.detach().cpu().double().tolist())
        mask = graph.motif_mask
        if self.snapshot_end is not None and min(times) < self.snapshot_end:
            raise ValueError("Memory was not reset before restarting the time axis")
        role = self.role_embedding(mask.long())
        spatial = self.spatial_readout(torch.cat([edge_h, node_emb[src], node_emb[dst], role], dim=1))
        message = self.message(torch.cat([edge_h, spatial], dim=1))
        delta = [time - self.last_time[pair] if pair in self.last_time else self.unseen_delta
                 for pair, time in zip(pairs, times)]
        if any(value < 0 for value in delta):
            raise ValueError("Negative pair-specific elapsed time")
        log_delta = edge_h.new_tensor(delta).log1p()[:, None]
        gated = torch.sigmoid(self.time_gate(torch.cat([log_delta, message], dim=1))) * message
        evidence = torch.stack([gated, self.nodes.read(source, gated), self.nodes.read(target, gated),
                                self.links.read(pairs, gated), self.roles.read(source, gated)], dim=1)
        weights = torch.softmax(torch.tanh(self.attention(evidence)) @ self.query, dim=1)
        context = self.norm((weights[:, :, None] * self.value(evidence)).sum(dim=1))
        packet = dict(revision=self.revision, source=source, target=target, pairs=pairs,
                      times=times, motif=tuple(mask.detach().cpu().tolist()), gated=gated,
                      delta=tuple(delta), attention=weights)
        return context, packet

    def commit(self, packets):
        if not packets:
            return
        first = packets[0]
        for packet in packets:
            if packet["revision"] != self.revision:
                raise ValueError("Stale or already committed memory update")
            for key in ("source", "target", "times", "motif"):
                if packet[key] != first[key]:
                    raise ValueError("The contrastive views do not share one snapshot")
        gated = torch.stack([packet["gated"] for packet in packets]).mean(dim=0)
        source, target = first["source"], first["target"]

        different = [i for i, (u, v) in enumerate(zip(source, target)) if u != v]
        node_keys = list(source) + [target[i] for i in different]
        node_messages = torch.cat([gated, gated[different]], dim=0)
        keys, means = grouped_mean(node_keys, node_messages)
        self.nodes.write(keys, self.node_gru(means, self.nodes.read(keys, gated)))
        keys, means = grouped_mean(first["pairs"], gated)
        self.links.write(keys, self.link_gru(means, self.links.read(keys, gated)))
        chosen = [i for i, is_motif in enumerate(first["motif"]) if is_motif]
        if chosen:
            role_keys = [source[i] for i in chosen]
            role_messages = [gated[chosen]]
            other = [i for i in chosen if source[i] != target[i]]
            role_keys.extend(target[i] for i in other)
            role_messages.append(gated[other])
            keys, means = grouped_mean(role_keys, torch.cat(role_messages, dim=0))
            self.roles.write(keys, self.role_gru(means, self.roles.read(keys, gated)))
        for pair, time in zip(first["pairs"], first["times"]):
            self.last_time[pair] = max(time, self.last_time.get(pair, time))
        self.snapshot_end = max(first["times"])
        self.revision += 1

    def summary(self):
        return dict(node_entries=len(self.nodes.rows), link_entries=len(self.links.rows),
                    role_entries=len(self.roles.rows), pair_times=len(self.last_time), snapshots=self.revision)

class ControlledSpatial(ref.DualChannelSpatialGNN):
    def __init__(self, msg_dim, hidden, variant):
        super().__init__(msg_dim, msg_dim, hidden)
        del self.fusion
        self.variant = variant
        self.channel_gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def _safe_conv(self, conv, x, edge_index, edge_attr):
        if edge_index.size(1) == 0:
            return x
        return conv(x, edge_index, edge_attr=edge_attr)

    def forward(self, graph):
        edge_h = self.edge_encoder(graph.edge_attr)
        x = self.node_encoder(ref._build_node_features(graph))

        def channel(name, keep):
            if self.variant == "no_" + name + "_channel":
                return torch.zeros_like(x)
            if not keep.any():
                return torch.zeros_like(x)
            edges, attrs = graph.edge_index[:, keep], edge_h[keep]
            h = self._safe_conv(getattr(self, name + "_conv1"), x, edges, attrs)
            h = getattr(self, name + "_norm1")(F.elu(h) + x)
            h2 = self._safe_conv(getattr(self, name + "_conv2"), h, edges, attrs)
            return getattr(self, name + "_norm2")(F.elu(h2) + h)

        flow = channel("flow", torch.ones_like(graph.motif_mask))
        motif = channel("motif", graph.motif_mask)
        weights = torch.softmax(self.channel_gate(torch.cat([flow, motif], dim=1)), dim=1)
        if self.variant == "no_flow_channel":
            weights = torch.stack([torch.zeros_like(weights[:, 0]), torch.ones_like(weights[:, 1])], dim=1)
        elif self.variant == "no_motif_channel":
            weights = torch.stack([torch.ones_like(weights[:, 0]), torch.zeros_like(weights[:, 1])], dim=1)
        fused = weights[:, :1] * flow + weights[:, 1:] * motif
        return self.norm(x + fused), edge_h

class PaperModel(ref.OursModel):
    def __init__(self, msg_dim, variant, hidden=256):
        super().__init__(msg_dim=msg_dim, hidden=hidden, mode="ssl")
        self.variant = variant
        self.spatial = ControlledSpatial(msg_dim, hidden, variant)
        self.tham = PaperTHAM(hidden=hidden)

    def forward(self, graph):
        node_emb, edge_h = self.spatial(graph)
        if self.variant == "no_tham":
            temporal, packet = torch.zeros_like(edge_h), None
        else:
            temporal, packet = self.tham(graph, node_emb, edge_h)
        src, dst = graph.edge_index
        if self.variant == "no_geometry_residual":
            combined = torch.cat([edge_h, node_emb[src], node_emb[dst], temporal], dim=1)
            embedding = F.normalize(self.geometry.proj(combined), dim=-1)
        else:
            embedding = self.geometry(edge_h, node_emb, temporal, src, dst)
        return embedding, self.proj_head(embedding), packet

    def commit(self, packets):
        if self.variant != "no_tham":
            self.tham.commit(packets)
