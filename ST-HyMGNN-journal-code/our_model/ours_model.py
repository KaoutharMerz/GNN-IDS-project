"""
model.py — Notre architecture complète (v2 — GPU-optimisée)
===========================================================
Blocs :
  1. DualChannelSpatialGNN  : dual-channel GATv2Conv DEEP (2 couches/canal, 8 têtes)
  2. THAM-Lite              : Temporal Hierarchical Attention Memory (3 niveaux)
  3. FlowEmbeddingGeometry  : fusion finale + projection géométrique profonde
  4. ProjectionHead         : MLP de projection pour SSL (SimCLR v2)
  5. OursModel              : assemblage complet, mode supervisé + SSL
  6. NTXentHNM              : NT-Xent + Hard Negative Mining top-k
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

ABLATION_CHOICES = {
    "full",
    "no_motif_channel",
    "no_flow_channel",
    "no_tham",
    "no_node_memory",
    "no_link_memory",
    "no_motif_memory",
    "no_flow_geometry",
}


def _normalize_ablation(ablation: str | None) -> str:
    ablation = (ablation or "full").strip().lower()
    if ablation not in ABLATION_CHOICES:
        raise ValueError(f"Unknown ablation '{ablation}'. Choices: {sorted(ABLATION_CHOICES)}")
    return ablation

try:
    from torch_scatter import scatter_mean
except Exception:
    def scatter_mean(src, index, dim=0, dim_size=None):
        if dim_size is None:
            dim_size = int(index.max().item()) + 1
        out  = src.new_zeros(dim_size, src.shape[-1])
        cnt  = src.new_zeros(dim_size, 1)
        idx  = index.unsqueeze(1).expand_as(src)
        out.scatter_add_(0, idx, src)
        cnt.scatter_add_(0, index.unsqueeze(1), torch.ones(len(index), 1, device=src.device, dtype=src.dtype))
        return out / cnt.clamp(min=1)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Dual-Channel Spatial GNN  (v2 — 2 couches par canal, 8 têtes)
# ─────────────────────────────────────────────────────────────────────────────

class DualChannelSpatialGNN(nn.Module):
    """
    Canal 1 (flow)  : GATv2Conv × 2 sur les arêtes de flux réseau réel
    Canal 2 (motif) : GATv2Conv × 2 sur les arêtes de motifs topologiques
    → Connexion résiduelle + fusion profonde → représentation spatiale robuste

    v2 améliorations :
    - 2 couches par canal (profondeur)
    - 8 têtes d'attention (diversité)
    - BatchNorm inter-couches (meilleure stabilité GPU)
    - Skip-connection entre les deux couches
    """
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 256, ablation: str = "full"):
        super().__init__()
        self.hidden = hidden
        self.ablation = _normalize_ablation(ablation)
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.GELU(),
            nn.LayerNorm(hidden),
        )

        # Canal flow — 2 couches
        self.flow_conv1  = GATv2Conv(hidden, hidden, heads=8, concat=False,
                                     edge_dim=hidden, dropout=0.1, add_self_loops=False)
        self.flow_conv2  = GATv2Conv(hidden, hidden, heads=8, concat=False,
                                     edge_dim=hidden, dropout=0.1, add_self_loops=False)
        self.flow_norm1  = nn.LayerNorm(hidden)
        self.flow_norm2  = nn.LayerNorm(hidden)

        # Canal motif — 2 couches
        self.motif_conv1 = GATv2Conv(hidden, hidden, heads=8, concat=False,
                                     edge_dim=hidden, dropout=0.1, add_self_loops=False)
        self.motif_conv2 = GATv2Conv(hidden, hidden, heads=8, concat=False,
                                     edge_dim=hidden, dropout=0.1, add_self_loops=False)
        self.motif_norm1 = nn.LayerNorm(hidden)
        self.motif_norm2 = nn.LayerNorm(hidden)

        # Fusion profonde
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden * 2), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def _safe_conv(self, conv, x, edge_index, edge_attr):
        if edge_index.size(1) == 0:
            return x
        try:
            return conv(x, edge_index, edge_attr=edge_attr)
        except Exception:
            return x

    def forward(self, g: Data):
        edge_h = self.edge_encoder(g.edge_attr)
        # _build_node_features utilise g.edge_attr brut (msg_dim) → node_encoder(msg_dim → hidden)
        x0     = _build_node_features(g)
        x      = self.node_encoder(x0)

        src_l, dst_l = g.edge_index[0], g.edge_index[1]
        n_local      = g.num_nodes

        # Motif edges = arêtes qui ferment un triangle dans le batch (A→C→D + A→D)
        # Révèle les patterns structuraux : DDoS réflexion, C&C, lateral movement
        if hasattr(g, "motif_mask") and g.motif_mask is not None:
            motif_mask = g.motif_mask   # pré-calculé (optionnel)
        else:
            motif_mask = compute_motif_mask(src_l, dst_l, n_local)

        if self.ablation == "no_motif_channel":
            motif_mask = torch.zeros_like(src_l, dtype=torch.bool)
        elif self.ablation == "no_flow_channel":
            motif_mask = torch.ones_like(src_l, dtype=torch.bool)

        flow_mask = ~motif_mask   # arêtes directes = tout ce qui n'est pas triangle
        # Si aucun triangle : toutes les arêtes passent par flow (motif_conv sur tenseur vide)
        # Si tous triangles : toutes passent par motif aussi (normal dans graphes denses)

        ei_flow  = g.edge_index[:, flow_mask]
        ei_motif = g.edge_index[:, motif_mask]
        eh_flow  = edge_h[flow_mask]
        eh_motif = edge_h[motif_mask]

        # Canal flow — 2 couches avec résidu
        h_flow = self._safe_conv(self.flow_conv1, x, ei_flow, eh_flow)
        h_flow = self.flow_norm1(F.elu(h_flow) + x)         # résidu couche 1
        h_flow = self._safe_conv(self.flow_conv2, h_flow, ei_flow, eh_flow)
        h_flow = self.flow_norm2(F.elu(h_flow) + h_flow)    # résidu couche 2

        # Canal motif — 2 couches avec résidu
        h_motif = self._safe_conv(self.motif_conv1, x, ei_motif, eh_motif)
        h_motif = self.motif_norm1(F.elu(h_motif) + x)
        h_motif = self._safe_conv(self.motif_conv2, h_motif, ei_motif, eh_motif)
        h_motif = self.motif_norm2(F.elu(h_motif) + h_motif)

        if self.ablation == "no_flow_channel":
            h_flow = torch.zeros_like(h_flow)
        if self.ablation == "no_motif_channel":
            h_motif = torch.zeros_like(h_motif)

        # Fusion profonde + résidu global
        h        = self.fusion(torch.cat([h_flow, h_motif], dim=1))
        node_emb = self.norm(x + h)
        return node_emb, edge_h


def _build_node_features(g: Data) -> torch.Tensor:
    """Agrège les features d'arêtes brutes (msg_dim) vers les nœuds (indices locaux)."""
    src, dst = g.edge_index
    n_nodes  = g.num_nodes
    agg_src  = scatter_mean(g.edge_attr, src, dim=0, dim_size=n_nodes)
    agg_dst  = scatter_mean(g.edge_attr, dst, dim=0, dim_size=n_nodes)
    return agg_src + agg_dst


def compute_motif_mask(src: torch.Tensor, dst: torch.Tensor,
                       n_local: int) -> torch.Tensor:
    """
    Détecte les arêtes qui font partie d'un triangle dans le batch local.

    Une arête (A→D) est un motif edge si ∃ C tel que A→C et C→D existent.
    Cela révèle des patterns structuraux (DDoS réflexion, C&C triangle,
    lateral movement) indépendamment du label de l'arête.

    Implémentation : A2 = Adj × Adj  →  A2[A,D] > 0  ssi ∃ chemin A→C→D
    Complexité : O(n_local²) ≈ O(742²) = rapide sur GPU (<1ms)

    Returns:
        motif_mask : [E] BoolTensor — True si l'arête est dans un triangle
    """
    dev = src.device
    if n_local == 0 or src.numel() == 0:
        return torch.zeros(src.numel(), dtype=torch.bool, device=dev)

    # Matrice d'adjacence locale [n_local, n_local] — float32 pour matmul GPU
    adj = torch.zeros(n_local, n_local, dtype=torch.float32, device=dev)
    adj[src, dst] = 1.0

    # A2[i,j] = nombre de chemins de longueur 2 de i vers j
    A2 = adj @ adj   # [n_local, n_local] — opération CUDA native, très rapide

    # L'arête (src_i, dst_i) est un motif edge si A2[src_i, dst_i] > 0
    motif_mask = A2[src, dst] > 0   # [E] BoolTensor

    return motif_mask


# ─────────────────────────────────────────────────────────────────────────────
# 2.  THAM-Lite : Temporal Hierarchical Attention Memory
# ─────────────────────────────────────────────────────────────────────────────

class THAMLite(nn.Module):
    """
    Mémoire hiérarchique à 3 niveaux :
      - Niveau 1 : mémoire nœud    (comportement historique des hôtes)
      - Niveau 2 : mémoire lien    (historique entre paires d'IPs)
      - Niveau 3 : mémoire motif   (patterns d'interaction locale)

    Temporal gating : oublie le vieux bruit selon le temps écoulé.
    Fusion MLP : choisit dynamiquement quelle mémoire est la plus utile.

    v2 : time_hidden=64 (plus expressif), activation GELU partout
    """
    def __init__(self, mem_dim: int = 256, time_hidden: int = 64, ablation: str = "full"):
        super().__init__()
        self.mem_dim = mem_dim
        self.ablation = _normalize_ablation(ablation)

        # Temporal gate amélioré
        self.time_gate = nn.Sequential(
            nn.Linear(1, time_hidden), nn.GELU(),
            nn.Linear(time_hidden, time_hidden), nn.GELU(),
            nn.Linear(time_hidden, 1), nn.Sigmoid(),
        )
        self.msg_proj = nn.Linear(mem_dim, mem_dim)

        # Mémoires nœud et motif (GRU)
        self.node_gru  = nn.GRUCell(mem_dim, mem_dim)
        self.motif_gru = nn.GRUCell(mem_dim, mem_dim)

        # Fusion de 5 sources + couche intermédiaire pour + de capacité
        self.fuse = nn.Sequential(
            nn.Linear(mem_dim * 5, mem_dim * 2), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mem_dim * 2, mem_dim),
            nn.LayerNorm(mem_dim),
        )

        # États persistants globaux (global_id → state)
        self.node_state:  torch.Tensor | None = None
        self.motif_state: torch.Tensor | None = None
        self._n_global: int = 0

    def reset_state(self):
        self.node_state  = None
        self.motif_state = None
        self._n_global   = 0

    def detach_state(self):
        if self.node_state  is not None: self.node_state  = self.node_state.detach()
        if self.motif_state is not None: self.motif_state = self.motif_state.detach()

    def _ensure_global_state(self, max_global_id: int, device, dtype):
        """État persistant stocké sur CPU pour éviter OOM sur GPU.
        (1M nœuds × 512 dim × 2 tenseurs = 4 GB VRAM → stocké sur CPU, ~40 MB RAM)
        """
        needed = max_global_id + 1
        cpu = torch.device("cpu")
        if self.node_state is None:
            self.node_state  = torch.zeros(needed, self.mem_dim, device=cpu, dtype=torch.float32)
            self.motif_state = torch.zeros(needed, self.mem_dim, device=cpu, dtype=torch.float32)
            self._n_global   = needed
        elif needed > self._n_global:
            extra_n = torch.zeros(needed - self._n_global, self.mem_dim, device=cpu, dtype=torch.float32)
            extra_m = torch.zeros(needed - self._n_global, self.mem_dim, device=cpu, dtype=torch.float32)
            self.node_state  = torch.cat([self.node_state,  extra_n], dim=0)
            self.motif_state = torch.cat([self.motif_state, extra_m], dim=0)
            self._n_global   = needed

    def forward(self, g: Data, node_emb: torch.Tensor, edge_h: torch.Tensor) -> torch.Tensor:
        src_l   = g.edge_index[0].long()
        dst_l   = g.edge_index[1].long()
        n_local = g.num_nodes
        n_edges = src_l.numel()

        if hasattr(g, "orig_nodes") and g.orig_nodes is not None:
            orig = g.orig_nodes.long()
        else:
            orig = torch.arange(n_local, device=edge_h.device)

        self._ensure_global_state(int(orig.max().item()), edge_h.device, edge_h.dtype)

        if n_edges == 0:
            return edge_h.new_zeros((0, self.mem_dim))

        if self.ablation == "no_tham":
            return edge_h.new_zeros((n_edges, self.mem_dim))

        # ── Temporal gating ──────────────────────────────────────────────────
        if hasattr(g, "time") and g.time is not None:
            t = g.time.float()
        else:
            t = torch.arange(n_edges, device=edge_h.device, dtype=torch.float)
        dt    = torch.log1p((t.max() - t).clamp(min=0)).unsqueeze(1)
        alpha = self.time_gate(dt)            # [E, 1]
        msg   = self.msg_proj(edge_h) * alpha # [E, D]

        # ── Niveau 1 : mémoire nœud ─────────────────────────────────────────
        # Fetch CPU → GPU (seulement les nœuds actifs du batch : ~742 × 512 × 4B ≈ 1.5 MB)
        if self.ablation == "no_node_memory":
            h_node_new = edge_h.new_zeros((n_local, self.mem_dim))
        else:
            src_aggr   = scatter_mean(msg, src_l, dim=0, dim_size=n_local)
            dst_aggr   = scatter_mean(msg, dst_l, dim=0, dim_size=n_local)
            h_node     = self.node_state[orig.cpu()].to(edge_h.device)  # CPU -> GPU
            h_node_new = self.node_gru(src_aggr + dst_aggr, h_node)
            self.node_state[orig.cpu()] = h_node_new.detach().cpu()     # GPU -> CPU write-back

        # ── Niveau 3 : mémoire motif ─────────────────────────────────────────
        if self.ablation == "no_motif_memory":
            h_motif_new = edge_h.new_zeros((n_local, self.mem_dim))
        else:
            motif_aggr = msg.new_zeros(n_local, self.mem_dim)
            if hasattr(g, "y") and g.y is not None:
                motif_mask = (g.y == -1)
                if motif_mask.any():
                    m_src_l    = src_l[motif_mask]
                    m_seed     = 0.5 * (node_emb[m_src_l] + node_emb[dst_l[motif_mask]])
                    m_msg      = alpha[motif_mask] * m_seed
                    motif_aggr = scatter_mean(m_msg, m_src_l, dim=0, dim_size=n_local)
            h_motif     = self.motif_state[orig.cpu()].to(edge_h.device)  # CPU -> GPU
            h_motif_new = self.motif_gru(motif_aggr, h_motif)
            self.motif_state[orig.cpu()] = h_motif_new.detach().cpu()     # GPU -> CPU write-back

        # ── Niveau 2 : mémoire lien ───────────────────────────────────────────
        if self.ablation == "no_link_memory":
            link_ctx = msg.new_zeros(msg.shape)
        else:
            pair_id  = src_l * n_local + dst_l
            _, inv   = torch.unique(pair_id, return_inverse=True)
            l        = int(inv.max().item()) + 1 if inv.numel() > 0 else 0
            link_bank = scatter_mean(msg, inv, dim=0, dim_size=l) if l > 0 else msg.new_zeros(0, self.mem_dim)
            link_ctx  = link_bank[inv] if l > 0 else msg.new_zeros(msg.shape)

        # ── Fusion 5 sources ──────────────────────────────────────────────────
        temporal_edge = self.fuse(torch.cat([
            msg,
            h_node_new[src_l],
            h_node_new[dst_l],
            link_ctx,
            h_motif_new[src_l],
        ], dim=1))

        return temporal_edge   # [E, mem_dim]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Flow Embedding Geometry  (v2 — plus profonde)
# ─────────────────────────────────────────────────────────────────────────────

class FlowEmbeddingGeometry(nn.Module):
    """
    Construit l'embedding final d'un flux :
      edge_h + node_emb[src] + node_emb[dst] + temporal_edge

    v2 : projection 4→2→1 Hidden, geo_head plus profond,
         dual-residual (additive + L2-norm).
    """
    def __init__(self, hidden: int = 256, ablation: str = "full"):
        super().__init__()
        self.ablation = _normalize_ablation(ablation)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Linear(hidden * 4, hidden * 2), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
        )
        # Geometry head plus profond (v2)
        self.geo_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(
        self,
        edge_h:        torch.Tensor,
        node_emb:      torch.Tensor,
        temporal_edge: torch.Tensor,
        src:           torch.Tensor,
        dst:           torch.Tensor,
    ) -> torch.Tensor:
        combined = torch.cat([edge_h, node_emb[src], node_emb[dst], temporal_edge], dim=1)
        z = self.proj(combined)
        if self.ablation != "no_flow_geometry":
            z = z + self.geo_head(z)     # skip + geometry
        return F.normalize(z, dim=-1)    # L2-normalisé → séparabilité maximale


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Projection Head SSL  (SimCLR v2 — non-linear MLP)
# ─────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    MLP de projection utilisé UNIQUEMENT pendant le SSL (pas à l'inférence).
    SimCLR v2 montre qu'un proj-head profond améliore significativement la qualité
    des embeddings appris.
    """
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.GELU(),
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z), dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  OursModel — assemblage complet v2
# ─────────────────────────────────────────────────────────────────────────────

class OursModel(nn.Module):
    """
    Modèle complet v2 : Spatial(2 couches) + THAM-Lite + Geometry + ProjHead SSL

    mode='supervised' : tête de classification profonde
    mode='ssl'        : embeddings + projection head (NT-Xent)
    """
    def __init__(
        self,
        msg_dim:   int,
        hidden:    int = 256,
        n_classes: int | None = None,
        mode:      str = "ssl",
        ablation:  str = "full",
    ):
        super().__init__()
        self.mode   = mode
        self.hidden = hidden
        self.ablation = _normalize_ablation(ablation)

        self.spatial  = DualChannelSpatialGNN(node_dim=msg_dim, edge_dim=msg_dim, hidden=hidden, ablation=self.ablation)
        self.tham     = THAMLite(mem_dim=hidden, time_hidden=64, ablation=self.ablation)
        self.geometry = FlowEmbeddingGeometry(hidden=hidden, ablation=self.ablation)

        if mode == "ssl":
            self.proj_head = ProjectionHead(hidden)
            self.classifier = None
        else:
            self.proj_head = None
            if n_classes is not None:
                self.classifier = nn.Sequential(
                    nn.Linear(hidden, hidden),     nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(hidden, hidden // 2), nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden // 2, n_classes),
                )
            else:
                self.classifier = None

    def reset_memory(self):
        self.tham.reset_state()

    def detach_memory(self):
        self.tham.detach_state()

    def forward(self, g: Data) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            embeddings : [E, hidden]   L2-normalisés
            logits     : [E, n_classes] si supervisé, projs si SSL, None sinon
        """
        src, dst = g.edge_index[0], g.edge_index[1]
        node_emb, edge_h  = self.spatial(g)
        temporal_edge     = self.tham(g, node_emb, edge_h)

        if temporal_edge.shape[0] == 0:
            emb = g.edge_attr.new_zeros((0, self.hidden))
            return emb, None

        emb = self.geometry(edge_h, node_emb, temporal_edge, src, dst)

        if self.proj_head is not None:
            # Mode SSL : retourner les projections pour NT-Xent
            return emb, self.proj_head(emb)
        elif self.classifier is not None:
            return emb, self.classifier(emb)
        else:
            return emb, None


# ─────────────────────────────────────────────────────────────────────────────
# 6.  NT-Xent Loss + Hard Negative Mining
# ─────────────────────────────────────────────────────────────────────────────

class NTXentHNM(nn.Module):
    """
    NT-Xent (SimCLR) + Hard Negative Mining top-k.
    Utilise les projections (sortie du proj_head) pour le contrastif.
    """
    def __init__(self, temperature: float = 0.07, hard_neg_topk: int = 128):
        super().__init__()
        self.temp = temperature
        self.topk = hard_neg_topk

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        N = z1.size(0)
        if N == 0:
            return z1.new_tensor(0.0)

        z   = torch.cat([z1, z2], dim=0)           # [2N, D]
        sim = torch.mm(z, z.T) / self.temp          # [2N, 2N]

        mask_diag = torch.eye(2 * N, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask_diag, float("-inf"))

        labels     = torch.arange(N, device=z.device)
        pos_labels = torch.cat([labels + N, labels])   # [2N]

        if self.topk > 0 and 2 * N > self.topk + 1:
            with torch.no_grad():
                neg_sim = sim.clone()
                pos_mask = torch.zeros_like(neg_sim, dtype=torch.bool)
                pos_mask[torch.arange(2 * N), pos_labels] = True
                neg_sim.masked_fill_(pos_mask, float("-inf"))
                topk_idx = neg_sim.topk(min(self.topk, 2 * N - 2), dim=1).indices

            pos_sim  = sim[torch.arange(2 * N), pos_labels].unsqueeze(1)
            hard_neg = sim.gather(1, topk_idx)
            logits   = torch.cat([pos_sim, hard_neg], dim=1)
            targets  = torch.zeros(2 * N, dtype=torch.long, device=z.device)
            return F.cross_entropy(logits, targets)

        return F.cross_entropy(sim, pos_labels)


# ─────────────────────────────────────────────────────────────────────────────
# 6b.  Supervised Contrastive + HNM (option — embeddings séparés par classe)
# ─────────────────────────────────────────────────────────────────────────────

class SupConHNM(nn.Module):
    """Supervised Contrastive (Khosla 2020) + Hard Negative Mining.

    Utilise les labels : pour chaque ancre, tous les exemples de MÊME classe
    sont positifs -> embeddings clusterisés par classe (Silhouette+, FDR élevé).
    Option activable ; NT-Xent reste disponible séparément.
    """
    def __init__(self, temperature: float = 0.1, hard_neg_topk: int = 256):
        super().__init__()
        self.temp = temperature
        self.topk = hard_neg_topk

    def forward(self, z1, z2, labels):
        N = z1.size(0)
        if N == 0:
            return z1.new_tensor(0.0)
        z   = torch.cat([z1, z2], dim=0)
        lab = torch.cat([labels, labels], dim=0)
        sim = torch.mm(z, z.T) / self.temp
        dev = z.device
        self_mask = torch.eye(2 * N, dtype=torch.bool, device=dev)
        sim.masked_fill_(self_mask, float("-inf"))
        pos_mask = (lab.unsqueeze(0) == lab.unsqueeze(1)) & (~self_mask)
        if self.topk > 0 and 2 * N > self.topk + 1:
            with torch.no_grad():
                neg = sim.clone(); neg.masked_fill_(pos_mask, float("-inf"))
                k = min(self.topk, 2 * N - 1)
                topk_idx = neg.topk(k, dim=1).indices
            keep = pos_mask.clone(); keep.scatter_(1, topk_idx, True)
            sim = sim.masked_fill(~keep & ~self_mask, float("-inf"))
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_count = pos_mask.sum(1)
        valid = pos_count > 0
        if valid.sum() == 0:
            return z.new_tensor(0.0)
        log_prob_pos = log_prob.masked_fill(~pos_mask, 0.0)
        mlpp = log_prob_pos.sum(1)[valid] / pos_count[valid]
        return -mlpp.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Augmentation
# ─────────────────────────────────────────────────────────────────────────────

def augment_edge_attr(edge_attr: torch.Tensor, mask_ratio: float = 0.3) -> torch.Tensor:
    """Masque aléatoirement une fraction des features → vue augmentée.
    v2 : mask_ratio=0.3 (plus agressif → meilleure robustesse SSL).
    """
    mask = torch.rand_like(edge_attr) > mask_ratio
    return edge_attr * mask
