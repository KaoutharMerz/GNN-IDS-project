from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import kneighbors_graph

from .losses import focal_loss_from_logits, nt_xent_loss


@dataclass
class GraphPack:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    edge_dict: dict[str, torch.Tensor]


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-4
    use_focal: bool = False
    focal_gamma: float = 2.0
    focal_alpha: float | None = None
    lambda_contrastive: float = 0.0
    temperature: float = 0.2
    edge_dropout_rate: float = 0.1
    feature_mask_rate: float = 0.1
    logit_adjust_tau: float = 0.0
    class_weight_power: float = 1.0
    contrastive_max_nodes: int = 1024
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 1e-4
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph_npz(npz_path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = np.load(npz_path)
    x = torch.tensor(data["x"], dtype=torch.float32, device=device)
    y = torch.tensor(data["y"], dtype=torch.long, device=device)
    edge_index = torch.tensor(data["edge_index"], dtype=torch.long, device=device)
    return x, y, edge_index


def _make_temporal_edges(num_nodes: int, device: torch.device) -> torch.Tensor:
    if num_nodes <= 1:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    src = torch.arange(0, num_nodes - 1, device=device, dtype=torch.long)
    dst = torch.arange(1, num_nodes, device=device, dtype=torch.long)
    forward = torch.stack([src, dst], dim=0)
    backward = torch.stack([dst, src], dim=0)
    return torch.cat([forward, backward], dim=1)


def _make_session_edges(x: torch.Tensor, k: int, device: torch.device) -> torch.Tensor:
    if x.size(0) <= 1:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    k_eff = max(1, min(k, x.size(0) - 1))
    sparse = kneighbors_graph(
        x.detach().cpu().numpy(),
        n_neighbors=k_eff,
        mode="connectivity",
        metric="cosine",
        include_self=False,
    )
    coo = sparse.tocoo()
    edge_index = np.vstack([coo.row, coo.col]).astype(np.int64)
    return torch.tensor(edge_index, dtype=torch.long, device=device)


def build_relation_edge_dict(
    x: torch.Tensor,
    base_edge_index: torch.Tensor,
    *,
    session_k: int = 10,
) -> dict[str, torch.Tensor]:
    device = x.device
    return {
        "knn": base_edge_index,
        "temp": _make_temporal_edges(x.size(0), device),
        "session": _make_session_edges(x, session_k, device),
    }


def load_graph_pack(npz_path: Path, *, session_k: int, device: torch.device) -> GraphPack:
    x, y, edge_index = load_graph_npz(npz_path, device=device)
    edge_dict = build_relation_edge_dict(x, edge_index, session_k=session_k)
    return GraphPack(x=x, y=y, edge_index=edge_index, edge_dict=edge_dict)


def _drop_edges(edge_index: torch.Tensor, drop_rate: float) -> torch.Tensor:
    if edge_index.numel() == 0 or drop_rate <= 0.0:
        return edge_index
    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) > drop_rate
    if keep_mask.sum() == 0:
        return edge_index
    return edge_index[:, keep_mask]


def make_augmented_view(
    x: torch.Tensor,
    edge_dict: dict[str, torch.Tensor],
    *,
    edge_dropout_rate: float,
    feature_mask_rate: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x_aug = x.clone()
    if feature_mask_rate > 0.0:
        feat_dim = x_aug.size(1)
        num_mask = int(feat_dim * feature_mask_rate)
        if num_mask > 0:
            feat_idx = torch.randperm(feat_dim, device=x.device)[:num_mask]
            x_aug[:, feat_idx] = 0.0

    edge_aug = {name: _drop_edges(ei, edge_dropout_rate) for name, ei in edge_dict.items()}
    return x_aug, edge_aug


def compute_supervised_loss(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    *,
    use_focal: bool,
    focal_gamma: float,
    focal_alpha: float | None,
    class_weights: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    is_binary = logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1)
    if use_focal:
        if is_binary:
            return focal_loss_from_logits(
                logits,
                y_true,
                gamma=focal_gamma,
                alpha=focal_alpha,
                reduction="mean",
            )
        targets_mc = y_true.long().view(-1)
        ce = F.cross_entropy(logits, targets_mc, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** focal_gamma) * ce
        if class_weights is not None:
            loss = loss * class_weights[targets_mc]
        return loss.mean()
    if is_binary:
        return F.binary_cross_entropy_with_logits(
            logits.view(-1),
            y_true.float().view(-1),
            pos_weight=pos_weight,
        )
    return F.cross_entropy(logits, y_true.long(), weight=class_weights)


def _compute_class_weights(
    y: torch.Tensor,
    num_classes: int,
    device: torch.device,
    *,
    power: float = 1.0,
) -> torch.Tensor:
    counts = torch.bincount(y.long().view(-1), minlength=num_classes).float().to(device)
    counts = torch.clamp(counts, min=1.0)
    p = float(max(0.0, power))
    inv = torch.pow(counts, -p)
    weights = inv / inv.mean()
    return weights


def _compute_class_priors(y: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(y.long().view(-1), minlength=num_classes).float().to(device)
    counts = torch.clamp(counts, min=1.0)
    priors = counts / counts.sum()
    return priors


def _apply_logit_adjustment(
    logits: torch.Tensor,
    *,
    class_priors: torch.Tensor | None,
    tau: float,
) -> torch.Tensor:
    if class_priors is None or tau <= 0.0:
        return logits
    if logits.ndim < 2 or logits.size(1) <= 1:
        return logits
    adjust = tau * torch.log(torch.clamp(class_priors, min=1e-12))
    return logits - adjust.view(1, -1)


def evaluate_predictions(y_true: np.ndarray, logits: torch.Tensor) -> dict[str, Any]:
    logits_np = logits.detach().cpu().numpy()
    y_true_np = y_true
    is_binary = logits_np.ndim == 1 or (logits_np.ndim == 2 and logits_np.shape[1] == 1)

    if is_binary:
        probs = torch.sigmoid(torch.tensor(logits_np)).numpy().reshape(-1)
        y_pred = (probs >= 0.5).astype(int)
    else:
        probs = torch.softmax(torch.tensor(logits_np), dim=1).numpy()
        y_pred = probs.argmax(axis=1)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_np, y_pred)),
        "macro_f1": float(f1_score(y_true_np, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_np, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true_np, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_np, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y_true_np, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true_np, y_pred).tolist(),
    }

    if is_binary:
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true_np, probs))
        except Exception:
            metrics["pr_auc"] = None
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true_np, probs))
        except Exception:
            metrics["roc_auc"] = None
    else:
        try:
            metrics["roc_auc_ovr_macro"] = float(roc_auc_score(y_true_np, probs, multi_class="ovr", average="macro"))
        except Exception:
            metrics["roc_auc_ovr_macro"] = None

    return metrics


def _subsample_embeddings_for_contrastive(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    max_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if max_nodes <= 0 or z1.size(0) <= max_nodes:
        return z1, z2
    idx = torch.randperm(z1.size(0), device=z1.device)[:max_nodes]
    return z1.index_select(0, idx), z2.index_select(0, idx)


def train_and_evaluate(
    model: torch.nn.Module,
    train_pack: GraphPack,
    test_pack: GraphPack,
    cfg: TrainConfig,
) -> dict[str, Any]:
    device = torch.device(cfg.device)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    is_binary = len(torch.unique(train_pack.y.detach().cpu())) == 2
    class_weights: torch.Tensor | None = None
    pos_weight: torch.Tensor | None = None
    class_priors: torch.Tensor | None = None
    if is_binary:
        yb = train_pack.y.view(-1).long()
        pos = torch.clamp((yb == 1).sum().float(), min=1.0)
        neg = torch.clamp((yb == 0).sum().float(), min=1.0)
        pos_weight = (neg / pos).to(device)
    else:
        # Keep priors only for optional logit-adjustment; by default tau=0.
        num_classes = int(torch.max(torch.cat([train_pack.y.view(-1), test_pack.y.view(-1)], dim=0)).item()) + 1
        class_weights = _compute_class_weights(
            train_pack.y,
            num_classes=num_classes,
            device=device,
            power=cfg.class_weight_power,
        )
        class_priors = _compute_class_priors(train_pack.y, num_classes=num_classes, device=device)

    best_loss = float("inf")
    no_improve = 0
    for _ in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(train_pack.x, train_pack.edge_index, train_pack.edge_dict)
        logits = _apply_logit_adjustment(
            logits,
            class_priors=class_priors,
            tau=cfg.logit_adjust_tau,
        )
        sup_loss = compute_supervised_loss(
            logits,
            train_pack.y,
            use_focal=cfg.use_focal,
            focal_gamma=cfg.focal_gamma,
            focal_alpha=cfg.focal_alpha,
            class_weights=class_weights,
            pos_weight=pos_weight,
        )

        cont_loss = torch.tensor(0.0, device=device)
        if cfg.lambda_contrastive > 0.0 and hasattr(model, "encode"):
            x1, e1 = make_augmented_view(
                train_pack.x,
                train_pack.edge_dict,
                edge_dropout_rate=cfg.edge_dropout_rate,
                feature_mask_rate=cfg.feature_mask_rate,
            )
            x2, e2 = make_augmented_view(
                train_pack.x,
                train_pack.edge_dict,
                edge_dropout_rate=cfg.edge_dropout_rate,
                feature_mask_rate=cfg.feature_mask_rate,
            )
            z1 = model.encode(x1, train_pack.edge_index, e1)  # type: ignore[attr-defined]
            z2 = model.encode(x2, train_pack.edge_index, e2)  # type: ignore[attr-defined]
            z1, z2 = _subsample_embeddings_for_contrastive(
                z1,
                z2,
                max_nodes=cfg.contrastive_max_nodes,
            )
            cont_loss = nt_xent_loss(z1, z2, temperature=cfg.temperature)

        ref_aux_loss = torch.tensor(0.0, device=device)
        if hasattr(model, "reference_aux_loss"):
            ref_aux_fn = getattr(model, "reference_aux_loss")
            try:
                ref_aux_loss = ref_aux_fn(
                    train_pack.x,
                    train_pack.edge_index,
                    train_pack.edge_dict,
                    train_pack.y,
                    logits=logits,
                )
            except TypeError:
                ref_aux_loss = ref_aux_fn(
                    train_pack.x,
                    train_pack.edge_index,
                    train_pack.edge_dict,
                    train_pack.y,
                )
            if not torch.is_tensor(ref_aux_loss):
                ref_aux_loss = torch.tensor(float(ref_aux_loss), device=device)

        loss = sup_loss + cfg.lambda_contrastive * cont_loss + ref_aux_loss
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().item())
        if loss_value + cfg.early_stopping_min_delta < best_loss:
            best_loss = loss_value
            no_improve = 0
        else:
            no_improve += 1
            if cfg.early_stopping_patience > 0 and no_improve >= cfg.early_stopping_patience:
                break

    model.eval()
    with torch.no_grad():
        test_logits = model(test_pack.x, test_pack.edge_index, test_pack.edge_dict)
        test_logits = _apply_logit_adjustment(
            test_logits,
            class_priors=class_priors,
            tau=cfg.logit_adjust_tau,
        )
    metrics = evaluate_predictions(test_pack.y.detach().cpu().numpy(), test_logits)
    return metrics


def train_and_predict_logits(
    model: torch.nn.Module,
    train_pack: GraphPack,
    eval_pack: GraphPack,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Train on `train_pack` and return logits for:
    - train_pack nodes (first tensor)
    - eval_pack nodes (second tensor)
    """
    device = torch.device(cfg.device)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    is_binary = len(torch.unique(train_pack.y.detach().cpu())) == 2
    class_weights: torch.Tensor | None = None
    pos_weight: torch.Tensor | None = None
    class_priors: torch.Tensor | None = None
    if is_binary:
        yb = train_pack.y.view(-1).long()
        pos = torch.clamp((yb == 1).sum().float(), min=1.0)
        neg = torch.clamp((yb == 0).sum().float(), min=1.0)
        pos_weight = (neg / pos).to(device)
    else:
        num_classes = int(torch.max(train_pack.y).item()) + 1
        class_weights = _compute_class_weights(
            train_pack.y,
            num_classes=num_classes,
            device=device,
            power=cfg.class_weight_power,
        )
        class_priors = _compute_class_priors(train_pack.y, num_classes=num_classes, device=device)

    best_loss = float("inf")
    no_improve = 0
    for _ in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(train_pack.x, train_pack.edge_index, train_pack.edge_dict)
        logits = _apply_logit_adjustment(
            logits,
            class_priors=class_priors,
            tau=cfg.logit_adjust_tau,
        )
        sup_loss = compute_supervised_loss(
            logits,
            train_pack.y,
            use_focal=cfg.use_focal,
            focal_gamma=cfg.focal_gamma,
            focal_alpha=cfg.focal_alpha,
            class_weights=class_weights,
            pos_weight=pos_weight,
        )

        cont_loss = torch.tensor(0.0, device=device)
        if cfg.lambda_contrastive > 0.0 and hasattr(model, "encode"):
            x1, e1 = make_augmented_view(
                train_pack.x,
                train_pack.edge_dict,
                edge_dropout_rate=cfg.edge_dropout_rate,
                feature_mask_rate=cfg.feature_mask_rate,
            )
            x2, e2 = make_augmented_view(
                train_pack.x,
                train_pack.edge_dict,
                edge_dropout_rate=cfg.edge_dropout_rate,
                feature_mask_rate=cfg.feature_mask_rate,
            )
            z1 = model.encode(x1, train_pack.edge_index, e1)  # type: ignore[attr-defined]
            z2 = model.encode(x2, train_pack.edge_index, e2)  # type: ignore[attr-defined]
            z1, z2 = _subsample_embeddings_for_contrastive(
                z1,
                z2,
                max_nodes=cfg.contrastive_max_nodes,
            )
            cont_loss = nt_xent_loss(z1, z2, temperature=cfg.temperature)

        ref_aux_loss = torch.tensor(0.0, device=device)
        if hasattr(model, "reference_aux_loss"):
            ref_aux_fn = getattr(model, "reference_aux_loss")
            try:
                ref_aux_loss = ref_aux_fn(
                    train_pack.x,
                    train_pack.edge_index,
                    train_pack.edge_dict,
                    train_pack.y,
                    logits=logits,
                )
            except TypeError:
                ref_aux_loss = ref_aux_fn(
                    train_pack.x,
                    train_pack.edge_index,
                    train_pack.edge_dict,
                    train_pack.y,
                )
            if not torch.is_tensor(ref_aux_loss):
                ref_aux_loss = torch.tensor(float(ref_aux_loss), device=device)

        loss = sup_loss + cfg.lambda_contrastive * cont_loss + ref_aux_loss
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().item())
        if loss_value + cfg.early_stopping_min_delta < best_loss:
            best_loss = loss_value
            no_improve = 0
        else:
            no_improve += 1
            if cfg.early_stopping_patience > 0 and no_improve >= cfg.early_stopping_patience:
                break

    model.eval()
    with torch.no_grad():
        train_logits = model(train_pack.x, train_pack.edge_index, train_pack.edge_dict)
        train_logits = _apply_logit_adjustment(
            train_logits,
            class_priors=class_priors,
            tau=cfg.logit_adjust_tau,
        )
        eval_logits = model(eval_pack.x, eval_pack.edge_index, eval_pack.edge_dict)
        eval_logits = _apply_logit_adjustment(
            eval_logits,
            class_priors=class_priors,
            tau=cfg.logit_adjust_tau,
        )
    return train_logits.detach().cpu(), eval_logits.detach().cpu()


def save_json(path: Path, payload: dict[str, Any]) -> None:
    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_default)
