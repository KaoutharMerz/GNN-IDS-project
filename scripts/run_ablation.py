from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


ABLATIONS_V2: dict[str, dict[str, object]] = {
    "full": {"use_hetero": True, "use_gated_fusion": True, "use_attention_readout": True},
    "minus_hetero": {"use_hetero": False, "use_gated_fusion": True, "use_attention_readout": True},
    "minus_gated": {"use_hetero": True, "use_gated_fusion": False, "use_attention_readout": True},
    "minus_attention": {"use_hetero": True, "use_gated_fusion": True, "use_attention_readout": False},
}

ABLATIONS_V3: dict[str, dict[str, object]] = {
    "full": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
    },
    "minus_temporal": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": False,
    },
    "minus_hetero": {
        "use_hetero": False,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
    },
    "minus_gated": {
        "use_hetero": True,
        "use_gated_fusion": False,
        "use_attention_readout": True,
        "use_temporal_module": True,
    },
    "minus_attention": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": False,
        "use_temporal_module": True,
    },
}

ABLATIONS_V4: dict[str, dict[str, object]] = {
    "full": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
    "minus_temporal": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": False,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
    "minus_prototype": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_prototype_head": False,
        "use_relation_residual": True,
    },
    "minus_relation_residual": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_prototype_head": True,
        "use_relation_residual": False,
    },
    "minus_hetero": {
        "use_hetero": False,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
}

ABLATIONS_V5: dict[str, dict[str, object]] = {
    "full": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_hierarchical_fusion": True,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
    "minus_temporal": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": False,
        "use_hierarchical_fusion": True,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
    "minus_hierarchical": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_hierarchical_fusion": False,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
    "minus_prototype": {
        "use_hetero": True,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_hierarchical_fusion": True,
        "use_prototype_head": False,
        "use_relation_residual": True,
    },
    "minus_hetero": {
        "use_hetero": False,
        "use_gated_fusion": True,
        "use_attention_readout": True,
        "use_temporal_module": True,
        "use_hierarchical_fusion": True,
        "use_prototype_head": True,
        "use_relation_residual": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablation study for the  proposed graph-temporal model.")
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument(
        "--model",
        default="dstgnn_proposed",
        choices=["dstgnn_proposed"],
    )
    parser.add_argument(
        "--method-name",
        default="proposed_stgformer",
        help="Display model name written to ablation output tables.",
    )
    parser.add_argument("--datasets", required=True, help="Comma-separated dataset folder names.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--session-k", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-focal", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--lambda-contrastive", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--edge-dropout", type=float, default=0.1)
    parser.add_argument("--feature-mask", type=float, default=0.1)
    parser.add_argument(
        "--contrastive-max-nodes",
        type=int,
        default=1024,
        help="Max nodes used in NT-Xent; subsample above this to reduce O(N^2) overhead.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=15,
        help="Early-stopping patience on training loss (0 disables).",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum train-loss improvement to reset early-stopping patience.",
    )
    parser.add_argument("--logit-adjust-tau", type=float, default=0.0)
    # Keep DST model configuration aligned with main benchmark runs.
    parser.add_argument("--dst-disable-tabular-shortcut", action="store_true")
    parser.add_argument("--dst-disable-confidence-temporal-bypass", action="store_true")
    parser.add_argument("--dst-temporal-confidence-target", type=float, default=0.70)
    parser.add_argument("--dst-temporal-confidence-slope-init", type=float, default=8.0)
    parser.add_argument("--dst-temporal-confidence-min-scale", type=float, default=0.20)
    parser.add_argument("--dst-aux-supervision-weight", type=float, default=0.10)
    parser.add_argument("--dst-aux-temporal-weight", type=float, default=0.10)
    parser.add_argument("--dst-aux-prototype-weight", type=float, default=0.05)
    parser.add_argument("--dst-strength-reg-weight", type=float, default=0.20)
    parser.add_argument("--dst-hierarchy-entropy-weight", type=float, default=0.02)
    parser.add_argument("--dst-temporal-distill-weight", type=float, default=0.0)
    parser.add_argument("--dst-temporal-distill-temperature", type=float, default=2.0)
    parser.add_argument("--dst-temporal-positive-gain-weight", type=float, default=0.0)
    parser.add_argument("--dst-temporal-positive-gain-margin", type=float, default=0.02)
    parser.add_argument("--dst-min-module-strength", type=float, default=0.25)
    parser.add_argument("--dst-temporal-strength-init", type=float, default=-1.2)
    parser.add_argument("--dst-prototype-strength-init", type=float, default=-1.5)
    parser.add_argument("--dst-disable-temporal-module", action="store_true")
    parser.add_argument("--dst-disable-prototype-head", action="store_true")
    parser.add_argument("--dst-disable-relation-residual", action="store_true")
    parser.add_argument("--dst-disable-hierarchical-fusion", action="store_true")
    parser.add_argument("--output-dir", default="")
    return parser.parse_args()


def _parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _model_output_dim(y_train: torch.Tensor, y_test: torch.Tensor) -> int:
    classes = torch.unique(torch.cat([y_train.detach().cpu(), y_test.detach().cpu()], dim=0))
    num_classes = int(classes.numel())
    return 1 if num_classes == 2 else num_classes


def main() -> None:
    args = parse_args()
    from ids_pipeline.models import build_model
    from ids_pipeline.train_utils import TrainConfig, load_graph_pack, save_json, set_seed, train_and_evaluate

    artifacts_root = Path(args.artifacts_root).expanduser().resolve()
    datasets = _parse_csv_list(args.datasets)
    seeds = [int(x) for x in _parse_csv_list(args.seeds)]
    device = torch.device(args.device)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (artifacts_root / "ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    ablations = ABLATIONS_V5
    dst_common_cfg: dict[str, Any] = {
        "use_tabular_shortcut": not bool(args.dst_disable_tabular_shortcut),
        "use_confidence_temporal_bypass": not bool(args.dst_disable_confidence_temporal_bypass),
        "temporal_confidence_target": float(args.dst_temporal_confidence_target),
        "temporal_confidence_slope_init": float(args.dst_temporal_confidence_slope_init),
        "temporal_confidence_min_scale": float(args.dst_temporal_confidence_min_scale),
        "aux_supervision_weight": float(args.dst_aux_supervision_weight),
        "aux_temporal_weight": float(args.dst_aux_temporal_weight),
        "aux_prototype_weight": float(args.dst_aux_prototype_weight),
        "strength_reg_weight": float(args.dst_strength_reg_weight),
        "hierarchy_entropy_weight": float(args.dst_hierarchy_entropy_weight),
        "temporal_distill_weight": float(args.dst_temporal_distill_weight),
        "temporal_distill_temperature": float(args.dst_temporal_distill_temperature),
        "temporal_positive_gain_weight": float(args.dst_temporal_positive_gain_weight),
        "temporal_positive_gain_margin": float(args.dst_temporal_positive_gain_margin),
        "min_module_strength": float(args.dst_min_module_strength),
        "temporal_strength_init": float(args.dst_temporal_strength_init),
        "prototype_strength_init": float(args.dst_prototype_strength_init),
        # Defaults for non-ablated booleans; ablation variants can override below.
        "use_temporal_module": not bool(args.dst_disable_temporal_module),
        "use_prototype_head": not bool(args.dst_disable_prototype_head),
        "use_relation_residual": not bool(args.dst_disable_relation_residual),
        "use_hierarchical_fusion": not bool(args.dst_disable_hierarchical_fusion),
    }

    rows: list[dict[str, Any]] = []

    for dataset in datasets:
        ds_dir = artifacts_root / dataset
        train_npz = ds_dir / "train_graph.npz"
        test_npz = ds_dir / "test_graph.npz"
        if not train_npz.exists() or not test_npz.exists():
            print(f"[skip] Missing graph files for dataset: {dataset}")
            continue

        print(f"\n=== Ablation Dataset: {dataset} ===")
        train_pack = load_graph_pack(train_npz, session_k=args.session_k, device=device)
        test_pack = load_graph_pack(test_npz, session_k=args.session_k, device=device)
        input_dim = int(train_pack.x.size(1))
        output_dim = _model_output_dim(train_pack.y, test_pack.y)

        for seed in seeds:
            set_seed(seed)
            print(f"  Seed: {seed}")
            for ablation_name, dst_cfg in ablations.items():
                print(f"    Variant: {ablation_name}")
                dst_cfg_merged = {**dst_common_cfg, **dst_cfg}
                model = build_model(
                    args.model,
                    input_dim=input_dim,
                    hidden_dim=args.hidden_dim,
                    output_dim=output_dim,
                    dst_cfg_overrides=dst_cfg_merged,
                )
                cfg = TrainConfig(
                    epochs=args.epochs,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    use_focal=bool(args.use_focal),
                    focal_gamma=args.focal_gamma,
                    focal_alpha=args.focal_alpha,
                    lambda_contrastive=args.lambda_contrastive,
                    temperature=args.temperature,
                    edge_dropout_rate=args.edge_dropout,
                    feature_mask_rate=args.feature_mask,
                    contrastive_max_nodes=args.contrastive_max_nodes,
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_min_delta=args.early_stopping_min_delta,
                    logit_adjust_tau=args.logit_adjust_tau,
                    device=str(device),
                )
                t0 = time.perf_counter()
                metrics = train_and_evaluate(model, train_pack, test_pack, cfg)
                elapsed = time.perf_counter() - t0
                report = metrics.pop("classification_report")
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "model": args.method_name,
                        "variant": ablation_name,
                        "fit_seconds": float(elapsed),
                        **metrics,
                        "classification_report": report,
                    }
                )

    if not rows:
        print("No ablation rows generated.")
        return

    df = pd.DataFrame(rows)
    raw_csv = out_dir / "ablation_raw.csv"
    df_no_report = df.drop(columns=["classification_report"])
    df_no_report.to_csv(raw_csv, index=False)

    numeric_cols = df_no_report.select_dtypes(include=["number"]).columns.tolist()
    metric_cols = [c for c in numeric_cols if c != "seed"]
    summary = (
        df_no_report.groupby(["dataset", "variant"], as_index=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else str(col) for col in summary.columns
    ]
    summary_csv = out_dir / "ablation_summary_mean_std.csv"
    summary.to_csv(summary_csv, index=False)

    save_json(out_dir / "ablation_reports.json", {"rows": rows})
    print("\nDone.")
    print(f"Raw: {raw_csv}")
    print(f"Summary: {summary_csv}")
    print(f"Reports: {out_dir / 'ablation_reports.json'}")


if __name__ == "__main__":
    main()
