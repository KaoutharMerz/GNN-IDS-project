from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ablation bar plots from ablation_raw.csv.")
    parser.add_argument("--ablation-csv", required=True, help="Path to ablation_raw.csv")
    parser.add_argument("--out-dir", default="", help="Output folder. Default: sibling 'plots'")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ablation_csv = Path(args.ablation_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (ablation_csv.parent / "plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ablation_csv)
    metrics = [m for m in ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "roc_auc_ovr_macro", "roc_auc", "pr_auc"] if m in df.columns]
    agg = df.groupby(["dataset", "variant"], as_index=False)[metrics].mean()

    sns.set_theme(style="whitegrid")
    for dataset in sorted(agg["dataset"].unique()):
        ds = agg[agg["dataset"] == dataset].copy()
        for metric in metrics:
            ds_sorted = ds.sort_values(metric, ascending=False)
            plt.figure(figsize=(8, 4.5))
            ax = sns.barplot(data=ds_sorted, x="variant", y=metric, hue="variant", palette="Set2", legend=False)
            ax.set_title(f"Ablation - {dataset} - {metric}")
            ax.set_xlabel("Variant")
            ax.set_ylabel(metric)
            ax.tick_params(axis="x", rotation=25)
            plt.tight_layout()
            plt.savefig(out_dir / f"{dataset}_{metric}.png", dpi=args.dpi)
            plt.close()

    print("Done.")
    print(f"Plots: {out_dir}")


if __name__ == "__main__":
    main()
