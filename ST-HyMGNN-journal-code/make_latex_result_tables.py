#!/usr/bin/env python3
"""Create paper-style LaTeX result tables from aggregated experiment CSV.

Input expected:
    results/all_results_summary.csv

Output:
    results/latex_tables/binary_results_table.tex
    results/latex_tables/multiclass_results_table.tex
    results/latex_tables/per_dataset/<dataset>_<task>.tex

The tables follow the journal style requested by the paper draft:
Dataset | Method | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | AUPRC | Bal. Acc. | G-Mean | FAR | Runs
Macro-F1 is treated as the primary metric and the best value per dataset is bolded.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


METHOD_NAMES = {
    "our_supcon": "ST-HyMGNN",
    "our_supcon_mc": "ST-HyMGNN",
    "dmgi_sup": "DMGI",
    "dmgi_mc": "DMGI",
    "graphids": "GraphIDS",
    "graphids_mc": "GraphIDS",
    "graphids_sup": "GraphIDS-Sup",
    "graphids_sup_mc": "GraphIDS-Sup",
    "egraphsage": "E-GraphSAGE",
    "egraphsage_mc": "E-GraphSAGE",
    "euler_sup": "EULER",
    "euler_sup_mc": "EULER",
    "euler": "EULER",
    "euler_mc": "EULER",
    "dids": "DIDS-MFL",
    "dids_multiclass": "DIDS-MFL",
    "dlgnn": "DLGNN",
    "dlgnn_mc": "DLGNN",
    "dlgnn_sup": "DLGNN-Sup",
    "dlgnn_sup_mc": "DLGNN-Sup",
    "dlgnn_mc_cw": "DLGNN-CW",
    "ssdcm_sup": "SSDCM",
    "ssdcm_mc": "SSDCM",
    "eresgat": "E-ResGAT",
    "eresgat_mc": "E-ResGAT",
}

DATASET_NAMES = {
    "v2/bot": "NF-BoT-IoT-v2",
    "v2/ton": "NF-ToN-IoT-v2",
    "v2/unsw": "NF-UNSW-NB15-v2",
    "v2/cse": "NF-CSE-CIC-IDS2018-v2",
    "v2/cic": "NF-CSE-CIC-IDS2018-v2",
    "v2/edge": "EdgeIoT",
    "v2/ton_v2": "NF-ToN-IoT-v2",
    "v3/bot": "NF-BoT-IoT-v3",
    "v3/cic": "NF-CSE-CIC-IDS2018-v3",
    "v3/cse": "NF-CSE-CIC-IDS2018-v3",
    "v3/ton": "NF-ToN-IoT-v3",
    "v3/unsw": "NF-UNSW-NB15-v3",
}

METRICS = [
    ("macro_f1", "Macro-F1"),
    ("weighted_f1", "Weighted-F1"),
    ("roc_auc", "ROC-AUC"),
    ("mcc", "MCC"),
    ("auprc", "AUPRC"),
    ("bal_acc", "Bal. Acc."),
    ("gmean", "G-Mean"),
    ("far", "FAR"),
]


def latex_escape(text: str) -> str:
    repl = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def fmt_mean_std(row: dict, metric: str, bold: bool = False) -> str:
    mean = to_float(row.get(f"{metric}_mean", "nan"))
    std = to_float(row.get(f"{metric}_std", "nan"))
    if not math.isfinite(mean):
        return r"--"
    cell = f"{mean:.4f}"
    if math.isfinite(std):
        cell += rf"$\pm${std:.4f}"
    if bold:
        return rf"\textbf{{{cell}}}"
    return cell


def is_multiclass_method(method: str) -> bool:
    method = method.lower()
    return (
        method.endswith("_mc")
        or "_mc_" in method
        or "multiclass" in method
        or method in {"dids_multiclass", "dlgnn_mc_cw", "euler_sup_mc", "graphids_sup_mc"}
    )


def display_method(method: str) -> str:
    return METHOD_NAMES.get(method, method.replace("_", "-"))


def dataset_key(row: dict) -> str:
    return f"{row['version']}/{row['dataset']}"


def display_dataset(key: str) -> str:
    return DATASET_NAMES.get(key, key)


def load_summary(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sort_rows(rows: list[dict]) -> list[dict]:
    def macro(row: dict) -> float:
        value = to_float(row.get("macro_f1_mean", "nan"))
        return value if math.isfinite(value) else -1.0

    return sorted(rows, key=lambda r: (dataset_key(r), -macro(r), r["method"]))


def make_table(rows: list[dict], task_name: str, caption: str, label: str) -> str:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(dataset_key(row), []).append(row)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"Dataset & Method & Macro-F1 & Weighted-F1 & ROC-AUC & MCC & AUPRC & Bal. Acc. & G-Mean & FAR & Runs \\",
        r"\midrule",
    ]

    for group_idx, (ds_key, ds_rows) in enumerate(sorted(grouped.items())):
        if group_idx > 0:
            lines.append(r"\midrule")
        ds_rows = sort_rows(ds_rows)
        best_macro = max(
            (to_float(r.get("macro_f1_mean", "nan")) for r in ds_rows),
            default=float("nan"),
        )
        ds_name = latex_escape(display_dataset(ds_key))
        n_rows = len(ds_rows)

        for row_idx, row in enumerate(ds_rows):
            method = latex_escape(display_method(row["method"]))
            dataset_cell = rf"\multirow{{{n_rows}}}{{*}}{{{ds_name}}}" if row_idx == 0 else ""
            macro = to_float(row.get("macro_f1_mean", "nan"))
            is_best = math.isfinite(macro) and math.isfinite(best_macro) and abs(macro - best_macro) < 1e-12
            metric_cells = [
                fmt_mean_std(row, metric, bold=(metric == "macro_f1" and is_best))
                for metric, _ in METRICS
            ]
            runs = str(row.get("n", ""))
            lines.append(
                " & ".join([dataset_cell, method, *metric_cells, runs]) + r" \\"
            )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\vspace{{1mm}}\footnotesize{{Macro-F1 is the primary ranking metric for the {latex_escape(task_name)} task. Best Macro-F1 per dataset is highlighted in bold.}}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def write_per_dataset(rows: list[dict], out_dir: Path, task: str):
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(dataset_key(row), []).append(row)

    per_dir = out_dir / "per_dataset"
    per_dir.mkdir(parents=True, exist_ok=True)
    for ds_key, ds_rows in grouped.items():
        safe = re.sub(r"[^A-Za-z0-9]+", "_", ds_key).strip("_").lower()
        caption = f"{task.capitalize()} classification results on {display_dataset(ds_key)}."
        label = f"tab:{task}_{safe}"
        tex = make_table(ds_rows, task, caption, label)
        (per_dir / f"{safe}_{task}.tex").write_text(tex, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, default=Path("results/all_results_summary.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/latex_tables"))
    parser.add_argument("--min-runs", type=int, default=1, help="Keep rows with at least this number of runs.")
    args = parser.parse_args()

    rows = [r for r in load_summary(args.summary_csv) if int(r.get("n", 0)) >= args.min_runs]
    binary = [r for r in rows if not is_multiclass_method(r["method"])]
    multiclass = [r for r in rows if is_multiclass_method(r["method"])]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    binary_tex = make_table(
        binary,
        "binary",
        "Binary classification comparison under the unified local evaluation protocol.",
        "tab:binary_results",
    )
    multiclass_tex = make_table(
        multiclass,
        "multiclass",
        "Global multiclass classification comparison under the unified local evaluation protocol.",
        "tab:multiclass_results",
    )

    (args.out_dir / "binary_results_table.tex").write_text(binary_tex, encoding="utf-8")
    (args.out_dir / "multiclass_results_table.tex").write_text(multiclass_tex, encoding="utf-8")
    write_per_dataset(binary, args.out_dir, "binary")
    write_per_dataset(multiclass, args.out_dir, "multiclass")

    print(f"binary rows: {len(binary)}")
    print(f"multiclass rows: {len(multiclass)}")
    print(f"wrote: {args.out_dir / 'binary_results_table.tex'}")
    print(f"wrote: {args.out_dir / 'multiclass_results_table.tex'}")
    print(f"wrote per-dataset tables in: {args.out_dir / 'per_dataset'}")


if __name__ == "__main__":
    main()
