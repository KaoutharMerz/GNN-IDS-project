# Reproducibility Settings

## Data Layout

Set `--data-root` to the directory containing the prepared NF-v2 and NF-v3 graph snapshots.

Expected layout on the HPC environment:

```text
/data-root/
  v2/
    BoT IoT/graphs_v2_701515/
    CICIDS/graphs_v2_701515/
    ToN IoT/graphs_v2_701515/
    UNSW/graphs_v2_701515/
  v3/
    NF BoT IoT/graphs_v3_unified/
    NF CICIDS2018/graphs_v3_unified/
    NF ToN IoT/graphs_v3_unified/
    NF_UNSW_NB15/graphs_v3_unified/
```

## Seeds

The main journal tables use five seeds:

```text
42, 43, 47, 45, 46
```

## Snapshot Protocol

NF-v3 snapshots use non-overlapping 60-second windows based on flow-start timestamps. NF-v2 uses the same windowing configuration on a deterministic row-order surrogate time axis. Splits are chronological and kept fixed across ST-HyMGNN and reproduced baselines.

## Metrics

Binary tables report Macro-F1, Weighted-F1, ROC-AUC, MCC, AUPRC, Balanced Accuracy, G-Mean, and FAR. Multiclass tables report Macro-F1, Weighted-F1, Balanced Accuracy, MCC, macro OvR ROC-AUC, macro AUPRC, FAR, and G-Mean. FAR and G-Mean in multiclass are computed after binarizing predictions as benign versus attack.
