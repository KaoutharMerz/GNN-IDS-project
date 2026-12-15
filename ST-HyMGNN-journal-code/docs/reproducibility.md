# Reproducibility

## Dataset Identity

The eight journal settings are BoT-v2, CSE-CIC-v2, ToN-v2, UNSW-v2, BoT-v3, CICIDS2018-v3, ToN-v3 and UNSW-v3. CSE-CIC-v2 and CICIDS2018-v3 are different datasets. Never substitute one for the other based on a directory abbreviation.

```text
data/
  dids_td/
    NF-CSE-CIC-IDS2018-v2_grouped7.pt
    NF-UNSW-NB15-v2_3d.pt
    NF-BoT-IoT-v2-v2_our_split.pt
    NF-ToN-IoT-v2-v2_our_split.pt
    NF-BoT-IoT-v3_our_split.pt
    NF-CICIDS2018-v3_our_split.pt
    NF-ToN-IoT-v3_our_split.pt
    NF-UNSW-NB15-v3_our_split.pt
  v2/<dataset>/graphs_v2_701515/
  v3/<dataset>/graphs_v3_unified/
```

The graph-based runners retain their original subdirectory names. Inspect a recipe with `--dry-run` before execution. Set `GRAPHIDS_DATA_ROOT` or use `--data-root`; external baseline paths can be configured with environment variables.

## Partitions And Time

Use the supplied train/validation/test partitions whenever present. A single unpartitioned event stream is split at `int(0.70*N)` and `int(0.85*N)` without reordering. Preprocessing statistics are fitted on training data only.

NF-v3 timestamp-based order and NF-v2 supplied row order are not interchangeable claims. A deterministic row-order surrogate does not establish wall-clock chronology. The new temporal runner requires an explicit time-axis choice and rejects nonmonotonic recorded timestamps. A window of 60 on a row-order axis is measured in surrogate units, not physical seconds.

Do not regenerate snapshots, remap labels, filter test classes or cap test flows to improve a result. Validate saved event IDs, endpoint IDs, label mappings and class support before comparing methods. The launcher never changes running cluster jobs.

## Model Versions

Historical runners retain `our_model/ours_model.py`; CSE-v2 uses its archived `cse_model.py` and support functions. The corrected temporal implementation is `our_model/temporal.py`. The latter uses three keyed GRU banks, five-source attention, pair timestamps, deferred writes and chronological snapshot processing. These state dictionaries are not interchangeable.

The corrected spatial implementation preserves all physical edges in the flow channel and uses an additional motif channel with node-specific softmax fusion. An ablated channel is zeroed rather than rerouted. The geometry ablation removes the residual geometry head, not the concatenation or L2 normalization. Encoder training and frozen-embedding classification are separate stages.

The corrected SupCon-HNM objective includes all positive samples and the selected hard negatives in each anchor's denominator. Two augmented views share the pre-snapshot memory state and are committed once. Memory is reset at the beginning of each split and epoch, not between successive snapshots. Gradients are truncated only at explicit snapshot-group boundaries.

## Parameters And Recorded Results

`configs/recorded_runs.json` stores extracted per-seed parameters and metrics, with SHA-256 hashes of the source metric files. `configs/experiments.json` selects the method, binary/multiclass pipeline and dataset-specific options. Shared defaults and dataset-specific training settings are loaded from `configs/defaults.json`; calculations remain isolated within each method runner.

CIC-v3 and ToN-v3 recorded flow-head runs use a 192-dimensional encoder, pretraining patience 25, head patience 15, head learning rate 0.0003, class-weight power 0.35, and the original flow attributes concatenated to the frozen embedding. Their classifier batch size is 4096. BoT-v2 and other profiles have different settings. A universal 15/20 patience statement does not describe these historical runs.

Some historical configurations and CSE-v2 metric files require remote retrieval. Their recipes are marked `verification: required`, rather than silently reconstructed from test scores. No missing metrics are invented, and no new training result is claimed by this source update.

## Metrics And Figures

Binary columns: Macro-F1, Weighted-F1, ROC-AUC, MCC, AUPRC, Balanced Accuracy, G-Mean, FAR.

Multiclass columns: Macro-F1, Weighted-F1, Balanced Accuracy, MCC, ROC-AUC, macro AUPRC, FAR, G-Mean.

Balanced accuracy is mean recall over observed true classes. Multiclass ROC-AUC and average precision are macro one-versus-rest scores with score columns indexed by integer class ID. FAR and G-Mean reduce all non-benign classes to attack. A missing benign or attack population yields an undefined reduction, not an invented zero.

Use sample standard deviation (`ddof=1`) across the predefined seeds, including unsuccessful seeds when reporting completion. A single available seed has no estimated standard deviation. Missing values are never replaced with another metric.

Separability requires the same event IDs, labels, sampling policy, representation space and normalization across methods. The analysis tool requires explicit `embeddings` or `logits`, does not fall back to probabilities, and uses one shared balanced sample. Its FDR is between-class scatter divided by within-class scatter; I/I is mean distance to the corresponding class centroid divided by mean pairwise centroid distance. These definitions must not be mixed with other distance-ratio conventions. t-SNE coordinates are not used to calculate high-dimensional separability indices.

The `runners.analyze separability` entry point uses this strict protocol. It does not generate proxy embeddings from probability vectors. Original predictions that lack event IDs must be matched to the source stream before a shared-sample comparison can be verified.

## Verification Boundary

CPU tests validate code and protocol properties; they do not constitute a rerun of the journal experiments. Exact numerical reproduction also requires the original data, preprocessing state, upstream baseline commits, checkpoint versions and runtime environment. A final publication tag should record these artifacts explicitly.
