# Baselines And Third-Party Code

| Method | Input adaptation | Binary / multiclass runner |
|---|---|---|
| DIDS | Supplied TemporalData stream and endpoint features | `runners/dids.py` |
| DLGNN | Line graph, one node per original flow | `runners/dlgnn.py` |
| GraphIDS | Graph-specific encoder and downstream flow readout | `runners/graphids.py` |
| EULER | Temporal snapshots and endpoint-embedding flow classifier | `runners/euler.py` |
| E-GraphSAGE | Endpoint neighborhoods with flow attributes | `runners/egraphsage.py` |
| E-ResGAT | Edge-aware graph representation and flow classifier | `runners/eresgat.py` |
| DMGI | Multiplex node embeddings and downstream flow classifier | `runners/dmgi.py` |
| SSDCM | Multiplex contrastive node embeddings and downstream flow classifier | `runners/ssdcm.py` |

Use `run.py train --method METHOD --task binary|multiclass --dataset DATASET`, or call a method module with the same task and dataset arguments. CSE-v2 settings are selected from the configuration within each method, without separate dataset runner files. Analysis commands are consolidated in `runners/analyze.py`.

## Upstream Source Locations

The original baseline source trees are external dependencies. Place the versions used for the experiment under `external/`, or set the corresponding variable:

| Variable | Expected source directory |
|---|---|
| `DIDS_CODE_PATH` | `external/dids_mfl` |
| `EULER_BENCH` | `external/Euler-main/benchmarks` |
| `EULER_PATH` | `external/Euler-main` or its `benchmarks/` directory |
| `DMGI_PATH` | `external/DMGI-master` |
| `SSDCM_PATH` | `external/ssdcm-main` |
| `ERESGAT_PATH` | `external/E-ResGAT-master` |

Record the upstream Git commit, license, local changes and dependency versions alongside each experiment. The exact historical upstream revisions are not inferred from folder names. DLGNN support and the GraphIDS components already included in `src/` remain adapted baseline code; they are not claimed as original ST-HyMGNN contributions. Retain upstream copyright and license notices when importing additional source trees. No repository-wide third-party relicensing is implied.

The historical DIDS group-A CSE-v2 recipe requires an explicit check of its grouped seven-class stream and held-out event IDs. It is blocked by default until that check is complete. Selecting `--device cpu` hides CUDA only from the launched child process; it does not alter another training process or the system environment.

## Structure References

The compact separation between source, configuration and execution instructions follows common research artifacts, including [Orthrus, USENIX Security 2025](https://github.com/ubc-provenance/orthrus), [DeepDRAC, IEEE TIFS 2025](https://github.com/PSY99/DeepDRAC), and [FeCoGraph, IEEE TIFS 2025](https://github.com/MaoPopovich/FeCoGraph). These repositories were consulted for organization, not copied into this release.
