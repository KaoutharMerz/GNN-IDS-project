# Journal Experiment Commands

Set the data root before running experiments:

```bash
DATA_ROOT=/path/to/data
SEEDS="42 43 47 45 46"
```

## ST-HyMGNN

Binary NF-v2:

```bash
for SEED in $SEEDS; do
  python run_our_supcon_v2.py --datasets bot cic ton unsw --seed "$SEED" --device cuda --data-root "$DATA_ROOT"
done
```

Binary NF-v3:

```bash
python run_our_supcon_v3.py --datasets bot cic ton unsw --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
```

Multiclass NF-v2/NF-v3:

```bash
python run_our_supcon_mc_all.py \
  --datasets bot_v2 ton_v2 unsw_v2 bot_v3 cic_v3 ton_v3 unsw_v3 \
  --seeds $SEEDS \
  --device cuda \
  --data-root "$DATA_ROOT"
```

Strong multiclass profile used for selected final runs:

```bash
python run_our_supcon_mc_all.py \
  --datasets bot_v2 cic_v3 ton_v3 \
  --seeds $SEEDS \
  --device cuda \
  --data-root "$DATA_ROOT" \
  --profile strong_mc \
  --out-method our_supcon_mc_flowhead \
  --head-use-flow-features \
  --class-weight-power 0.75 \
  --val-metric macro_weighted \
  --calibrate-bias
```

## Baselines

DIDS:

```bash
python run_dids_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_dids_multiclass.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
```

DLGNN:

```bash
python run_dlgnn_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT" --supervised
python run_dlgnn_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT" --supervised
```

GraphIDS:

```bash
python run_graphids_our_split.py --datasets bot cic ton unsw --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_graphids_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
```

EULER, E-GraphSAGE, E-ResGAT, DMGI, and SSDCM:

```bash
python run_euler_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_euler_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_egraphsage_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_egraphsage_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_eresgat_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_eresgat_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_dmgi_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_dmgi_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_ssdcm_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
python run_ssdcm_mc_all.py --datasets bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 --seeds $SEEDS --device cuda --data-root "$DATA_ROOT"
```

## Tables and Audits

```bash
python postprocess_all_results.py
python postprocess_mc_results.py
python audit_auprc_and_complete_table.py
python make_latex_result_tables.py
python run_separability.py
```
