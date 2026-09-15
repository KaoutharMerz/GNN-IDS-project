# -*- coding: utf-8 -*-
"""
dids_setup.py  —  Configuration CENTRALE, FIXE pour TOUTES les expériences.
Ne jamais modifier entre deux runs (garantit la reproductibilité).

Groupes de datasets :
  A — DIDS-compat  : NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2, DNN-EdgeIIoT, CIC-ToN-IoT
  B — Additional V2: NF-BoT-IoT-v2, NF-ToN-IoT-v2
  C — NF-V3        : NF-BoT-IoT-v3, NF-CICIDS2018-v3, NF-ToN-IoT-v3, NF-UNSW-NB15-v3

Source de données par baseline :
  - DIDS-MFL       : Groupe A → .pt direct | Groupes B/C → rows.csv → TemporalData
  - GraphIDS        : Groupe A → .pt → static graph | Groupes B/C → nos graphs 701515
  - DLGNN           : Groupe A → .pt → line graphs  | Groupes B/C → nos graphs → line graphs
  - ST-HyMGNN       : Groupe A UNSW/CSE → nos graphs 701515 | EdgeIIoT/CIC-ToN → .pt adapt
                      Groupes B/C → nos graphs 701515 / v3_unified (déjà faits)
"""

import os
from pathlib import Path

# ─── Racines ─────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_DEFAULT_DATA = Path(os.environ.get("GRAPHIDS_DATA_ROOT", str(_HERE / "data")))

WORKSPACE   = Path(os.environ.get("GRAPHIDS_WORKSPACE", str(_HERE)))
DIDS_DATA   = Path(os.environ.get("DIDS_DATA_ROOT", str(_DEFAULT_DATA / "dids_td")))
DIDS_CODE   = Path(os.environ.get("DIDS_CODE_PATH", str(_HERE / "external" / "dids_mfl")))
NF_V2_ROOT  = Path(os.environ.get("NF_V2_ROOT", str(_DEFAULT_DATA / "v2")))
NF_V3_ROOT  = Path(os.environ.get("NF_V3_ROOT", str(_DEFAULT_DATA / "v3")))
RESULTS_DIR = WORKSPACE / "results"
DLGNN_SCRIPT = Path(os.environ.get("DLGNN_SCRIPT", str(WORKSPACE / "dlgnn.py")))

# ─── Split de référence (FIXE) ────────────────────────────────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15

# ─── Seeds ────────────────────────────────────────────────────────────────────
SEEDS_DIDS_COMPAT = [42, 43, 44, 45, 46]        # 5 runs — Groupe A
SEEDS_ADD_V2      = [42, 43, 47, 45, 46]        # 5 runs — Groupe B
SEEDS_V3          = [42, 43, 47, 45, 46]        # 5 runs — Groupe C

# ─── Groupe A — DIDS-compat ──────────────────────────────────────────────────
DIDS_COMPAT = {
    "unsw": {
        "nice":       "NF-UNSW-NB15-v2",
        "pt":         DIDS_DATA / "NF-UNSW-NB15-v2_3d.pt",
        "our_graphs": NF_V2_ROOT / "UNSW"    / "graphs_v2_701515",
        "n_msg":      41,
        "seeds":      SEEDS_DIDS_COMPAT,
    },
    "cse": {
        "nice":       "NF-CSE-CIC-IDS2018-v2",
        "pt":         DIDS_DATA / "NF-CSE-CIC-IDS2018-v2_3d(1).pt",
        "our_graphs": NF_V2_ROOT / "CICIDS"  / "graphs_v2_701515",
        "n_msg":      41,
        "seeds":      SEEDS_DIDS_COMPAT,
    },
    "edge": {
        "nice":       "DNN-EdgeIIoT",
        "pt":         DIDS_DATA / "DNN-EdgeIIoT-dataset.pt",
        "our_graphs": None,   # pas de graphs V2 pour EdgeIIoT
        "n_msg":      None,   # détecté à l'exécution depuis .pt
        "seeds":      SEEDS_DIDS_COMPAT,
    },
    "ton_cic": {
        "nice":       "CIC-ToN-IoT",
        "pt":         DIDS_DATA / "CIC-ToN-IoT.pt",
        "our_graphs": None,   # NF-ToN-v2 utilisé pour les autres baselines
        "n_msg":      None,
        "seeds":      SEEDS_DIDS_COMPAT,
    },
}

# ─── Groupe B — Additional V2 ─────────────────────────────────────────────────
ADDITIONAL_V2 = {
    "bot_v2": {
        "nice":       "NF-BoT-IoT-v2",
        "pt":         None,
        "our_graphs": NF_V2_ROOT / "BoT IoT" / "graphs_v2_701515",
        "n_msg":      41,
        "seeds":      SEEDS_ADD_V2,
    },
    "ton_v2": {
        "nice":       "NF-ToN-IoT-v2",
        "pt":         None,
        "our_graphs": NF_V2_ROOT / "ToN IoT" / "graphs_v2_701515",
        "n_msg":      41,
        "seeds":      SEEDS_ADD_V2,
    },
    "unsw_v2": {
        "nice":       "NF-UNSW-NB15-v2",
        "pt":         DIDS_DATA / "NF-UNSW-NB15-v2_3d.pt",
        "our_graphs": NF_V2_ROOT / "UNSW" / "graphs_v2_701515",
        "n_msg":      41,
        "seeds":      SEEDS_DIDS_COMPAT,
    },
}

# ─── Groupe C — NF-V3 ─────────────────────────────────────────────────────────
V3_DATASETS = {
    "bot_v3": {
        "nice":       "NF-BoT-IoT-v3",
        "pt":         None,
        "our_graphs": NF_V3_ROOT / "NF BoT IoT"    / "graphs_v3_unified",
        "n_msg":      49,
        "seeds":      SEEDS_V3,
    },
    "cic_v3": {
        "nice":       "NF-CICIDS2018-v3",
        "pt":         None,
        "our_graphs": NF_V3_ROOT / "NF CICIDS2018"  / "graphs_v3_unified",
        "n_msg":      49,
        "seeds":      SEEDS_V3,
    },
    "ton_v3": {
        "nice":       "NF-ToN-IoT-v3",
        "pt":         None,
        "our_graphs": NF_V3_ROOT / "NF ToN IoT"     / "graphs_v3_unified",
        "n_msg":      49,
        "seeds":      SEEDS_V3,
    },
    "unsw_v3": {
        "nice":       "NF-UNSW-NB15-v3",
        "pt":         None,
        "our_graphs": NF_V3_ROOT / "NF_UNSW_NB15"   / "graphs_v3_unified",
        "n_msg":      49,
        "seeds":      SEEDS_V3,
    },
}

ALL_DATASETS = {**DIDS_COMPAT, **ADDITIONAL_V2, **V3_DATASETS}

# ─── Hyperparams DIDS-MFL (binary.py original) ───────────────────────────────
DIDS_HP = {
    "emb_dim":    128,
    "batch_size": 200,
    "lr":         0.0001,
    "epochs":     10,
    "patience":   5,
    "neighbor_size": 10,
    "loss_label_num": 2,
    "loss_class_num": 10,
    "gind": {
        "num_layers": 1, "alpha": 0.02, "hidden_channels": 128,
        "drop_input": True, "dropout_imp": 0.5, "dropout_exp": 0.0,
        "iter_nums": [36, 4], "linear": True, "double_linear": True,
        "act_imp": "tanh", "act_exp": "elu", "rescale": True,
        "residual": True, "norm": "LayerNorm", "final_reduce": None,
    },
}

# ─── Hyperparams GraphIDS ─────────────────────────────────────────────────────
GRAPHIDS_HP = dict(
    num_epochs=100, patience=30, learning_rate=1e-4,
    weight_decay=0.6, ae_weight_decay=1e-2,
    edim_out=96, ae_embedding_dim=64,
    num_heads=4, num_layers=1, dropout=0.0, ae_dropout=0.1,
    mask_ratio=0.15, positional_encoding="None", agg_type="mean",
    window_size=512, step_percent=1.0,
    fanout=32768, batch_size=16384, ae_batch_size=64,
    data_type="benign",
)
GRAPHIDS_DS_OVERRIDE = {
    "cse":    dict(edim_out=64, ae_embedding_dim=32, dropout=0.5, ae_dropout=0.2),
    "cic_v3": dict(edim_out=64, ae_embedding_dim=32, dropout=0.5, ae_dropout=0.2),
}

# ─── Hyperparams DLGNN ────────────────────────────────────────────────────────
DLGNN_HP = dict(
    hidden_dim=50, num_layers=10, alpha=0.1, theta=0.5,
    dropout=0.10, drop_edge=0.10,
    lr=1e-3, weight_decay=1e-3,
    epochs=70, patience=14,
    label_ratio=0.30,   # semi-supervisé 30%
    seq_len=64, overlap=0.50,
)

# ─── Feature columns ──────────────────────────────────────────────────────────
FEAT_COLS_V2 = [
    "L4_SRC_PORT","L4_DST_PORT","PROTOCOL","L7_PROTO","IN_BYTES","IN_PKTS",
    "OUT_BYTES","OUT_PKTS","TCP_FLAGS","CLIENT_TCP_FLAGS","SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS","DURATION_IN","DURATION_OUT","MIN_TTL","MAX_TTL",
    "LONGEST_FLOW_PKT","SHORTEST_FLOW_PKT","MIN_IP_PKT_LEN","MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES","DST_TO_SRC_SECOND_BYTES","RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS","RETRANSMITTED_OUT_BYTES","RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT","DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES","NUM_PKTS_128_TO_256_BYTES","NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES","NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN","TCP_WIN_MAX_OUT","ICMP_TYPE","ICMP_IPV4_TYPE",
    "DNS_QUERY_ID","DNS_QUERY_TYPE","DNS_TTL_ANSWER","FTP_COMMAND_RET_CODE",
]  # 41 features

FEAT_COLS_V3 = FEAT_COLS_V2 + [
    "SRC_TO_DST_IAT_MIN","SRC_TO_DST_IAT_MAX","SRC_TO_DST_IAT_AVG","SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN","DST_TO_SRC_IAT_MAX","DST_TO_SRC_IAT_AVG","DST_TO_SRC_IAT_STDDEV",
]  # 49 features


def get_feat_cols(n_msg):
    if n_msg == 41: return FEAT_COLS_V2
    if n_msg == 49: return FEAT_COLS_V3
    return FEAT_COLS_V2   # fallback
