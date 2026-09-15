# -*- coding: utf-8 -*-
"""
dataloaders_presplit.py
Variant of NetFlowDataset that reads pre-split CSVs
(train_rows.csv / val_rows.csv / test_rows.csv) produced by our
70/15/15 chronological-per-class split, instead of re-splitting from
the original raw CSV.

This ensures a fair comparison: GraphIDS and our supervised model
are evaluated on EXACTLY the same rows, same temporal split order.

Unchanged from original: MinMaxScaler fitted on train-benign,
clip to [-10, 10], global node_map across all splits, PyG Data format.
"""

import os
import pickle
import shutil

import numpy as np
import pandas as pd
import torch
import torch_geometric
from sklearn.preprocessing import MinMaxScaler
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import Data

torch.serialization.add_safe_globals(
    [
        torch_geometric.data.data.DataEdgeAttr,
        torch_geometric.data.data.DataTensorAttr,
        torch_geometric.data.storage.GlobalStorage,
    ]
)

# Columns that are NEVER edge features
_ALWAYS_EXCLUDE = {
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "Attack",
    "Label",
    "y_multi",
    "y_binary",
    "time_bin",
}


def collate_fn(batch):
    sequences, masks = zip(*batch, strict=False)
    sequences_padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    masks_padded = pad_sequence(masks, batch_first=True, padding_value=0)
    return sequences_padded, masks_padded


class SequentialDataset(TorchDataset):
    def __init__(self, data, window, device, step=None):
        self.data = data
        self.window = window
        self.device = device
        self.step = window if step is None else step

    def __getitem__(self, index):
        start_idx = index * self.step
        end_idx = min(start_idx + self.window, len(self.data))
        x = self.data[start_idx:end_idx].to(self.device)
        mask = torch.ones_like(x, dtype=torch.bool).to(self.device)
        return x, mask

    def __len__(self):
        return max(0, (len(self.data) - 1) // self.step + 1)


class PreSplitNetFlowDataset:
    """
    Loads a NF v3 dataset from our pre-split CSVs and builds static
    PyG graphs with the same preprocessing as GraphIDS (MinMaxScaler,
    clip, global node_map).

    Args:
        split_dir   : directory containing train_rows.csv, val_rows.csv,
                      test_rows.csv (our graphs_v3_unified/ folder)
        processed_dir: where to cache the .pt graph files
        data_type   : 'benign' (GraphIDS default) — train on benign only;
                      'mixed' — train on all flows
        force_reload: delete cache and reprocess from scratch
    """

    def __init__(
        self,
        split_dir: str,
        processed_dir: str,
        data_type: str = "benign",
        force_reload: bool = False,
    ):
        self.split_dir = split_dir
        self.processed_dir = processed_dir
        self.data_type = data_type

        if force_reload and os.path.exists(processed_dir):
            print(f"Force reload: removing {processed_dir}")
            shutil.rmtree(processed_dir)

        if self._needs_processing():
            self._process()

        self.train_graph = torch.load(os.path.join(processed_dir, "train.pt"))[0]
        self.val_graph   = torch.load(os.path.join(processed_dir, "val.pt"))[0]
        self.test_graph  = torch.load(os.path.join(processed_dir, "test.pt"))[0]

    # ------------------------------------------------------------------
    def _needs_processing(self):
        for f in ["train.pt", "val.pt", "test.pt"]:
            if not os.path.exists(os.path.join(self.processed_dir, f)):
                return True
        return False

    # ------------------------------------------------------------------
    def _process(self):
        print(f"Building static graphs from {self.split_dir} ...")
        os.makedirs(self.processed_dir, exist_ok=True)

        df_train = pd.read_csv(os.path.join(self.split_dir, "train_rows.csv"))
        df_val   = pd.read_csv(os.path.join(self.split_dir, "val_rows.csv"))
        df_test  = pd.read_csv(os.path.join(self.split_dir, "test_rows.csv"))

        # Replace inf/nan
        for df in (df_train, df_val, df_test):
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)

        # Select edge features (49 numeric columns, no IPs/timestamps/labels)
        edge_features = [c for c in df_train.columns if c not in _ALWAYS_EXCLUDE]
        print(f"  Edge features ({len(edge_features)}): {edge_features[:5]} ...")

        # Fit MinMaxScaler on benign training rows only (same as GraphIDS)
        scaler_path = os.path.join(self.processed_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
            print("  Loaded cached scaler.")
        else:
            if self.data_type == "benign":
                fit_df = df_train[df_train["Label"] == 0]
            else:
                fit_df = df_train
            scaler = MinMaxScaler()
            scaler.fit(fit_df[edge_features])
            with open(scaler_path, "wb") as f:
                pickle.dump(scaler, f)
            print(f"  Scaler fitted on {len(fit_df)} benign train rows.")

        # Scale and clip (GraphIDS clips val/test to [-10, 10])
        df_train[edge_features] = np.clip(scaler.transform(df_train[edge_features]), -10, 10)
        df_val[edge_features]   = np.clip(scaler.transform(df_val[edge_features]),   -10, 10)
        df_test[edge_features]  = np.clip(scaler.transform(df_test[edge_features]),  -10, 10)

        # Phase 1 benign-only: filter train to benign edges when data_type=="benign"
        # (val/test keep all edges for evaluation)
        df_train_graph = df_train[df_train["Label"] == 0].copy() if self.data_type == "benign" else df_train
        n_att_train = int((df_train["Label"] != 0).sum())
        print(f"  Train graph: {len(df_train_graph)} edges "
              f"({'benign-only, ' + str(n_att_train) + ' attacks excluded' if self.data_type == 'benign' else 'mixed'})")

        # Build global node map (all splits together — same as GraphIDS)
        # Node map uses full df_train so IPs from attack flows are still mapped
        all_ips = pd.concat([
            df_train["IPV4_SRC_ADDR"], df_train["IPV4_DST_ADDR"],
            df_val["IPV4_SRC_ADDR"],   df_val["IPV4_DST_ADDR"],
            df_test["IPV4_SRC_ADDR"],  df_test["IPV4_DST_ADDR"],
        ])
        unique_nodes = all_ips.unique()
        node_map = {node: i for i, node in enumerate(unique_nodes)}
        num_nodes = len(node_map)
        print(f"  Nodes: {num_nodes} | Train edges: {len(df_train)} | "
              f"Val edges: {len(df_val)} | Test edges: {len(df_test)}")

        # Build and save PyG Data objects
        for split_name, df_split in [("train", df_train_graph), ("val", df_val), ("test", df_test)]:
            src_nodes = np.array([node_map[ip] for ip in df_split["IPV4_SRC_ADDR"]])
            dst_nodes = np.array([node_map[ip] for ip in df_split["IPV4_DST_ADDR"]])
            edge_index  = torch.tensor(np.array([src_nodes, dst_nodes]), dtype=torch.long)
            edge_attr   = torch.tensor(df_split[edge_features].values, dtype=torch.float)
            edge_labels = torch.tensor(df_split["Label"].values, dtype=torch.long)
            x = torch.ones(num_nodes, edge_attr.shape[1], dtype=torch.float)
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                edge_labels=edge_labels,
                num_nodes=num_nodes,
            )
            torch.save([data], os.path.join(self.processed_dir, f"{split_name}.pt"))
            print(f"  Saved {split_name}.pt  ({len(df_split)} edges)")

        print("Done processing.")

    # ------------------------------------------------------------------
    @property
    def num_node_features(self):
        return self.train_graph.x.shape[1]

    @property
    def num_edge_features(self):
        return self.train_graph.edge_attr.shape[1]

    @property
    def num_nodes(self):
        return self.train_graph.num_nodes
