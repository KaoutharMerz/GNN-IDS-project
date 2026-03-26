from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "attack",
    "level",
]

KDD99_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "target",
]

KDD99_ATTACK_TYPES = {
    "normal": "normal",
    "back": "dos",
    "buffer_overflow": "u2r",
    "ftp_write": "r2l",
    "guess_passwd": "r2l",
    "imap": "r2l",
    "ipsweep": "probe",
    "land": "dos",
    "loadmodule": "u2r",
    "multihop": "r2l",
    "neptune": "dos",
    "nmap": "probe",
    "perl": "u2r",
    "phf": "r2l",
    "pod": "dos",
    "portsweep": "probe",
    "rootkit": "u2r",
    "satan": "probe",
    "smurf": "dos",
    "spy": "r2l",
    "teardrop": "dos",
    "warezclient": "r2l",
    "warezmaster": "r2l",
}


def _find_first_existing(root: Path, candidates: Iterable[str]) -> Path:
    for candidate in candidates:
        p = root / candidate
        if p.exists():
            return p
    names = ", ".join(candidates)
    raise FileNotFoundError(f"None of the candidate files exist under {root}: {names}")


def _make_one_hot_encoder() -> OneHotEncoder:
    # sklearn>=1.2 uses sparse_output, older versions use sparse.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _expand_one_hot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        return df
    encoder = _make_one_hot_encoder()
    encoded = encoder.fit_transform(df[[col]])
    categories = [str(cat) for cat in encoder.categories_[0]]
    col_names = [f"{col}_{cat}" for cat in categories]
    encoded_df = pd.DataFrame(encoded, index=df.index, columns=col_names)
    return pd.concat([df.drop(columns=[col]), encoded_df], axis=1)


def load_nsl_kdd(root: Path) -> pd.DataFrame:
    train_path = _find_first_existing(root, ["KDDTrain+.txt"])
    test_path = _find_first_existing(root, ["KDDTest+.txt"])

    train_data = pd.read_csv(train_path, header=None)
    test_data = pd.read_csv(test_path, header=None)
    train_data.columns = NSL_KDD_COLUMNS
    test_data.columns = NSL_KDD_COLUMNS

    df = pd.concat([train_data, test_data], ignore_index=True)
    labels_dict = {"normal": 0, "neptune": 1}
    df["attack"] = df["attack"].apply(lambda x: labels_dict.get(x, 2)).astype("int32")
    if "level" in df.columns:
        df = df.drop(columns=["level"])
    return df


def load_unsw_nb15(root: Path, *, keep_attack_cat: bool = False) -> pd.DataFrame:
    features_path = _find_first_existing(
        root,
        ["NUSW-NB15_features.csv", "UNSW-NB15_features.csv"],
    )

    all_parts = []
    for i in range(1, 5):
        csv_path = root / f"UNSW-NB15_{i}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing UNSW split file: {csv_path}")
        all_parts.append(pd.read_csv(csv_path, header=None, low_memory=False))
    df = pd.concat(all_parts).reset_index(drop=True)

    feat_df = pd.read_csv(features_path, encoding="ISO-8859-1")
    feat_df["Name"] = (
        feat_df["Name"]
        .astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.lower()
    )
    df.columns = feat_df["Name"]

    todrop = [
        "sloss",
        "dloss",
        "dwin",
        "ct_src_dport_ltm",
        "ct_dst_src_ltm",
        "ct_ftp_cmd",
        "ct_srv_dst",
    ]
    existing_drop = [c for c in todrop if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    if "sbytes" in df.columns and "dbytes" in df.columns:
        df["network_bytes"] = df["sbytes"] + df["dbytes"]

    if keep_attack_cat:
        if "attack_cat" in df.columns:
            # Leakage/label-sanity guard:
            # In UNSW multiclass, some normal flows can have missing attack_cat.
            # We explicitly keep them as "normal" instead of letting generic NaN
            # dropping remove an entire class view.
            if "label" in df.columns:
                label_num = pd.to_numeric(df["label"], errors="coerce")
                missing_attack_cat = df["attack_cat"].isna() | (
                    df["attack_cat"].astype(str).str.strip() == ""
                )
                df.loc[label_num.eq(0) & missing_attack_cat, "attack_cat"] = "normal"
            df["attack_cat"] = df["attack_cat"].fillna("unknown_attack").astype(str).str.strip()

        # Critical leakage fix for multiclass:
        # the binary label (normal/attack) is the collapsed target and leaks
        # target information when attack_cat is used as target.
        if "label" in df.columns:
            df = df.drop(columns=["label"])
    elif "attack_cat" in df.columns:
        df = df.drop(columns=["attack_cat"])

    for col in ["proto", "service", "state"]:
        df = _expand_one_hot(df, col)

    return df


def _resolve_kdd_file(root: Path, file_name: str) -> Path:
    """Resolve KDD file path when users accidentally place it inside similarly named folders."""
    direct_candidates = [
        file_name,
        "kddcup.data_10_percent.gz",
        "kddcup.data_10_percent",
        "kddcup.data.gz",
        "kddcup.data",
    ]
    for candidate in direct_candidates:
        p = root / candidate
        if p.is_file():
            return p
        if p.is_dir():
            # Common case: folder named "kddcup.data_10_percent.gz" containing extracted file.
            nested_candidates = [
                p / "kddcup.data_10_percent.gz",
                p / "kddcup.data_10_percent",
                p / "kddcup.data.gz",
                p / "kddcup.data",
            ]
            for nested in nested_candidates:
                if nested.is_file():
                    return nested
            recursive_files = [x for x in p.rglob("*") if x.is_file()]
            if recursive_files:
                return recursive_files[0]

    recursive_patterns = [
        "**/kddcup.data_10_percent.gz",
        "**/kddcup.data_10_percent",
        "**/kddcup.data.gz",
        "**/kddcup.data",
    ]
    for pattern in recursive_patterns:
        matches = [x for x in root.glob(pattern) if x.is_file()]
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not resolve a KDD data file under {root}. "
        "Expected one of: kddcup.data_10_percent.gz, kddcup.data_10_percent, kddcup.data.gz, kddcup.data."
    )


def load_kdd_cup_99(root: Path, file_name: str = "kddcup.data_10_percent.gz") -> pd.DataFrame:
    data_path = _resolve_kdd_file(root, file_name)
    df = pd.read_csv(data_path, names=KDD99_COLUMNS)

    def to_attack_type(value: str) -> str:
        attack = str(value).rstrip(".")
        return KDD99_ATTACK_TYPES.get(attack, "unknown")

    df["Attack Type"] = df["target"].apply(to_attack_type)

    # Critical leakage fix:
    # "target" is the raw attack label from which "Attack Type" is derived.
    # Keeping it as feature would make classification near-trivial.
    if "target" in df.columns:
        df = df.drop(columns=["target"])
    return df


def load_cicids2017(root: Path, files: list[str] | None = None) -> pd.DataFrame:
    if not files:
        files = ["Wednesday-workingHours.pcap_ISCX.csv"]

    paths = []
    for file_name in files:
        path = root / file_name
        if not path.exists():
            raise FileNotFoundError(f"Missing CICIDS file: {path}")
        paths.append(path)

    frames = [pd.read_csv(path, low_memory=False) for path in paths]
    return pd.concat(frames, ignore_index=True)


def load_dataset(
    dataset: str,
    root: Path,
    *,
    cicids_files: list[str] | None = None,
    kdd_file: str = "kddcup.data_10_percent.gz",
    unsw_multiclass: bool = False,
) -> pd.DataFrame:
    dataset = dataset.lower()
    if dataset == "nsl_kdd":
        return load_nsl_kdd(root)
    if dataset == "unsw_nb15":
        return load_unsw_nb15(root, keep_attack_cat=unsw_multiclass)
    if dataset == "cicids2017":
        return load_cicids2017(root, files=cicids_files)
    if dataset == "kdd_cup_99":
        return load_kdd_cup_99(root, file_name=kdd_file)
    raise ValueError(f"Unsupported dataset: {dataset}")
