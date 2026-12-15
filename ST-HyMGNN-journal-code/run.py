from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def load_experiments():
    return json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))


def commands_for(args):
    config = load_experiments()
    key = f"{args.method}.{args.task}.{args.dataset}"
    if key not in config["experiments"]:
        raise ValueError(f"No verified recipe for {key}. See docs/reproducibility.md.")
    recipe = config["experiments"][key]
    if recipe.get("verification") == "required" and not args.allow_unverified and not args.dry_run:
        raise ValueError(f"{key} needs checkpoint/config verification; use --dry-run to inspect it.")
    fixed = [sys.executable, "-m", "runners." + recipe["runner"], "--pipeline", recipe["pipeline"]] + recipe.get("args", [])
    if recipe.get("data_root", True):
        fixed += ["--data-root", str(Path(args.data_root).resolve())]
    if recipe.get("data_file"):
        fixed += ["--data-path", str(Path(args.data_root).resolve() / recipe["data_file"])]
    if recipe.get("device", True):
        fixed += ["--device", args.device]
    seeds = args.seeds or config["seeds"]
    if recipe.get("seed_option", "--seeds") == "--seed":
        return [fixed + ["--seed", str(seed)] for seed in seeds]
    return [fixed + ["--seeds"] + [str(seed) for seed in seeds]]


def environment(data_root, device=None):
    root = str(Path(data_root).resolve())
    env = os.environ.copy()
    env.update(GRAPHIDS_DATA_ROOT=root, GRAPHIDS_WORKSPACE=str(ROOT),
               DIDS_DATA_ROOT=str(Path(root) / "dids_td"),
               CSE_DATA_PATH=str(Path(root) / "dids_td/NF-CSE-CIC-IDS2018-v2_grouped7.pt"),
               PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "runners"), env.get("PYTHONPATH", "")]))
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    external = ROOT / "external"
    for name, relative in {"EULER_BENCH":"Euler-main/benchmarks", "EULER_PATH":"Euler-main",
                           "DMGI_PATH":"DMGI-master", "SSDCM_PATH":"ssdcm-main",
                           "ERESGAT_PATH":"E-ResGAT-master", "DIDS_CODE_PATH":"dids_mfl"}.items():
        env.setdefault(name, str(external / relative))
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description="ST-HyMGNN experiment launcher")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List available experiment recipes")
    train = sub.add_parser("train", help="Run a recorded experiment recipe")
    train.add_argument("--method", required=True)
    train.add_argument("--task", choices=["binary", "multiclass"], required=True)
    train.add_argument("--dataset", required=True)
    train.add_argument("--seeds", nargs="+", type=int)
    train.add_argument("--data-root", type=Path, default=ROOT / "data")
    train.add_argument("--device", default="cuda")
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "list":
        for key, item in sorted(load_experiments()["experiments"].items()):
            print(key + (" [verification required]" if item.get("verification") == "required" else ""))
        return
    try:
        commands = commands_for(args)
    except ValueError as error:
        parser.error(str(error))
    for command in commands:
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=environment(args.data_root, args.device), check=True)


if __name__ == "__main__":
    main()
