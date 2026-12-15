import sys
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runners"))


def load_defaults(method, pipeline):
    data = json.loads((ROOT / 'configs/defaults.json').read_text(encoding='utf-8'))
    return data[method][pipeline]


def invoke(method, pipeline, factory, argv):
    previous = sys.argv
    try:
        sys.argv = ['runners.' + method, *argv]
        if method == 'sthymgnn' and pipeline == 'temporal':
            return factory()
        entrypoint = factory(load_defaults(method, pipeline))
        return entrypoint()
    finally:
        sys.argv = previous


def dispatch(method, pipelines, argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if '--pipeline' not in args:
        from run import main
        return main(['train', '--method', method, *args])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--pipeline', choices=sorted(pipelines), required=True)
    selected, remaining = parser.parse_known_args(args)
    return invoke(method, selected.pipeline, pipelines[selected.pipeline], remaining)
