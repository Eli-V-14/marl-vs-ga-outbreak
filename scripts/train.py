"""Train a hive (co-evolution or baseline).

    python -m scripts.train --config configs/coevo.yaml
    python -m scripts.train --config configs/baseline.yaml
    python -m scripts.train --config configs/coevo.yaml --set seed=1 --set env.alpha=0.25 --out runs/a025_s1

--set: dotted overrides (value parsed as YAML), repeatable. Default output: runs/<name>_s<seed>.
"""
import argparse

from outbreak.config import load_config
from outbreak.coevo import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config(args.config, args.overrides)
    out = args.out or f"runs/{cfg['name']}_s{cfg['seed']}"
    print(f"training {cfg['name']} ({cfg['mode']}) -> {out}", flush=True)
    run(cfg, out)


if __name__ == "__main__":
    main()
