"""Cross-play matrix for one co-evolution run: every hall-of-fame zombie vs every hall-of-fame
human population. Steady improvement down the diagonal = real progress; a striped or rotating
pattern = cycling.

    python -m scripts.crossplay runs/coevo_s0 --episodes 4 --every 2
"""
import argparse
from pathlib import Path

from outbreak.config import load_config, build
from outbreak.evaluate import crossplay


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--every", type=int, default=1, help="use every k-th checkpoint")
    args = p.parse_args()
    env_cfg, _, _ = build(load_config(Path(args.run_dir) / "config.yaml"))
    mat = crossplay(args.run_dir, env_cfg, args.episodes, every=args.every)
    mat.to_csv(Path(args.run_dir) / "crossplay.csv")
    print(mat.round(2))


if __name__ == "__main__":
    main()
