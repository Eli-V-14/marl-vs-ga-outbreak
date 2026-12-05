"""Experiment configs: YAML files under configs/, with command-line overrides like
    --set env.alpha=0.25 --set schedule.phases=10 --set env.sim.n_humans=30
"""
from pathlib import Path
import copy
import yaml

from outbreak.env import EnvConfig
from outbreak.dqn import DQNConfig
from outbreak.ga import GAConfig

DEFAULTS = {
    "name": "experiment",
    "mode": "coevo",           # "coevo": zombies vs evolving GA humans; "baseline": vs scripted flee
    "seed": 0,
    "device": None,            # None = cuda if available
    "env": {},
    "dqn": {},
    "ga": {},
    "schedule": {
        "phases": 20,              # alternations of (zombie phase, human phase)
        "zombie_decisions": 10_000,  # N: hive decisions per zombie phase
        "ga_generations": 5,       # M: GA generations per human phase
        "eval_eps": 0.05,          # zombie exploration while humans evolve / during evaluation
        "hof_episodes": 4,         # episodes per hall-of-fame matchup
        "hof_window": 0,           # 0 = play every saved population; k = phase 0 + the k newest
        "progress_opponents": ["flee_straight", "huddlers", "loners", "town_criers"],  # fixed check
        "progress_episodes": 3,    # episodes per progress opponent per phase (0 = off)
        "figures": True,           # redraw figures/ after every phase
        "reel": True,              # record one replay per phase for the evolution reel
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_override(cfg, item):
    """item like 'env.sim.n_humans=30'; the value is parsed as YAML (numbers, bools, lists)."""
    key, val = item.split("=", 1)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(val)
    return cfg


def _read(path):
    """Read a YAML config; a top-level `base: other.yaml` (relative to this file) is loaded first
    and this file is layered on top of it."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("base", None)
    return _merge(_read(path.parent / base), data) if base else data


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = _merge(cfg, _read(path))
    for item in overrides:
        apply_override(cfg, item)
    if cfg["mode"] not in ("coevo", "baseline"):
        raise ValueError(f"unknown mode {cfg['mode']!r}")
    return cfg


def build(cfg):
    """Typed config objects from a config dict."""
    return EnvConfig.from_dict(cfg["env"]), DQNConfig.from_dict(cfg["dqn"]), GAConfig.from_dict(cfg["ga"])


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
