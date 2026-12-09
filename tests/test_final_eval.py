"""Final-model evaluation and phase videos, on fake tiny runs (untrained networks, short episodes)."""
import json
import os
import numpy as np
import pandas as pd
import pytest

from outbreak.config import load_config, save_config, build
from outbreak.dqn import HiveDQN, DQNConfig
from outbreak.env import OutbreakEnv
from outbreak import final_eval as fe

OPPS = ["flee_straight", "loners"]


def fake_run(runs_root, prefix, seed, n_phases=2):
    """A run folder shaped like rosie/train.sbatch output: config.yaml, hof/, zombies_final.pt."""
    run = runs_root / f"{prefix}_s{seed}"
    cfg = load_config(overrides=["env.sim.max_steps=40", "env.sim.n_humans=6", "env.sim.n_zombies=2"])
    save_config(cfg, run / "config.yaml")
    env_cfg, _, _ = build(cfg)
    env = OutbreakEnv(env_cfg)
    n = env_cfg.sim.n_humans + env_cfg.sim.n_zombies
    for p in range(n_phases):
        agent = HiveDQN(env.board_shape, n, DQNConfig(buffer_size=1, width=8), device="cpu", seed=p)
        agent.save(run / "hof" / f"zombies_p{p:03d}.pt", extra={"phase": p})
    agent.save(run / "zombies_final.pt", extra={"phase": n_phases - 1})
    return run


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    for t in (0, 1):
        fake_run(root, "rosie_coevo", t)
        fake_run(root, "rosie_baseline", t)
    return root


def test_paths_and_folder_names(runs, tmp_path):
    p = fe.run_paths(0, "co-evolution", runs)
    assert p.model == "coevo" and p.label == "co-evolution"
    assert p.run_dir == runs / "rosie_coevo_s0"
    assert fe.run_paths(2, "base", runs).run_dir == runs / "rosie_baseline_s2"
    assert fe.eval_dir("R", 1, "baseline", 4).as_posix() == "R/training_1/base/evaluation_4"
    with pytest.raises(FileNotFoundError, match="not.*finished|finished"):
        fe.run_paths(2, "coevo", runs).check()        # training seed 2 isn't trained
    with pytest.raises(ValueError):
        fe.run_paths(0, "ppo", runs)


def test_evaluation_writes_the_agreed_layout(runs, tmp_path):
    out = tmp_path / "final_eval"
    for t in (0, 1):
        for m in ("coevo", "baseline"):
            for e in (3, 4, 5):
                fe.evaluate_final(fe.run_paths(t, m, runs), e, 2, out, OPPS, verbose=False)
    for t in (0, 1):
        for label in ("co-evolution", "base"):
            for e in (3, 4, 5):
                d = out / f"training_{t}" / label / f"evaluation_{e}"
                assert {f.name for f in d.iterdir()} == {"episodes.csv", "summary.csv", "meta.json"}
    d = out / "training_0" / "base" / "evaluation_3"
    ep = pd.read_csv(d / "episodes.csv")
    assert len(ep) == 2 * len(OPPS)
    assert set(ep.opponent) == set(OPPS)
    assert ep.loc[ep.opponent == "flee_straight", "trained_against"].all()   # base trained on it
    meta = json.loads((d / "meta.json").read_text())
    assert meta["training_seed"] == 0 and meta["evaluation_seed"] == 3 and meta["model"] == "base"
    assert meta["checkpoint"].endswith("rosie_baseline_s0/zombies_final.pt")
    summ = pd.read_csv(d / "summary.csv")
    assert list(summ.opponent) == OPPS + ["ALL"]


def test_both_models_get_identical_maps(runs, tmp_path):
    out = tmp_path / "e"
    a = fe.evaluate_final(fe.run_paths(0, "coevo", runs), 4, 2, out, OPPS, verbose=False)
    b = fe.evaluate_final(fe.run_paths(0, "baseline", runs), 4, 2, out, OPPS, verbose=False)
    assert (a.map_seed.to_numpy() == b.map_seed.to_numpy()).all()
    c = fe.evaluate_final(fe.run_paths(0, "coevo", runs), 5, 2, out, OPPS, verbose=False)
    assert not set(a.map_seed) & set(c.map_seed)                            # eval seeds don't overlap


def test_evaluation_is_reproducible_and_skips_finished(runs, tmp_path):
    p = fe.run_paths(0, "coevo", runs)
    a = fe.evaluate_final(p, 3, 2, tmp_path / "x", OPPS, verbose=False)
    assert fe.evaluate_final(p, 3, 2, tmp_path / "x", OPPS, verbose=False) is None   # skipped
    b = fe.evaluate_final(p, 3, 2, tmp_path / "x", OPPS, force=True, verbose=False)
    pd.testing.assert_frame_equal(a, b)


def test_collect_combines_whatever_exists(runs, tmp_path):
    out = tmp_path / "c"
    assert fe.collect(out).empty
    fe.evaluate_final(fe.run_paths(0, "coevo", runs), 3, 1, out, OPPS, verbose=False)
    fe.evaluate_final(fe.run_paths(1, "baseline", runs), 5, 1, out, OPPS, verbose=False)
    df = fe.collect(out)
    assert set(zip(df.training_seed, df.model, df.evaluation_seed)) == {(0, "co-evolution", 3), (1, "base", 5)}


def test_phase_videos(runs, tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    out = tmp_path / "videos"
    idx = fe.make_phase_videos(fe.run_paths(0, "baseline", runs), out, "silent_watch", verbose=False)
    d = out / "training_0" / "base"
    for n in ("phase_01", "phase_02"):
        assert (d / f"{n}.mp4").stat().st_size > 1000
        assert (d / f"{n}.npz").exists()
    assert not list(d.glob("*.part.mp4"))
    assert list(idx.phase) == [1, 2] and list(idx.checkpoint) == ["zombies_p000.pt", "zombies_p001.pt"]
    assert (d / "index.csv").exists()
    import imageio.v2 as imageio
    r = imageio.get_reader(d / "phase_01.mp4")
    assert r.get_data(0).shape == (40 * 14, 60 * 14, 3)                     # whole map, scale 14
    r.close()
    # only missing videos are rendered again
    (d / "phase_02.mp4").unlink()
    idx = fe.make_phase_videos(fe.run_paths(0, "baseline", runs), out, "silent_watch", verbose=False)
    assert (d / "phase_02.mp4").exists() and list(idx.phase) == [1, 2]
