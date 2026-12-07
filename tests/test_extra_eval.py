"""Follow-up evaluations (evolved humans, per-phase, crossplay) on fake tiny runs."""
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

from outbreak.humans import N_GENES
from outbreak import extra_eval as xe
from outbreak import final_eval as fe
from tests.test_final_eval import fake_run

OPPS = ["flee_straight", "loners"]


def add_humans(run, n_phases=2, pop=8, seed=0):
    rng = np.random.default_rng(seed)
    for p in range(n_phases):
        np.save(run / "hof" / f"humans_p{p:03d}.npy", rng.random((pop, N_GENES)))
    np.save(run / "humans_final.npy", rng.random((pop, N_GENES)))


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    for t in (0, 1):
        add_humans(fake_run(root, "rosie_coevo", t), seed=t)
        fake_run(root, "rosie_baseline", t)
    return root


def test_discover_populations(runs):
    pops = xe.discover_populations(runs)
    assert list(pops) == ["ga_t0", "ga_t1"] and pops["ga_t1"][0] == 1


def test_evolved_adds_new_populations_and_flags_own(runs, tmp_path):
    out = tmp_path / "ev"
    only0 = {"ga_t0": xe.discover_populations(runs)["ga_t0"]}
    for m in ("coevo", "baseline"):
        xe.evaluate_evolved(fe.run_paths(0, m, runs), [3], 2, out, runs, populations=only0, verbose=False)
    co = pd.read_csv(out / "training_0/co-evolution/evaluation_3/episodes.csv")
    base = pd.read_csv(out / "training_0/base/evaluation_3/episodes.csv")
    assert set(co.opponent) == {"ga_t0"} and co.trained_against.all() and not base.trained_against.any()
    assert list(co.map_seed) == list(base.map_seed)           # same maps for both models

    # later: training seed 1 finished -> only ga_t1 is played, ga_t0 rows are kept as they were
    xe.evaluate_evolved(fe.run_paths(0, "coevo", runs), [3], 2, out, runs, verbose=False)
    co2 = pd.read_csv(out / "training_0/co-evolution/evaluation_3/episodes.csv")
    assert set(co2.opponent) == {"ga_t0", "ga_t1"} and len(co2) == 4
    pd.testing.assert_frame_equal(co2[co2.opponent == "ga_t0"].reset_index(drop=True), co)
    assert not co2[co2.opponent == "ga_t1"].trained_against.any()
    assert xe.evaluate_evolved(fe.run_paths(0, "coevo", runs), [3], 2, out, runs, verbose=False) is None


def test_parallel_matches_serial(runs, tmp_path):
    p = fe.run_paths(0, "coevo", runs)
    a = xe.evaluate_phases(p, tmp_path / "a", n_episodes=6, opponents=OPPS, workers=1, verbose=False)
    b = xe.evaluate_phases(p, tmp_path / "b", n_episodes=6, opponents=OPPS, workers=2, verbose=False)
    key = ["phase", "opponent", "episode"]
    pd.testing.assert_frame_equal(a.sort_values(key).reset_index(drop=True),
                                  b.sort_values(key).reset_index(drop=True))


def test_phases_layout_and_resume(runs, tmp_path):
    out = tmp_path / "ph"
    p = fe.run_paths(1, "baseline", runs)
    xe.evaluate_phases(p, out, n_episodes=2, opponents=OPPS, phases=[0], verbose=False)
    d = out / "training_1/base"
    assert (d / "phase_01.csv").exists() and not (d / "phase_02.csv").exists()
    df = xe.evaluate_phases(p, out, n_episodes=2, opponents=OPPS, verbose=False)
    assert sorted(df.phase.unique()) == [1, 2] and len(df) == 2 * 2 * 2
    s = pd.read_csv(d / "summary.csv", index_col=0)
    assert {"flee_straight", "loners", "held_out", "all"} <= set(s.columns)
    assert df[df.opponent == "flee_straight"].trained_against.all()   # base trained on flee_straight


def test_crossplay_both_models_and_resume(runs, tmp_path):
    out = tmp_path / "cp"
    df = xe.crossplay_full(0, runs, out, every=1, n_episodes=2, verbose=False)
    assert set(df.model) == {"co-evolution", "base"} and len(df) == 2 * 2 * 2 * 2
    m = pd.read_csv(out / "training_0/matrix_base.csv", index_col=0)
    assert m.shape == (2, 2)
    again = xe.crossplay_full(0, runs, out, every=1, n_episodes=2, verbose=False)
    assert len(again) == len(df)                                    # nothing replayed
    assert xe._pick(30, 3)[-1] == 29 and xe._pick(30, 3)[:2] == [0, 3]


def test_diagonal_plays_matched_phases_only(runs, tmp_path):
    out = tmp_path / "dg"
    df = xe.crossplay_full(0, runs, out, n_episodes=2, diagonal=True, verbose=False)
    assert (df.zombie_phase == df.human_phase).all()
    assert sorted(df.zombie_phase.unique()) == [1, 2] and set(df.model) == {"co-evolution", "base"}
    assert set(df.opponent) == {"humans_p000", "humans_p001"}
    t = pd.read_csv(out / "training_0/diagonal.csv", index_col=0)
    assert list(t.index) == [1, 2] and {"co-evolution", "base"} <= set(t.columns)


def test_ga_videos_pair_zombie_and_human_phase(runs, tmp_path):
    out = tmp_path / "vid"
    coevo_dir = fe.run_paths(0, "coevo", runs).run_dir
    for m in ("coevo", "baseline"):
        fe.make_phase_videos(fe.run_paths(0, m, runs), out, "ga", phases=[1], fps=10, verbose=False,
                             human_run_dir=coevo_dir)
    for label in ("co-evolution", "base"):
        idx = pd.read_csv(out / f"training_0/{label}/index.csv")
        assert list(idx.phase) == [2] and idx.humans[0] == "humans_p001.npy"
        assert (out / f"training_0/{label}/phase_02.mp4").exists()
    with pytest.raises(FileNotFoundError, match="co-evolution run"):
        fe.make_phase_videos(fe.run_paths(0, "baseline", runs), out, "ga", verbose=False)


def test_seed_1_never_touches_seed_0_results(runs, tmp_path):
    """Every kind of job for training seed 1 writes only under training_1/ and leaves seed 0's
    files byte-for-byte as they were."""
    roots = {k: tmp_path / k for k in ("fin", "vid", "ga", "ev", "ph", "cp", "dg")}

    def run_all(t):
        for m in ("coevo", "baseline"):
            p = fe.run_paths(t, m, runs)
            fe.evaluate_final(p, 3, 2, roots["fin"], OPPS, verbose=False)
            fe.make_phase_videos(p, roots["vid"], "loners", phases=[0], fps=5, verbose=False)
            fe.make_phase_videos(p, roots["ga"], "ga", phases=[0], fps=5, verbose=False,
                                 human_run_dir=fe.run_paths(t, "coevo", runs).run_dir)
            xe.evaluate_evolved(p, [3], 2, roots["ev"], runs,
                                populations={f"ga_t{t}": xe.discover_populations(runs)[f"ga_t{t}"]},
                                verbose=False)
            xe.evaluate_phases(p, roots["ph"], n_episodes=2, opponents=OPPS, verbose=False)
        xe.crossplay_full(t, runs, roots["cp"], every=1, n_episodes=2, verbose=False)
        xe.crossplay_full(t, runs, roots["dg"], n_episodes=2, diagonal=True, verbose=False)

    def snapshot():
        return {f: f.read_bytes() for r in roots.values() for f in r.rglob("*") if f.is_file()}

    run_all(0)
    before = snapshot()
    assert before and all("training_0" in f.parts for f in before)
    run_all(1)
    after = snapshot()
    assert {f: b for f, b in after.items() if "training_0" in f.parts} == before
    new = set(after) - set(before)
    assert new and all("training_1" in f.parts for f in new)
    for r in roots.values():                     # both seeds present side by side in every root
        assert {d.name for d in r.iterdir()} == {"training_0", "training_1"}


def test_summarize_extra_runs_end_to_end(runs, tmp_path):
    fin, ev, ph, cp, dg, out = (tmp_path / x for x in ("fin", "ev", "ph", "cp", "dg", "sum"))
    for t in (0, 1):
        for m in ("coevo", "baseline"):
            p = fe.run_paths(t, m, runs)
            fe.evaluate_final(p, 3, 2, fin, OPPS, verbose=False)
            xe.evaluate_evolved(p, [3], 2, ev, runs, verbose=False)
            xe.evaluate_phases(p, ph, n_episodes=2, opponents=OPPS, verbose=False)
    xe.crossplay_full(0, runs, cp, every=1, n_episodes=2, verbose=False)
    xe.crossplay_full(0, runs, dg, n_episodes=2, diagonal=True, verbose=False)
    r = subprocess.run([sys.executable, "-m", "scripts.summarize_extra", "--final-root", str(fin),
                        "--evolved-root", str(ev), "--phase-root", str(ph), "--crossplay-root", str(cp),
                        "--diagonal-root", str(dg), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ("evolved_stats.csv", "matrix.csv", "matrix.png", "seeds.csv", "seed_pairs.csv",
              "phase_curves.png", "crossplay_t0.png", "diagonal.png"):
        assert (out / f).exists(), f
    st = pd.read_csv(out / "evolved_stats.csv")
    assert st.iloc[0].n_a == 2 * 2 and st.iloc[1].n_a == 2 * 2     # own: t0+t1 own pops; held-out: the other
    assert len(pd.read_csv(out / "seed_pairs.csv")) == 4
