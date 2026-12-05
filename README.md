# marl-vs-ga-outbreak
Multi-agent RL vs. a genetic algorithm in a 2D zombie outbreak sim. A zombie horde shares one DQN policy and learns to cooperate via mixed rewards, while humans evolve boids-style survival genomes through a GA. The two co-evolve in alternating phases to test whether an adaptive opponent produces more robust, generalizable strategies.

## The agents

**Zombies: a hive mind moving pieces.** One commander sees a shared board made of only what its
zombies can see (vision radius + line of sight; buildings block it), a fading memory of where humans
were last seen, and human shouts it heard. A fully-convolutional Q-network outputs Q-values for 9
moves at every cell; each zombie takes the Q-values at its own cell. One forward pass commands the
whole horde, and newly infected zombies are new pieces immediately. Coordination is free and instant.

**Humans: GA-evolved boids with memory and communication.** Each human is one GA individual. Genes:
flee, cohesion, separation, alignment, wall avoidance, wander, vision, memory weight, memory half-life,
shout probability, shout radius, trust, relay probability. Humans remember where they last saw each
zombie (confidence decays). A shout passes the shouter's memory to everyone in range (one hop per step,
relayed onward), but zombies hear shouts too, so communication has a cost.

**Reward** (per zombie, per decision): `alpha*own + beta*assists + (1-alpha)*team/n_zombies`, plus
optional potential-based distance shaping.

## Layout

| file | what |
|---|---|
| `outbreak/sim.py`, `maps.py` | core world: map generation, movement, infection |
| `outbreak/vision.py` | line of sight, fog of war |
| `outbreak/hive.py` | the hive's board (channels listed in `CHANNELS`) |
| `outbreak/humans.py` | genome, human brain (memory + shouting), scripted & held-out opponents |
| `outbreak/env.py` | `OutbreakEnv` (fast trainer API), PettingZoo wrapper, rewards, metrics, `GreedyHive` |
| `outbreak/dqn.py` | hive Q-network, replay, Double DQN |
| `outbreak/ga.py` | GA operators and population evaluation |
| `outbreak/coevo.py` | alternating training loop + hall of fame |
| `outbreak/evaluate.py` | held-out evaluation, Mann-Whitney U, cross-play |
| `configs/` | `coevo.yaml` (main), `baseline.yaml` (vs scripted flee), `smoke.yaml` (quick check) |
| `rosie/` | SLURM scripts (single run, alpha sweep) |

## Usage

```
pip install -r requirements.txt
python -m pytest -q

# train (outputs to runs/<name>_s<seed>/)
python -m scripts.train --config configs/smoke.yaml          # ~1 min pipeline check
python -m scripts.train --config configs/coevo.yaml
python -m scripts.train --config configs/baseline.yaml
python -m scripts.train --config configs/coevo.yaml --set seed=1 --set env.human_comm=false   # ablation

# evaluate both models on held-out humans (+ a GA population from another seed), Mann-Whitney U
python -m scripts.evaluate --model coevo=runs/coevo_s0/zombies_final.pt \
    --model baseline=runs/baseline_s0/zombies_final.pt \
    --population runs/coevo_s1/humans_final.npy --episodes 30

python -m scripts.crossplay runs/coevo_s0        # zombie phase x human phase matrix (cycling check)
python -m scripts.plots runs/coevo_s0 --compare runs/baseline_s0
python -m scripts.watch --model runs/coevo_s0/zombies_final.pt --humans town_criers   # live, F = fog
python -m scripts.replay runs/coevo_s0/reels/phase010.npz                             # evolution reel
```

## Long runs on ROSIE (DGX, 1 x V100, 8 CPU cores)

```
# once: make a virtualenv at <repo>/.venv (or set OUTBREAK_VENV) with the CUDA build of torch
bash rosie/submit_long.sh          # seed 0: rosie_coevo + rosie_baseline, one GPU job each
bash rosie/submit_long.sh 0 1 2    # three seeds of each (what the Mann-Whitney comparison needs)
squeue -u $USER
tail -f runs/slurm/outbreak_<jobid>.out
```

`configs/rosie_coevo.yaml`: 30 phases x 25k decisions (about 13-15 h). Every phase writes, under
`runs/<name>_s<seed>/`:

| path | what |
|---|---|
| `hof/zombies_pXXX.pt`, `hof/humans_pXXX.npy` | every frozen hive / population |
| `zombies_latest.pt`, `humans_latest.npy` | newest of each (use these if a job is cut off) |
| `stats/phase_summary.csv` | one row per phase: training, hall of fame, progress, GA |
| `stats/progress.csv` | hive vs fixed opponents on fixed maps, per phase |
| `stats/episodes.csv`, `stats/ga.csv`, `stats/hof_matrix.csv` | per episode / generation / matchup |
| `figures/*.png` | redrawn after every phase (`phase_summary.png`, `progress.png`, ...) |

Ablation switches (`env.*`): `full_observability`, `hive_memory`, `zombies_hear_shouts`, `human_comm`.

Speed: ~70 ms per hive decision while training on a laptop CPU, so the default 20 x 10k-decision run
takes ~4 h plus GA/hall-of-fame time. ROSIE GPUs are much faster.
