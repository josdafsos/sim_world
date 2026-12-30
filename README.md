# Sim World

Sim World is a tile ecosystem for reinforcement learning. A world simulates
water flow, soil erosion, plant growth and animal populations. Policies control
individual stacks of animals.

## Run locally

Use Python 3.10 with the project environment active. The complete development
environment is pinned in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python main.py --agent random --seed 42
python -m unittest discover
python -m benchmarks.work
```

In the viewer, Space advances or pauses, P starts autoplay, WASD moves the
camera, X and Z zoom, and C toggles drawing. Running `python main.py` without
arguments selects the DQN policy with learning enabled. That mode can load and
save model checkpoints. Use the random policy for a preview.

### Watch a trained NEAT cow

```sh
python main.py --agent neat --seed 42
python main.py --agent neat --checkpoint neat-checkpoint-100 --seed 42
```

By default the viewer selects the newest checkpoint in `agents/neat_cow/`.
It also recognizes older project-root checkpoints when that folder has none.
Use `--checkpoint` with a file or run directory to select a specific run.
Only open trusted checkpoints. The files contain pickled Python objects.

The viewer prints the selected genome and its saved fitness. It uses the best
genome recorded during training and the network configuration stored with it.
For older checkpoints it checks historical generation winners and scored
population members. Unscored offspring are skipped. Viewing leaves training
disabled and writes no rewards or checkpoints.

### Check reproduction

```sh
python -m benchmarks.reproduction --checkpoint neat-checkpoint-100 --seed 301 --runs 10 --compare
```

This replays a fixed genome in the same 25×25, 2,000-step setup as training.
Each row counts individual cows introduced by the population monitor, births,
deaths, successful stack splits and fitness. The optional controls use a
simple foraging rule. The second also splits full stacks onto unoccupied
neighboring food. Each policy starts on the same sequence of world seeds.
Actions can change how the world develops.

Births happen automatically at the daily update. A stack of 2–9 cows with
health and food both above 75% has a 1% chance per cow of producing one calf
that day. A full stack needs space before it can grow again. Splitting moves
existing cows and earns no birth reward. The Credited column counts births
that reached the stack's next action. A reset or rollout ending immediately
after a birth leaves it uncredited. Fitness also penalizes casualties and
stack deaths.

## Accelerate seed spreading

Seed spreading automatically uses the native batch when available. Run this
from the repository root in each worker's environment to build or update the
optional CPython extension.

```sh
python build_seed_trials.py
```

The build requires NumPy, setuptools, Python development headers and a C compiler
compatible with the interpreter. Restart running workers after building. The
extension loads automatically on the next import. Build it on each target
platform and Python version. The generated binary stays out of version control.

The extension takes a day's surviving plant indices in one call. Rebuild
older installations for indexed seed trials and native population sampling.
Seeded worlds share a private MT19937 stream between native trials and Python
code, initialized from Python's seed and compatible with its RNG state.
Unseeded worlds continue using the global Python stream. Each worker should
own its world throughout a rollout.

The native loop reads size, count, moisture and soil from the world's arrays.
It fetches a plant object only for a seed landing or possible evolution. Planting
and evolution still happen immediately, so earlier seeds can change later
plants and consume random draws in the original order. Custom species keep
their Python methods. Older builds still support per-plant trials, and workers
without the extension use Python.

## JIT for training workers

Plant growth, water flow, erosion detection, movement cache validation and the nine-tile neighborhoods in cow
and wolf observations use [Numba](requirements-jit.txt) by default. The standard
`requirements.txt` install includes Numba. Training workers, the viewer and
benchmarks use JIT automatically. Pass `jit=False` to `Rollout`, `World` or
`Terrain` to use scalar plant growth, NumPy water flow and Python observation assembly. NEAT
inference has its own evaluator selection.

Seeded JIT worlds with the extension draw directly from the shared generator
inside each growth batch. Unseeded worlds, custom draws and benchmark counters
retain the buffered path. Erosion detection uses one scan and still processes
sand before rock in row-major order.

Keep workers alive across evaluations to amortize import and compilation.
Numba can reuse compiled code from disk. See the
[measured trade-offs](benchmarks/observation_profile.md).

## Simulate without a window

The default headless simulation requires NumPy and Numba. NEAT training additionally
uses `neat-python`. Pygame is loaded by the viewer, and the DQN adapter loads
PyTorch, Gymnasium and Stable Baselines.

```python
from simulation.rollout import Rollout

job = Rollout(seed=42, steps=1000, size=(50, 50), population=50)
world = job.run()
print(world.total_steps, sum(c.species_cnt for c in world.creatures))
```

One step advances a six-hour creature turn or a daily update. Without creatures
each step advances one day. With creatures a typical day takes five calls.
`population` sets the population monitor's threshold. The monitor adds one
stack at a time, beginning on the first daily update. Set it to zero for a
world-only job. Use [the benchmarks](benchmarks/README.md) for identical
starting maps, populations and simulated day counts.

By default, the monitor regenerates barren worlds and worlds where the only
remaining plants are cacti. It checks on the first daily update and every ten
simulated days thereafter. Set `reset_on_dead_world=False` on `Rollout`, `World`
or `Terrain` to disable both checks. A reset continues the same rollout and
reward history. Cacti and grass still share the cow's edible food group.

## Architecture

| Component | Responsibility |
| --- | --- |
| [World](simulation/world.py) | Owns one simulation, its random streams, ordered turn list and daily update sequence |
| [Grid](simulation/grid.py) | Builds wrapped neighborhoods, stores soil, items and a direct pointer to each tile's occupant |
| [Hydrology](simulation/hydrology.py) | Updates water in NumPy arrays and applies erosion to affected cells |
| [Vegetation](vegetation.py) | Owns numeric plant fields, [compiled growth](simulation/jit_growth.py) and the ordered seed sources |
| [Creatures](creatures.py) and [actions](creature_actions.py) | Produce observations, execute actions and report transitions through the [policy interface](agents/core.py) |
| [Rollout](simulation/rollout.py) | Creates an isolated evaluation and optionally publishes frames |
| [Frame capture](simulation/snapshot.py) and [Pygame viewer](viewers/pygame_view.py) | Produce and display detached, versioned frames |
| [Terrain](terrain.py) | Keeps the interactive entry point and legacy camera methods available |

Use `world.add_creature`, `world.move_creature` and `world.remove_creature`
for placement changes. A tile holds at most one live stack. Explicit placement
on an occupied tile raises `ValueError`. The ordered list determines turn order.
Movement costs are reused across turns within a day. One compiled pass checks
height, moisture and water depth between turns. Water updates and resets clear
the cache. Food, occupant identity and stack size update when a tile or stack
changes. Public observation calls return independent frames by default.

Each world owns a `world.plants` grid. Contiguous arrays hold plant kind,
size, count, sampled moisture and soil nutrition. A tile's `flat_index`
selects its slot. Read and edit live plants through the existing tile API.
Use planting, consumption and deletion methods for membership changes so
the food and water indices stay current. Mixed tiles and custom species use
Python growth rules for that world until only single-species built-in tiles
remain. See the [plant array measurements](benchmarks/plant_arrays.md).

NEAT training only needs outcome metadata after the last action of a turn.
It sets `requires_next_observation = False` before assigning the policy, which
allows `learn` to receive `new_obs=None` at that boundary. The next decision
always reads current values. NEAT training also sets `reuse_observation_frames`
to alternate two private buffers per stack. The old and new frames remain
distinct through `learn`. Only enable reuse for policies that release both
frames after that call. Other policies default to full transitions with
independent arrays. Frame stacking always preserves every frame.

## Track learning progress

Each row of a reward CSV contains `steps,average_reward`. One step is one
completed transition received by a learning policy. By default the first row
averages transitions 1–1,000, the second averages 1,001–2,000, and so on.
The step column is cumulative. A shared policy counts all stacks it controls.
The random policy and DQN inference with learning disabled produce no log.

| Training job | Reward CSV |
| --- | --- |
| Interactive DQN cow | `agents/dqn_cow/refactored_cow_rewards.csv` |
| Other DQN models | `agents/<agent_name>/<agent_version>_rewards.csv` |
| NEAT cow population | `agents/neat_cow/<run>/rewards.csv` |

Use `python main.py --reward-window 500` or pass `reward_window=500` to a
DQN agent. A model save includes the unfinished window. If the CSV is newer
than the saved weights, logging continues after the last complete row.
Changing the window starts a fresh average at the current step.

Plot a CSV, compare several files, or scan a directory for reward logs.
Use `--output` to save a figure on a headless machine.

```sh
python plot_rewards.py agents/dqn_cow/refactored_cow_rewards.csv
python plot_rewards.py agents/neat_cow --output neat-progress.png
python plot_rewards.py agents/dqn_cow agents/neat_cow --output comparison.png
```

## Training workers

Start a fresh NEAT cow population, continue the latest checkpoint, or supply
a specific checkpoint file or run directory. Only load trusted checkpoints,
which contain pickled Python objects.

```sh
python train_agents.py --generations 50 --checkpoint-interval 10 --reward-window 1000
python train_agents.py --recurrent --workers 4 --generations 50
python train_agents.py --resume --generations 50
python train_agents.py --resume neat-checkpoint-100 --generations 20
```

Each new run prints its timestamped directory under `agents/neat_cow/`.
The defaults are 300 additional generations, a checkpoint every 100
generations and one worker per CPU. Use `--workers` to set the process count.
A normal finish also writes a final `neat-checkpoint-N` and the winning genome
in `winner-feedforward.pickle` or `winner-recurrent.pickle`. Use the population checkpoint to continue
evolution. Its suffix is the next generation to evaluate.

New populations default to feed-forward networks. Pass `--recurrent` for a new
population that allows feedback connections. Resume and playback read the
network type from the checkpoint, so omit the flag when resuming. Each stack
keeps its own recurrent state across decisions. New stacks, including splits
and respawns, start with zero memory. All stacks still contribute to fitness.

Both modes use [the cow configuration](agents/config_neat_cow) for new runs.
Adjust `activation_options`, `activation_mutate_rate`, `weight_mutate_rate`,
`node_add_prob` and `conn_add_prob` there. The compiled evaluator supports
sum aggregation with tanh, sigmoid, ReLU and identity. Networks using other
functions automatically use the original neat-python evaluator.

The latest run resumes in place, including the saved averaging window and
partial sum. Selecting an older checkpoint creates a new run with the matching
CSV history. Compatible legacy checkpoints without logging metadata start a new
reward log at zero. Existing root-level checkpoints stay in place.

Each generation uses **three new random world seeds**. Every genome faces the
same worlds in the same order. Its fitness is the arithmetic mean of the three
total rewards. Each world has its own state and random streams. Each worker
builds the network once per genome. Three worlds require three
rollouts per genome. Use `--worlds 1` for a single changing world, or
`--worlds 5` for a five-world average.

At 2,000 steps per rollout, the default evaluates 6,000 steps per genome.
Run `python -m benchmarks.profile_training --training-only` to separate world setup,
vegetation, water, observations, actions and policy costs. Add `--checkpoint PATH`
to measure the winner from a trusted run. See the [simulation profile](benchmarks/training_phases.md),
[inference comparison](benchmarks/inference.md)
and [vegetation measurements](benchmarks/growth.md).

The trainer prints the run's random base seed and each generation's world
seeds. Pass `--world-seed 42` to reproduce a schedule across runs. This setting
is independent of NEAT's evolution seed. Resume restores the schedule and
world count unless overridden. Older checkpoints start a new schedule.

For the CSV, the coordinator combines every transition reward in genome and
world order, regardless of worker completion order. A window may span worlds,
genomes and generations.
The curve measures population-wide reward per transition.

### External workers

The CLI uses a local process pool. Python callers can supply an executor
whose `map(function, iterable)` returns results in input order. The caller
manages worker count and shutdown. A cluster with an existing
[Dask client](https://distributed.dask.org/en/stable/api.html#distributed.Client.get_executor)
can use its concurrent.futures adapter.

```python
from train_agents import train_neat_cow

def train_on_cluster(client):
    with client.get_executor() as executor:
        return train_neat_cow(generations=50, recurrent=True, executor=executor)
```

Install the same project and dependencies on each worker. Workers evaluate
whole genomes and compile inference locally. The coordinator handles evolution,
CSV writes and checkpoints. Dask is optional. The executor path was tested
with local processes only.

Pass an explicit seed for isolated world streams. The default random policy
shares that world's stream. Supply a fresh policy to `job.run(policy)` when
evaluations must have separate policy state. Custom stochastic policies are
responsible for their own random streams. A seed alone cannot make arbitrary
neural network training deterministic.

## Viewer integration

Frame capture is opt-in. A viewer can request a whole world or a rectangle
using half-open bounds in row and column order.

```python
import json
from simulation.rollout import Rollout
from simulation.snapshot import capture

job = Rollout(seed=42, steps=100)
world = job.run()
frame = capture(world, bounds=(0, 0, 10, 10))
message = json.dumps(frame, allow_nan=False)
```

For regular snapshots, pass a callback via `job.run(publish=callback, frame_interval=20)`.
It receives a frame after each interval and after the last partial interval.
The callback runs synchronously. For a live remote viewer, put frames in a
bounded queue and let a separate task handle transmission.

Version 1 includes map size, day, hour, viewport origin and row-major tiles.
Each tile contains terrain, water, plants, body count and an optional occupant.
`PygameView(screen, frame["size"]).draw(frame)` accepts a decoded JSON frame.
Frames carry presentation data only. They omit policy state, RNG state and
other information needed to resume a simulation. The project provides the
frame format and Python viewer. A browser client and network transport remain
separate work.

See the [tests](tests/README.md) and [benchmark guide](benchmarks/README.md)
for regression checks and local throughput measurements.
