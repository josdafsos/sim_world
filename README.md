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

## Accelerate seed spreading

The simulation runs with a Python implementation by default. To build the
optional CPython extension on a training worker, run this from the repository
root with that worker's environment active.

```sh
python build_seed_trials.py
```

The build requires setuptools, Python development headers and a C compiler
compatible with the interpreter. Restart running workers after building. The
extension loads automatically on the next import. Build it on each target
platform and Python version. The generated binary stays out of version control.

Both implementations draw one random value per candidate tile in the same
order. The extension runs the trial loop in C and calls the Python planting
rules only on successful trials. Landing a seed can consume additional random
values before the next trial. Keeping this order preserves seeded trajectories.

## JIT for training workers

Built-in cow and wolf observations use [Numba](requirements-jit.txt) by default
to calculate movement costs for a nine-tile neighborhood. The standard
`requirements.txt` install includes Numba. Training workers, the viewer and
benchmarks use JIT automatically. Pass `jit=False` to `Rollout`, `World` or
`Terrain` to run the Python implementation.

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

## Architecture

| Component | Responsibility |
| --- | --- |
| [World](simulation/world.py) | Owns one simulation, its random streams, ordered turn list and daily update sequence |
| [Grid](simulation/grid.py) | Builds wrapped neighborhoods, stores soil, items and a direct pointer to each tile's occupant |
| [Hydrology](simulation/hydrology.py) | Updates water in NumPy arrays and applies erosion to affected cells |
| [Vegetation](vegetation.py) | Batches moisture sums and reuses the surviving plants in row-major order for seed spreading |
| [Creatures](creatures.py) and [actions](creature_actions.py) | Produce observations, execute actions and report transitions through the [policy interface](agents/core.py) |
| [Rollout](simulation/rollout.py) | Creates an isolated evaluation and optionally publishes frames |
| [Frame capture](simulation/snapshot.py) and [Pygame viewer](viewers/pygame_view.py) | Produce and display detached, versioned frames |
| [Terrain](terrain.py) | Keeps the interactive entry point and legacy camera methods available |

Use `world.add_creature`, `world.move_creature` and `world.remove_creature`
for placement changes. A tile holds at most one live stack. Explicit placement
on an occupied tile raises `ValueError`. The ordered list determines turn order.
Movement costs are reused across turns within a day. The world checks height,
moisture and water depth for changes between turns and discards cached costs
on water updates and resets. Food and occupancy are read for each observation.
Policies may retain their frames independently.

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
python train_agents.py --resume --generations 50
python train_agents.py --resume neat-checkpoint-100 --generations 20
```

Each new run prints its timestamped directory under `agents/neat_cow/`.
The defaults are 300 additional generations, a checkpoint every 100
generations and one worker per CPU. Use `--workers` to set the process count.
A normal finish also writes a final `neat-checkpoint-N` and the winning genome
in `winner-feedforward.pickle`. Use the population checkpoint to continue
evolution. Its suffix is the next generation to evaluate.

The latest run resumes in place, including the saved averaging window and
partial sum. Selecting an older checkpoint creates a new run with the matching
CSV history. Compatible legacy checkpoints without logging metadata start a new
reward log at zero. Existing root-level checkpoints stay in place.

Each [evaluation](train_agents.py) builds an independent network and world.
NEAT fitness remains the genome's total reward. For the CSV, the coordinator
combines transition rewards from all genomes in population order, regardless
of worker completion order. A window may span genomes and generations.
The curve measures population-wide reward per transition.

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
