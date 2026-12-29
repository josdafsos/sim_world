# Simulation tests

Run from the repository root with the project environment active. The suite uses
Python's built-in `unittest` and the packages in `requirements.txt`.

```sh
python -m unittest discover -v
```

Every test runs with ordinary assertions. For example, run just the split and
merge case in PowerShell with the local environment.

```powershell
.\env\Scripts\python.exe -m unittest -v tests.test_population.PopulationTests.test_merging_the_split_stacks_restores_the_original_population
```

## Coverage

| Module | What to check |
| --- | --- |
| `test_population` | Turn timing, population conservation, casualties, food, decay and fresh observations |
| `test_terrain` | Map wrapping, water flow, movement, soil nutrition and plant moisture |
| `test_agents` | Agent interfaces, NEAT action coverage and a seeded evaluation in a separate process |
| `test_dqn` | Replay transitions, policy and target weights, wolf callbacks and frame stacking |
| `test_rewards` | Reward window boundaries, CSV continuity, plotting and NEAT checkpoint restoration and branching |
| `test_replay` | Repeatable growth with and without drawing to an off-screen surface |
| `test_benchmarks` | Preserved maps, deterministic workloads, operation counters and regression checks |
| `test_architecture` | Indexed occupancy, batched growth, independent worlds, optional dependencies and JSON frame playback |
| `test_observations` | Day cache invalidation, live food and occupants, independent frames, work accounting, JIT defaults and Python parity on wrapped maps |
| `test_seed_spread` | Reference trajectories, random stream order, callback failures, seedling delay and changes made by items |

The unit suite checks one simulated day on the 30×30 map with and without cows.
Run `python -m benchmarks.work` separately for the [full performance regression test](../benchmarks/README.md).
It checks operation counts and outcomes on all six 60-day workloads without
timing thresholds. Use `python -m benchmarks.simulation` for local throughput.

The worker test sends a genome, NEAT configuration and seed to a freshly spawned
local process. It compares fitness with a local evaluation of the same job. The
worker creates private Python and NumPy random streams for its world. Training uses the same
starting seed for every genome in a generation and advances it each generation.
This test covers serialization and process isolation on one machine.

The clean worker test starts a new interpreter and checks that random rollouts
load neither graphics nor deep learning libraries. Viewer tests use dummy SDL
drivers, compare local and JSON frame rendering and check that drawing cannot
influence a later simulation step.

The cow and wolf DQN tests run real CPU models with small replay buffers and
short target update intervals. All DQN model paths point
to temporary directories so the suite leaves existing checkpoints alone.
