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
| `test_population` | Turn timing, population conservation, casualties, food, decay, fresh observations and cactus-only resets |
| `test_terrain` | Cached and uncached map generation, wrapping, exact compiled and NumPy water flow and erosion, movement, soil nutrition and plant moisture |
| `test_agents` | Random and frozen policy optimizations, stacked frame parity across splits, NEAT actions and a seeded worker evaluation |
| `test_random_stream` | Python parity for interleaved action, population and scalar draws, reseeding, fallback and serialization |
| `test_training_setup` | JSON selection, frozen prey, multi-species respawns, five-frame recurrent wolves and separate checkpoint histories |
| `test_neat_inference` | Compiled and original outputs, custom function fallback, recurrent memory isolation, checkpoints and external executors |
| `test_neat_viewer` | Best-genome selection, legacy winners, inference-only playback, training phase accounting and birth counts versus fitness |
| `test_dqn` | Replay transitions, policy and target weights, wolf callbacks and frame stacking |
| `test_rewards` | Reward window boundaries, CSV continuity, Plotly HTML, numbered runs, in-place resume and rewind backups |
| `test_replay` | Repeatable growth with and without drawing to an off-screen surface |
| `test_benchmarks` | Preserved maps, deterministic workloads, operation counters and regression checks |
| `test_architecture` | Indexed occupancy, batched growth, independent worlds, optional dependencies and JSON frame playback |
| `test_native_build` | Extension freshness, automatic rebuilds, worker startup and compiler failure fallback |
| `test_observations` | Compiled terrain checks, live food and occupants, independent frames, outcome-only learning, work accounting and Python parity on wrapped maps |
| `test_seed_spread` | Growth, cactus decay, live moisture, custom plants, native batches, callback failures, random stream order, seedling delay and changes made by items |
| `test_plant_grid` | Contiguous fields, live plant handles, slot reuse, mixed tiles, collection after reset, JIT parity and native seeding |

The unit suite checks one simulated day on the 30×30 map with and without cows.
Run `python -m benchmarks.work` separately for the [full performance regression test](../benchmarks/README.md).
It checks operation counts and outcomes on all six 60-day workloads without
timing thresholds. Use `python -m benchmarks.simulation` for local throughput.

The worker test sends a genome, NEAT configuration and two world seeds to a
freshly spawned process. It checks mean fitness and reward order against two
independent local evaluations. The checkpoint test verifies that resumed
generations use the original run's world schedule.

The clean worker test starts a new interpreter and checks that random rollouts
load neither graphics nor deep learning libraries. Viewer tests use dummy SDL
drivers, compare local and JSON frame rendering and check that drawing cannot
influence a later simulation step.

The cow and wolf DQN tests run real CPU models with small replay buffers and
short target update intervals. All DQN model paths point
to temporary directories so the suite leaves existing checkpoints alone.
