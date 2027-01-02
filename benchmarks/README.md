# Simulation benchmarks

Run from the repository root with the project environment active. In PowerShell
you can substitute `.\env\Scripts\python.exe` for `python`.

## Saving results

The commands print results to the console. With `--json after.json`, the file
goes to `benchmarks/results/after.json`. Git ignores this directory. The tools
create it on demand and refuse to overwrite existing files.

Bare names passed to `--record`, `--baseline`, `--compare` and the map exporter
also use `benchmarks/results/`. Use an explicit path such as `./after.json`
to read an older file in the working directory. Keep the two reference files
(`baseline.json` and `work_baseline.json`), frozen maps and written reports
under version control. Raw measurements are local to each machine.

## Hardware-independent regression test

```sh
python -m benchmarks.work
python -m benchmarks.work --json after.json
```

The test runs **60 simulated days once per case** on the 100×100, 50×50 and
30×30 maps without creatures, then on the same maps with `RandomCow`. It counts
operations during simulation steps and checks the [saved limits](work_baseline.json).
It exits with code 1 if any count increases, a counter disappears or the
workload changes. Reductions pass and are reported separately. Each operation
has its own budget so fewer calls in one area cannot hide extra work elsewhere.

| JSON counters | What they count |
| --- | --- |
| `mask_scans`, `mask_cells` | Full-grid vegetation and erosion scans (NumPy or compiled) and cells examined |
| `water_pads`, `water_pad_cells` | Terrain `pad` calls and input cells used for wrapped water flow |
| `plant_sums`, `plant_sum_cells` | Moisture reduction batches (NumPy or compiled) and input values, currently 25 per plant |
| `plant_random_draws` | Direct calls to `random.random()` in plant code, including seed spread |
| `observations`, `movement_costs` | Cow observation builds and movement calculations, counting one per scalar call and nine per compiled neighborhood. Reusing an existing cost adds zero. |
| `tile_lookups`, `stack_probes` | Occupancy queries and entries actually visited in the creature list during those queries |

Compiled water flow refreshes the borders of two reusable grids, avoiding
both daily NumPy pad calls. The mask counters include erosion and the
compiled scan of occupied plant slots. The compiled growth
planner reads live water using wrapped indices for each axis. The benchmark
counts the same 25 samples per plant even when no temporary window is created.

Seed spreading reuses the occupied indices after removing dead plants.
Compiled erosion detection reduces the daily full-grid scans from three to
two. That saves 600,000 additional cell checks over 60 days on the 100×100
map. Filtering the occupied slots does not require another full-grid scan.
The optional [native loop](../README.md#accelerate-seed-spreading)
preserves the draw count, including draws inside planting callbacks. Its
interpreter overhead reduction shows up in local timings. Counting draws
uses the buffered growth path. The timing benchmark and training profiler
exercise the direct seeded generator.

The original 100×100 random case examined 12,919,713 stacks across 276,447
lookups. The tile index handles occupancy with zero list scans. Recording
casualties directly removes 44 redundant observations and 396 lookups.
Batching reduces plant sums from 286,300 calls to 109 while still summing
7,157,500 moisture values. Those figures describe the original decay rules.
The three random-cow references were measured again with 25-day body
lifetimes. Removing the daily decay rolls changed the subsequent random
draws. The maps and world-only references are unchanged.
The one-day test in `tests/test_architecture.py` also guards the optimized paths.
The movement cache copies three terrain arrays when it stores its first row.
Random-only runs skip these copies. Subsequent
turns with cached costs use one compiled comparison of all three arrays
or separate NumPy comparisons with JIT disabled. These scans are outside
the vegetation and erosion mask counters. Tile lookup counts include one
occupancy read per visible cell, including compiled observation reads.
Use `--json` to see counters omitted from the console summary.

The test also checks the map digest, actions, creature turns, final population
and a fingerprint of tiles, creatures and bodies. For this fingerprint only,
floating-point values are rounded to eight decimal places to reduce sensitivity
to numerical differences. Use the same Python and NumPy versions for repeatable
random streams and numerical behavior. If a change affects the trajectory,
review the workload before comparing costs.

These counts cover selected hot paths. They cannot predict throughput, memory
traffic or the cost of a new implementation inside a native library. Review the
counters when replacing a measured operation. Run this command in its own
process because the counters temporarily wrap simulation functions.

For an intentional baseline revision, use `python -m benchmarks.work --record candidate.json`
to write a new file without checking limits. Inspect the changes before adopting
them. Use `--baseline candidate.json` to check against that file.

## What stays fixed

- Each [saved map](maps/manifest.json) is a compressed JSON snapshot of a
  `consistent_random` world after 80 days. It stores elevation, soil fractions,
  water sources, moisture, water depth, plant species, counts, sizes and moisture
  buffers, plus the starting positions and simulation seed.
- The runner checks each snapshot's SHA-256 digest and restores a fresh copy
  for every trial. It rebuilds neighbor caches and derived soil properties.
  Map setup and final state checks are excluded from measurement.
- Both modes start on day 80 with the same map and random seeds. The cow cases
  start with ten stacks of five cows on every map. The normal population
  monitor runs daily and adds one stack when the population falls below 50.
  Splits, births, feeding, merging and deaths remain active. Population and
  action counts can therefore vary across days and maps.
- The world's Python and NumPy streams are reseeded after setup. Repeats must match in action
  counts, number of creature turns and final world state. The benchmark stops
  if they diverge. Neither mode renders or trains a neural network.

## Finding bottlenecks

The [movement and buffer comparison](turn_buffers.md) covers rejected
moves, movement rows, plant scans and the water solver. The training
profiler separates opponent terrain row construction into
`opponent_movement_rows` and counts each row built.

The [action and inference comparison](action_inference.md) measures the
shorter decision loop, combined observation and policy evaluation, and
native grass initialization. The training profiler reports the combined
kernel as `opponent_live_inference`. It counts its decisions once in
`opponent_actions`.

The [worker cache comparison](worker_caches.md) measures starting terrain
reuse, scalar movement, direct NEAT inputs and native seed landings.
The training profiler uses the same worker caches as the trainer. The first
evaluation of a new seed on a worker includes filling its starting grid.

The [movement and turn comparison](movement_and_turns.md) measures reuse of
movement costs, action handling and live observation assembly in wolf training.

The [wolf training comparison](wolf_turns.md) measures random and frozen
NEAT opponents, native action draws and stacked decision buffers.
The [previous comparison](turns_and_soil.md) covers compiled NEAT action
selection, per-turn allocations and batched soil updates.

The [native batch comparison](native_batches.md) covers erosion detection, indexed
seed trials and direct random sampling inside compiled growth batches.

The [previous comparison](fused_growth.md) measures moisture sampling in the growth
planner, faster grass planting and observation reuse during NEAT training.

The [growth and seed trial results](vegetation_draws.md) cover reusable buffers,
batched population losses and replay of the same seeded training decisions.

The [plant array comparison](plant_arrays.md) measures array-backed growth
and seed spreading on four NEAT genomes and all six preserved workloads.

See the [three-stage comparison](optimization_stages.md) for native seed
batches, live observation assembly and compiled terrain checks.

For the [vegetation and world generation results](growth.md), the training
profiler measures actual NEAT policies separately from the fixed random-cow
benchmarks. It runs locally without training or saving checkpoints.

```sh
python -m benchmarks.profile_training --json training.json
python -m benchmarks.profile_training --reference --json reference.json
python -m benchmarks.profile_training --training-only --checkpoint neat-checkpoint-100 --json winner.json
python -m benchmarks.profile_training --setup training_setup.json --json wolf.json
```

With `--setup`, the profiler uses the selected NEAT learner, its opponents,
world settings and worlds per generation. It uses generation zero of the
configured seed schedule, defaulting to seed 42 when the seed is null.
It samples three fresh genomes unless you supply `--checkpoint`. It never
resumes a run or writes to the model folders. The action phase combines
both species. Opponent observation and turn times are separate when the
opponent is a different species.

Add `--recurrent` to both commands to compare recurrent policies.
See the [inference results](inference.md) for timings and parity checks.

Use `--training-only` for three 2,000-step worlds per genome. Supply a trusted
checkpoint or run directory to measure its best evaluated genome. The saved
configuration determines whether it is recurrent. The profiler measures
exclusive phase times, then records exact final world digests and a digest
of all rewards. See [training phase results](training_phases.md) for the
before and after comparison. `--reference` changes the NEAT evaluator only.

### Live food and occupancy

The [previous profile](observation_profile.md) identified repeated food checks
in the observation loop. Tiles now index plant groups when vegetation changes.
The standard cow reads group membership and the current occupant directly.
This removes 259,578 calls to the food predicate on the 30×30 run. Each
occupant read still counts as a tile lookup in the work benchmark.

The paired measurements used four 60-day random-cow
trials per version and map with a separate two-day warm-up. The starting
version alternates each round. Each value below is the median milliseconds
per simulated day, before → after. Both versions use JIT and native seed spread.

| Map | Observations | All creature turns | Whole simulation |
| --- | ---: | ---: | ---: |
| 30×30 | 6.32 → 4.54 | 9.03 → 7.06 | 11.88 → 9.74 |
| 50×50 | 6.51 → 4.92 | 9.28 → 7.66 | 16.56 → 15.06 |
| 100×100 | 6.96 → 4.83 | 10.00 → 7.59 | 45.94 → 40.81 |

These are local measurements with a random policy. Total times also include
variation in daily update costs. All trials matched the saved workloads and
final states. A separate pass verified the observation byte streams and
final random states against the digests from the [previous comparison](observation_profile.md).

### Running the profiler

```sh
python -m benchmarks.profile_simulation --json profile.json
```

The [profiler](profile_simulation.py) runs each 60-day scenario three times
with phase timers and once separately with `cProfile`. It checks every pass
against the exact map, transition counts, population and final state in the
[timing baseline](baseline.json). The [observation profile](observation_profile.md)
uses [JIT movement](../README.md#jit-for-training-workers) and
[native seed spreading](../README.md#accelerate-seed-spreading).

The phase columns add up to the total time per simulated day. The report
selects the median trial by total time. Growth includes moisture sampling,
growth and plant deaths. Water includes erosion. Observations include frame
building and metadata during creature turns. The random-cow workload now
builds zero policy observations. Respawn observations count
toward other daily work. Other turn time includes decisions and actions.

Use the phase timers to compare costs and the function pass to locate the
code responsible. The function pass records calls and milliseconds across
the whole run. Self time excludes nested Python functions. Inclusive time
includes them, so adding parent and child times would count work twice.
Built-in calls are charged to the calling Python function. Profiling adds
overhead, especially to short functions. Use the ordinary timing benchmark
for throughput comparisons.

## Optional timing on a single machine

```sh
python -m benchmarks.simulation
python -m benchmarks.simulation --compare benchmarks/baseline.json --json timing.json
```

The timing benchmark uses a separate two-day warm-up, then runs the same
60 days three times per case. For a quick check, use `--days 2 --repeats 1`.
The [timing baseline](baseline.json) uses an exact final state fingerprint.
The random-cow timings use three trials with the updated decay rules and
JIT enabled. World-only timings retain the original measurements.
These timings describe one machine and are excluded
from the operation budgets.

The [seed spreading run](seed_spread_profile.md) used the compiled extension.
For local comparisons, save a run with `--json before.json` and repeat it
after a change with `--compare before.json --json after-timing.json`.
The daily phase includes seed spreading. The creature
turn phase runs separately and can fluctuate independently.

Without creatures a call advances a day. With creatures the fourth six-hour
turn and the daily update share one call. The benchmark times each creature
turn inside the simulation loop and subtracts their combined duration from
the full run to get daily environment and scheduling costs.

| Metric | Meaning |
| --- | --- |
| ms/day, days/s | Total simulation cost and throughput, including creature turns |
| daily ms | Daily update time per day, including water, vegetation, item decay, births and monitoring |
| turns ms | Time per day spent in creature turns, including observations, decisions and actions |
| actions | Completed agent transitions across the timed days in one trial |
| us/action | Microseconds in creature turns per completed action |
| actions/s | Agent transitions per second including daily world updates |
| time delta | Relative change in ms/day from `--compare`. Negative values are faster. |

Use **turns ms** to isolate creature work. Grazing and random decisions change
the subsequent world, so subtracting the two modes would mix creature time
with differences in vegetation and other daily work.

Results use the trial with the median total time, averaging the middle two
for even repeat counts. JSON contains all raw phase timings in nanoseconds.
The comparison requires the same day count and reports `changed` if map or
workload checks differ. Inspect these changes before attributing a speedup
to optimization. Compare on the same machine under similar load.

## Maintaining fixtures

The runner never creates or replaces missing maps. Restore missing or changed
files from version control. To create a separate set for deliberate future
revisions, use `python -m benchmarks.maps new-maps`. This creates
`benchmarks/results/new-maps/` and leaves the benchmark fixtures alone. Retain the original maps
and their baseline for historical comparisons.
