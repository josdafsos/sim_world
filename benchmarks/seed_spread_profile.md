# Simulation profile after native seed spreading

This profile predates the [day cache and JIT](observation_profile.md).

**Start with observation construction for agent workloads and plant growth for large worlds.**
The three maps use the same initial population. Observation costs stay substantial
as the map shrinks, while the number of plants falls sharply.

## Time by phase

Each row shows the share of total simulation time in the median of three
60-day trials. Each phase is counted once. Other work includes actions,
policy calls, item updates, monitoring and timer overhead. Percentages are rounded.

| Map | Mode | Growth | Seed spread | Water and erosion | Observations | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100×100 | World | 52.5% | 31.5% | 16.0% | 0% | <0.1% |
| 50×50 | World | 51.9% | 32.2% | 15.8% | 0% | 0.1% |
| 30×30 | World | 49.3% | 27.7% | 22.8% | 0% | 0.2% |
| 100×100 | Random | 35.1% | 22.2% | 9.8% | 26.9% | 6.0% |
| 50×50 | Random | 16.6% | 9.9% | 5.4% | 55.8% | 12.3% |
| 30×30 | Random | 7.6% | 4.2% | 3.9% | 68.7% | 15.6% |

## What to optimize

1. **Reuse movement costs across creature turns.** Building observation frames
   took 82.0–82.4% of creature-turn time. On 100×100 the 29,541 observations
   inspected 265,869 neighboring tiles. The separate function profile attributes
   roughly one third of the time inside [observation construction](../creatures.py#L17)
   to [movement costs](../base_creatures.py#L14), including repeated water reads.
   Food and occupants change during a turn. Keep reading them live.
2. **Reduce per-plant work after the batched moisture sum.** The 100×100 random
   case made 109 NumPy sums and 286,300 individual growth updates. Of those,
   262,816 were grass and 23,484 cactus. The next candidates are the
   [per-plant loop](../vegetation.py#L255) and [growth rules](../vegetation.py#L129).
   Preserve the order of conditional random draws, plant deaths and neighbor checks.
3. **Measure soil updates before changing the water solver.** The 100×100
   random case made 21,876 [erosion updates](../simulation/grid.py#L200).
   In the function profile, their inclusive time accounted for roughly 75% of
   the water phase. They recompute soil composition, nutrition, texture and
   absorption. This is a smaller overall opportunity than the first two.

## Movement cache experiment

An in-memory experiment reused the existing observation movement cache across
the four turns of a day. It cleared the cache before the next day's first turn.
Direct movement actions still computed their own costs. The production code
continues to clear the cache each turn.

| Random case | Current movement calls | Day cache | Reduction |
| --- | ---: | ---: | ---: |
| 100×100 | 135,152 | 53,783 | 60.2% |
| 50×50 | 135,544 | 54,256 | 60.0% |
| 30×30 | 132,683 | 52,052 | 60.8% |

All three runs matched the original observation byte streams, final random
generator states, action counts and final world fingerprints. These reductions
measure calls. Wall-clock savings still need a paired timing test. A production
cache should invalidate on reset and any change to height or water, including
manual updates between turns.

## Scope and reproducibility

The [raw results](seed_spread_profile.json) include all trials and a separate
Python function profile per scenario. The native seed extension was active.
All 24 measured passes matched the saved fingerprints. The [profiling command](README.md#finding-bottlenecks)
excludes setup, rendering and network training. RandomCow measures simulator
overhead with a cheap policy. A learned policy introduces additional inference
and training costs. The percentages depend on the machine and profiler.
