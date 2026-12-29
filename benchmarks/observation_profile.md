# Movement caching and JIT

**The day cache and JIT are enabled by default.**
The [day cache](../simulation/world.py) and [observation changes](../creatures.py)
cut observation time by 35–45%. With the [Numba kernel](../simulation/jit_movement.py)
enabled, observation time fell by about 49% relative to the original on all
three maps. The kernel runs only on a cache miss for the built-in nine-cell
movement rule. The policy, actions and world updates stay in Python and NumPy.

## Paired measurements

Each cell gives the median milliseconds per simulated day, in order from
original → day cache and revised frame construction → same changes with JIT.
The last column isolates the additional reduction in total time from JIT.

| RandomCow map | Observations | All creature turns | Whole simulation | Extra savings with JIT |
| --- | ---: | ---: | ---: | ---: |
| 30×30 | 12.17 → 6.72 → 6.17 | 14.77 → 9.18 → 8.78 | 17.56 → 11.80 → 11.45 | 3.0% |
| 50×50 | 12.42 → 7.40 → 6.32 | 15.05 → 10.06 → 8.99 | 22.16 → 17.13 → 16.14 | 5.8% |
| 100×100 | 12.58 → 8.20 → 6.38 | 15.23 → 11.21 → 9.20 | 49.14 → 46.75 → 42.84 | 8.4% |

The [comparison data](observation_comparison.json) contain three trials per
implementation per map. Each trial used a fresh process, native seed spreading,
a separate two-day warm-up and 60 measured days. Each round rotated the starting
implementation. The medians above are computed independently for each metric.
Observations are part of turns, and turns are part of the total. These are local
timings with a cheap random policy. Small differences can be sensitive to
machine load. Inference, learning, rendering and process startup are excluded.

In two fresh processes, importing the JIT module and making its first
call took 1.20 s with an empty Numba cache and 0.71 s reusing the disk cache.
These single startup samples exclude the base simulator imports. On 30×30 the
extra saving of about 0.4 ms per day in creature turns would take roughly
3,000 simulated days to recover a cold start. A worker can spread this cost over
many evaluations. For short-lived jobs, compare the default with
[`jit=False`](../README.md#jit-for-training-workers) on your workload.

## Hardware-independent checks

| Map | Original movement costs | Day cache, with or without JIT | Reduction |
| --- | ---: | ---: | ---: |
| 30×30 | 132,683 | 52,052 | 60.8% |
| 50×50 | 135,544 | 54,256 | 60.0% |
| 100×100 | 135,152 | 53,783 | 60.2% |

Both modes passed the [work benchmark](README.md#hardware-independent-regression-test)
with identical counters on all six scenarios. The original, cached and compiled
runs also matched every RandomCow observation byte stream and final Python
random state. The comparison file records SHA-256 digests of consecutive
`get_current_obs().tobytes()` values including setup and of
`repr(world.rng.getstate()).encode()` at the end of each run.

During creature turns the cache holds one frame per visited origin and vision
range. Three float64 snapshots cost another 24 bytes per tile, about 234 KiB
on 100×100. Comparing them between turns catches direct NumPy edits. Food,
occupants and animal state are filled into an independent frame every time.

## What to optimize next

The [separate phase and function profile](observation_profile.json) uses the
warmed JIT path and native seed spreading. Each row shows the share of the
median trial by total duration. Other includes decisions, actions, monitoring
and timer overhead. Rounding can affect the totals. All 24 measured passes
matched the saved final states and workloads.

| Map | Mode | Observations | Plant growth | Seed spread | Water and erosion | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30×30 | World | 0% | 47.9% | 27.6% | 24.2% | 0.3% |
| 50×50 | World | 0% | 49.8% | 34.2% | 15.9% | 0.1% |
| 100×100 | World | 0% | 50.5% | 33.5% | 16.0% | <0.1% |
| 30×30 | Random | 53.2% | 11.0% | 6.0% | 6.4% | 23.4% |
| 50×50 | Random | 38.7% | 22.7% | 13.2% | 8.3% | 17.2% |
| 100×100 | Random | 15.1% | 39.9% | 25.9% | 12.2% | 6.8% |

1. **For 30×30 and 50×50 training, reduce live observation work.**
   On 30×30, [frame construction](../creatures.py#L42) called
   [food detection](../creatures.py#L97) 259,578 times. In the function
   profile, the frame builder's own work and the food checks together
   took 73% of frame construction time. The movement helper took 15%.
   Try a tile-level edible-group index updated on planting, death, grazing
   and evolution. Then measure filling food and occupancy from compact arrays.
   Preserve visibility of earlier actions in the same turn. A 20% reduction
   in observation time would save about 11% of total 30×30 runtime.
2. **For large maps and world-only jobs, start with plant growth.**
   On 100×100 with cows, [growth](../vegetation.py#L255) made 109 batched
   moisture sums but still dispatched 286,300 plant updates, including
   262,816 grass updates. Profile a numeric batch for the common grass
   case including the cost of moving data into arrays. Preserve conditional
   random draws, death order and cactus neighbor checks. A 20% reduction
   in growth time would save about 8% overall on 100×100 with cows.
3. **Next for large worlds, measure seed spread overhead per plant.**
   The native trial loop still receives 284,084 [per-plant calls](../vegetation.py#L159)
   on 100×100 with cows. Measure dispatch and trial costs separately before
   batching. The function profiler charges native work to its Python caller.
   Erosion is a smaller target at this scale. Its 21,876 soil changes account
   for about three quarters of the water function's inclusive time.
