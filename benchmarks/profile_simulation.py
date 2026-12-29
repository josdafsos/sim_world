"""Profile the fixed workloads with phase timers and a separate cProfile pass."""

import argparse
import cProfile
import json
import platform
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import vegetation
from creatures import Cow
from simulation.world import DEFAULT_JIT
from .maps import read_map
from .simulation import DEFAULT_DAYS, advance, cases, outcome, run_sample, scenario


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).with_name("seed_spread_timing.json")


def phase_trial(world, days):
    """Keep all buckets disjoint. Daily respawns can also construct observations."""
    times = dict(growth=0, water=0, spread=0, observations=0)

    def timed(name, method):
        def call(*args, **kwargs):
            start = perf_counter_ns()
            result = method(*args, **kwargs)
            times[name] += perf_counter_ns() - start
            return result
        return call

    # Only time observations during the creature turns, when the movement
    # cache is active. Initial frames on a new day belong to daily overhead.
    update = Cow._update_obs
    def observe(cow, *args, **kwargs):
        if world.movement_cache is None:
            return update(cow, *args, **kwargs)
        start = perf_counter_ns()
        result = update(cow, *args, **kwargs)
        times["observations"] += perf_counter_ns() - start
        return result

    with (patch.object(world, "prepare_step_vegetation_mat", timed("growth", world.prepare_step_vegetation_mat)),
          patch.object(world, "step_water_mat", timed("water", world.step_water_mat)),
          patch.object(world, "step_vegetation_mat", timed("spread", world.step_vegetation_mat)),
          patch.object(Cow, "_update_obs", observe)):
        turns, totals = advance(world, days, timed=True)
    times["other_daily"] = totals["daily_ns"] - times["growth"] - times["water"] - times["spread"]
    times["other_turn"] = totals["turn_ns"] - times["observations"]
    return turns, {name: ns / days / 1e6 for name, ns in times.items()}


def function_trial(world, days):
    # Do not hook every C call (especially random.random inside native spread).
    profiler = cProfile.Profile(builtins=False)
    turns, _ = profiler.runcall(advance, world, days)
    rows = []
    for stat in profiler.getstats():
        code = stat.code
        if isinstance(code, str) or code.co_filename.startswith("<"):
            continue
        path = Path(code.co_filename).resolve()
        if not path.is_relative_to(ROOT) or path.relative_to(ROOT).parts[0] in (
                "env", ".venv", "benchmarks", "__pycache__"):
            continue
        rows.append({
            "location": f"{path.relative_to(ROOT).as_posix()}:{code.co_firstlineno}",
            "function": code.co_name,
            "calls": stat.callcount,
            "self_ms": round(stat.inlinetime * 1000, 3),
            "inclusive_ms": round(stat.totaltime * 1000, 3),
        })
    return turns, sorted(rows, key=lambda row: -row["self_ms"])


def profile_case(size, with_cows, days, repeats, expected):
    snapshot, digest = read_map(size)
    run_sample(snapshot, with_cows, 2)
    trials = []
    for i in range(repeats + 1):
        with scenario(snapshot, with_cows) as (world, agent):
            if i < repeats:
                turns, phases = phase_trial(world, days)
                trials.append(phases)
            else:
                turns, functions = function_trial(world, days)
            result = {"map_sha256": digest, **outcome(world, agent.actions, turns)}
            if any(expected[key] != value for key, value in result.items()):
                raise RuntimeError(f"Different outcome on {size} map, cows={with_cows}, pass {i + 1}")
    ordered = sorted(trials, key=lambda trial: sum(trial.values()))
    a, b = ordered[(repeats - 1) // 2], ordered[repeats // 2]
    typical = {key: (a[key] + b[key]) / 2 for key in a}
    return {**result, "ms_per_day": sum(typical.values()), "phase_ms_per_day": typical,
            "trials_ms_per_day": trials, "profile": functions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="Phase trials per case")
    parser.add_argument("--json", type=Path, help="Save full results to a new file")
    args = parser.parse_args()
    if args.repeats < 1 or (args.json and args.json.exists()):
        parser.error("Use a positive repeat count and a new output file")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if reference["days"] != DEFAULT_DAYS:
        parser.error("Reference and profiling duration differ")
    report = {
        "days": DEFAULT_DAYS, "repeats": args.repeats,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "os": platform.system(), "cpu": platform.processor(),
                        "scatter": vegetation._scatter.__module__,
                        "movement_jit": DEFAULT_JIT},
        "cases": {},
    }
    print("Milliseconds per day. Function rankings use a separate instrumented pass.")
    print("Map / mode           total   growth    water   spread   obs    rest turn   rest day")
    for name, size, with_cows in cases():
        result = profile_case(size, with_cows, DEFAULT_DAYS, args.repeats, reference["cases"][name])
        report["cases"][name] = result
        p = result["phase_ms_per_day"]
        print(f'{name:<18} {result["ms_per_day"]:7.2f} {p["growth"]:8.2f} {p["water"]:8.2f}'
              f' {p["spread"]:8.2f} {p["observations"]:6.2f} {p["other_turn"]:12.2f}'
              f' {p["other_daily"]:10.2f}', flush=True)
        for row in result["profile"][:5]:
            print(f'  {row["self_ms"]:8.1f} ms self  {row["calls"]:8,} calls  '
                  f'{row["function"]} ({row["location"]})', flush=True)
    if args.json:
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
