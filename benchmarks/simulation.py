"""Time equal numbers of simulated days on the six fixed headless workloads."""

import argparse
import gc
import hashlib
import json
import platform
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from agents.agents import RandomCow
from creatures import Cow
from simulation.world import DEFAULT_JIT
from .maps import SIZES, encode, read_map, restore_world, tiles


DEFAULT_DAYS = 60


def cases():
    for with_cows in (False, True):
        for size in SIZES:
            name = f"{size}x{size} " + ("random" if with_cows else "world")
            yield name, size, with_cows


class CountingRandomCow(RandomCow):
    """Keep the real random policy and count completed transitions."""

    actions = 0

    def learn(self, old_obs, new_obs, action, metadata=None):
        self.actions += 1


def state_digest(world, *, decimals=None):
    """Fingerprint the workload after measurement, so behavioral changes are visible."""
    state = {
        "tiles": tiles(world),
        "stacks": [(c.tile.in_map_position, c.species_cnt, c.current_hp, c.current_food,
                    c.movement_points, c.species_cnt_change) for c in world.creatures],
        "bodies": [(item.tile.in_map_position, item.dead_cnt) for item in world.items_step_list],
    }
    data = encode(state)
    if decimals is not None:
        # Ignore tiny differences between floating-point implementations in
        # the portable check. Never round the state used by the simulation.
        data = encode(json.loads(data, parse_float=lambda x: round(float(x), decimals)))
    return hashlib.sha256(data).hexdigest()


def outcome(world, actions, turns, *, decimals=None):
    return {
        "actions": actions,
        "creature_turns": turns,
        "final_cows": sum(c.species_cnt for c in world.creatures),
        "final_sha256": state_digest(world, decimals=decimals),
    }


@contextmanager
def scenario(snapshot, with_cows):
    """Reset both RNGs per trial and leave the caller's random streams untouched."""
    world = restore_world(snapshot)
    agent = CountingRandomCow(world.rng)
    if with_cows:
        for position in snapshot["starts"]:
            cow = Cow(agent)
            cow.species_cnt = snapshot["cows_per_stack"]
            world.add_creature(cow, position)
        population = len(snapshot["starts"]) * snapshot["cows_per_stack"]
        world.creatures_to_respawn = ((Cow, agent, population),)
        world.MONITORING_PERIOD = 1

    gc.collect()
    world.rng.seed(snapshot["run_seed"])
    world.numpy_rng.seed(snapshot["run_seed"])
    yield world, agent


def advance(world, days, *, timed=False):
    daily_ns = turn_ns = turns = 0
    end_day = world.total_steps + days
    while world.total_steps < end_day:
        day = world.total_steps
        if timed:
            start = perf_counter_ns()
        world.step()
        elapsed = perf_counter_ns() - start if timed else 0
        # A call advances either six hours of creature activity or the daily
        # environment. Classify the actual work, including extinction.
        if world.total_steps == day:
            turn_ns += elapsed
            turns += 1
        else:
            daily_ns += elapsed
    return turns, {"daily_ns": daily_ns, "turn_ns": turn_ns}


def run_sample(snapshot, with_cows, days):
    with scenario(snapshot, with_cows) as (world, agent):
        turns, timing = advance(world, days, timed=True)
        return timing, outcome(world, agent.actions, turns)


def benchmark(size, with_cows, days, repeats):
    snapshot, digest = read_map(size)
    run_sample(snapshot, with_cows, 2)  # discard a separate warm-up world
    samples = []
    for i in range(repeats):
        timing, result = run_sample(snapshot, with_cows, days)
        if i and result != reference:
            raise RuntimeError(f"Trial {i + 1} on map {size} diverged from the first trial")
        reference = result
        samples.append(timing)

    # Keep both phases from the same median trial (average the middle pair for
    # even sample counts), so the phase times add up to the total.
    ordered = sorted(samples, key=lambda s: s["daily_ns"] + s["turn_ns"])
    low, high = ordered[(repeats - 1) // 2], ordered[repeats // 2]
    typical = {key: (low[key] + high[key]) / 2 for key in low}
    elapsed = (typical["daily_ns"] + typical["turn_ns"]) / 1e9
    actions = reference["actions"]
    return {
        "map_sha256": digest, **reference,
        "ms_per_day": 1000 * elapsed / days,
        "days_per_second": days / elapsed,
        "daily_ms_per_day": typical["daily_ns"] / 1e6 / days,
        "turn_ms_per_day": typical["turn_ns"] / 1e6 / days,
        "turn_us_per_action": typical["turn_ns"] / 1000 / actions if actions else None,
        "actions_per_second": actions / elapsed,
        "samples": samples,
    }


def comparison(current, previous):
    for key in ("map_sha256", "actions", "creature_turns", "final_sha256"):
        if current[key] != previous[key]:
            return "changed"
    return f'{current["ms_per_day"] / previous["ms_per_day"] - 1:+.1%}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Timed days per trial (default 60)")
    parser.add_argument("--repeats", type=int, default=3, help="Number of trials (default 3)")
    parser.add_argument("--json", type=Path, help="Write results to a new JSON file")
    parser.add_argument("--compare", type=Path, help="Show time changes versus a prior JSON file")
    args = parser.parse_args()
    if args.days < 1 or args.repeats < 1:
        parser.error("Use positive days and repeats")
    if args.json and args.json.exists():
        parser.error(f"{args.json} already exists. Choose a new output file.")
    previous = None
    if args.compare:
        previous = json.loads(args.compare.read_text(encoding="utf-8"))
        if previous["days"] != args.days:
            parser.error("The comparison must use the same number of simulated days")

    report = {
        "days": args.days, "repeats": args.repeats,
        "environment": {"os": platform.system(), "cpu": platform.processor(),
                        "python": platform.python_version(), "numpy": np.__version__,
                        "movement_jit": DEFAULT_JIT},
        "cases": {},
    }
    print(f"{args.days} days x {args.repeats} trials per case. Median trial, headless.")
    print("Map / mode         ms/day   days/s  daily ms  turns ms  actions  us/action  actions/s"
          + ("  time delta" if previous else ""), flush=True)
    for name, size, with_cows in cases():
        result = benchmark(size, with_cows, args.days, args.repeats)
        report["cases"][name] = result
        us = f'{result["turn_us_per_action"]:.2f}' if result["actions"] else "-"
        delta = comparison(result, previous["cases"][name]) if previous else ""
        print(f'{name:<17} {result["ms_per_day"]:7.2f} {result["days_per_second"]:8.2f}'
              f' {result["daily_ms_per_day"]:9.2f} {result["turn_ms_per_day"]:9.2f}'
              f' {result["actions"]:8} {us:>10} {result["actions_per_second"]:10.1f}'
              f' {delta:>11}', flush=True)
    if args.json:
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
