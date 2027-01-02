"""Check simulation work per fixed scenario without using a clock."""

import argparse
import json
import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import vegetation
from simulation import hydrology
from creatures import Cow
from .maps import read_map
from .paths import add_json_argument, new_result, result_path, write_result
from .simulation import DEFAULT_DAYS, advance, cases, outcome, scenario


BASELINE = Path(__file__).with_name("work_baseline.json")


class StackList(list):
    """Count entries actually visited, including searches that return early."""

    visits = 0

    def __iter__(self):
        for stack in super().__iter__():
            self.visits += 1
            yield stack


@contextmanager
def count_work(world):
    """Instrument the benchmark process only, leaving production loops alone."""
    counts = {"tile_lookups": 0, "stack_probes": 0}
    stacks = StackList(world.creatures)
    lookup = world.get_creature_on_tile

    def counted_lookup(tile):
        before = stacks.visits
        result = lookup(tile)
        counts["tile_lookups"] += 1
        counts["stack_probes"] += stacks.visits - before
        return result

    def counted(function, name, *, cells=None):
        counts[name] = 0
        if cells:
            counts[cells] = 0

        def call(*args, **kwargs):
            counts[name] += 1
            if cells:
                counts[cells] += args[0].size
            return function(*args, **kwargs)

        return call

    # Substitute module references only in the two simulation modules. NumPy
    # internals and other libraries keep their original functions.
    water_np = SimpleNamespace(**vars(np))
    water_np.pad = counted(np.pad, "water_pads", cells="water_pad_cells")
    plant_np = SimpleNamespace(**vars(np))
    for module in (water_np, plant_np):
        module.argwhere = counted(np.argwhere, "mask_scans", cells="mask_cells")
        module.flatnonzero = counted(np.flatnonzero, "mask_scans", cells="mask_cells")
    plant_np.sum = counted(np.sum, "plant_sums", cells="plant_sum_cells")
    growth = getattr(world, "growth_kernel", None)
    erosion = getattr(world, "erosion_targets", None)
    active = getattr(world, "active_indices", None)
    scan = counted(active, "mask_scans", cells="mask_cells") if active else None

    def counted_erosion(change, outgoing, *args):
        counts["mask_scans"] += 1
        counts["mask_cells"] += change.size
        return erosion(change, outgoing, *args)

    def counted_growth(grid, indices, samples, *args):
        # A fused batch reads the same 25 cells per plant without calling np.sum.
        if samples.ndim == 2:
            counts["plant_sums"] += 1
            counts["plant_sum_cells"] += 25 * len(indices)
        return growth(grid, indices, samples, *args)

    rng = getattr(world, "rng", random)
    plant_rng = SimpleNamespace(random=counted(rng.random, "plant_random_draws"), randint=rng.randint)
    build_frame = counted(Cow.get_current_obs, "observations")

    def observe(cow, out=None):
        frame = build_frame(cow) if out is None else build_frame(cow, out)
        # Both the compiled grid and Python frames read one occupant per tile.
        counts["tile_lookups"] += (len(frame) - 6) // 4
        return frame

    movement = counted(getattr(world, "walk_swim_cost", None), "movement_costs")
    kernel = getattr(world, "movement_frame", None)

    def counted_kernel(*args):
        frame = kernel(*args)
        # A compiled cache miss evaluates one cost per visible cell.
        counts["movement_costs"] += (len(frame) - 6) // 4
        return frame

    with (patch.object(hydrology, "np", water_np),
          patch.object(vegetation, "np", plant_np),
          patch.object(world, "growth_kernel", counted_growth if growth else None, create=True),
          patch.object(world, "active_indices", scan, create=True),
          patch.object(world, "erosion_targets", counted_erosion if erosion else None, create=True),
          patch.object(vegetation.Vegetation, "rng", plant_rng),
          patch.object(Cow, "get_current_obs", observe),
          patch.object(world, "walk_swim_cost", movement, create=True),
          patch.object(world, "movement_frame", counted_kernel if kernel else None, create=True),
          patch.object(world, "get_creature_on_tile", counted_lookup),
          patch.object(world, "creatures", stacks)):
        yield counts
    # Keep births, splits and deaths when the original list is restored.
    world.creatures[:] = stacks


def measure(size, with_cows, days):
    snapshot, digest = read_map(size)
    with scenario(snapshot, with_cows) as (world, agent):
        with count_work(world) as work:
            turns, _ = advance(world, days)
        result = outcome(world, agent.actions, turns, decimals=8)
        return {"map_sha256": digest, **result, "work": work}


def compare(current, baseline):
    """Reject changed workloads before comparing individual operation budgets."""
    changed = [key for key in ("map_sha256", "actions", "creature_turns", "final_cows",
                              "final_sha256") if current[key] != baseline[key]]
    if changed:
        return False, ["changed workload: " + ", ".join(changed)]
    work, limits = current["work"], baseline["work"]
    if work.keys() != limits.keys():
        return False, ["different counters"]
    deltas = {key: value - limits[key] for key, value in work.items() if value != limits[key]}
    return all(delta < 0 for delta in deltas.values()), [
        f"{key} {delta:+,} (baseline {limits[key]:,})" for key, delta in deltas.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", type=result_path, default=BASELINE, help="Work budgets to check")
    group.add_argument("--record", type=new_result, help="Record a new baseline without checking budgets")
    add_json_argument(parser)
    args = parser.parse_args()
    if args.record and args.json:
        parser.error("Choose either --record or --json")
    output = args.record or args.json
    baseline = None
    if not args.record:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if (baseline["days"] != DEFAULT_DAYS or
                set(baseline["cases"]) != {name for name, _, _ in cases()} or
                any("work" not in case for case in baseline["cases"].values())):
            parser.error("Expected a work baseline for the same days and scenarios")

    report = {"days": DEFAULT_DAYS, "cases": {}}
    passed = True
    print(f"{DEFAULT_DAYS} simulated days per case. Operation counts, headless.")
    print("Map / mode        mask cells  plant sums  plant draws  actions  observations  stack probes  result",
          flush=True)
    for name, size, with_cows in cases():
        result = measure(size, with_cows, DEFAULT_DAYS)
        report["cases"][name] = result
        work = result["work"]
        status, changes = "recorded", []
        if baseline:
            ok, changes = compare(result, baseline["cases"][name])
            passed &= ok
            status = "pass" if ok else "FAIL"
        print(f'{name:<17} {work["mask_cells"]:10,} {work["plant_sums"]:11,}'
              f' {work["plant_random_draws"]:12,} {result["actions"]:8,}'
              f' {work["observations"]:13,} {work["stack_probes"]:13,}  {status}', flush=True)
        for change in changes:
            print(f"  {change}")
    if output:
        write_result(output, report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
