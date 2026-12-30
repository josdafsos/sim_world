"""Time disjoint phases of a seeded NEAT evaluation, including trained genomes."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from agents.agents import NeatCow
from agents.neat_checkpoint import load_best_genome, viewer_checkpoint
from benchmarks.simulation import state_digest
from creatures import Cow
from simulation.world import World
from train_agents import evaluate_worlds, generation_seeds, new_population, training_rollout


def measure(genome, config, steps, seeds, *, optimized=True):
    job = replace(training_rollout(None), steps=steps)
    times = dict(setup=0., resets=0., growth=0., water=0., spread=0., daily=0.,
                 observations=0., policy=0., actions=0., rewards=0., turns=0.)
    counts = dict(worlds=0, resets=0, days=0, turns=0, actions=0)
    worlds = []
    phase = None

    def timed(method, name, counter=None):
        def call(*args, **kwargs):
            nonlocal phase
            if counter:
                counts[counter] += 1
            parent, phase = phase, name
            start = perf_counter()
            result = method(*args, **kwargs)
            duration = perf_counter() - start
            times[name] += duration
            # A split can build an observation, a daily update can reset, etc.
            if parent:
                times[parent] -= duration
            phase = parent
            return result
        return call

    reset = World.reset
    def build(world):
        initial = not hasattr(world, "terrain_map")
        if initial:
            worlds.append(world)
        return timed(reset, "setup" if initial else "resets", "worlds" if initial else "resets")(world)

    with ExitStack() as stack:
        stack.enter_context(patch("train_agents.training_rollout", lambda seed: replace(job, seed=seed)))
        stack.enter_context(patch.object(World, "reset", build))

        def watch(cls, method, name, counter=None):
            stack.enter_context(patch.object(cls, method, timed(getattr(cls, method), name, counter)))

        watch(World, "_step_day", "daily", "days")
        watch(World, "prepare_step_vegetation_mat", "growth")
        watch(World, "step_water_mat", "water")
        watch(World, "step_vegetation_mat", "spread")
        watch(World, "_step_turn", "turns", "turns")
        watch(Cow, "_update_obs", "observations")
        watch(NeatCow, "predict", "policy", "actions")
        watch(NeatCow, "learn", "rewards")
        for action in Cow.AVAILABLE_ACTIONS:
            watch(action, "make_action", "actions")
        start = perf_counter()
        score, rewards = evaluate_worlds(genome, config, seeds, collect_rewards=True, optimized=optimized)
        elapsed = perf_counter() - start
    times["other"] = elapsed - sum(times.values())
    # Hash after the timed interval. A reward match alone can hide a changed world.
    states = [state_digest(world) for world in worlds]
    return dict(genome=genome.key, steps=steps, seeds=seeds, counts=counts, fitness=score, final_sha256=states,
                rewards_sha256=hashlib.sha256(rewards).hexdigest(), seconds=times, total=elapsed)


def profile(*, optimized=True, recurrent=False, checkpoint=None, training_only=False):
    if checkpoint is None:
        pop = new_population(recurrent=recurrent)
        config = pop.config
        genomes = list(pop.population.values())[:3]
    else:
        best, config = load_best_genome(viewer_checkpoint(checkpoint))
        genomes = [best]
    seeds = generation_seeds(42, 0, 3)
    measure(genomes[0], config, 10, seeds[:1], optimized=optimized)  # warm JIT and imports
    rows = []
    workloads = [(2000, 3)] if training_only else [(1000, 1), (2000, 1), (2000, 3)]
    for steps, worlds in workloads:
        batch = [measure(g, config, steps, (seeds[i],) if worlds == 1 else seeds, optimized=optimized)
                 for i, g in enumerate(genomes)]
        rows.extend(batch)
        elapsed = sum(row["total"] for row in batch)
        shares = {key: round(100 * sum(row["seconds"][key] for row in batch) / elapsed, 2)
                  for key in batch[0]["seconds"]}
        print(f"{worlds} x {steps}, mean {elapsed/len(batch):.3f} s/genome, % {shares}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Use neat-python's original activation loop")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--recurrent", action="store_true", help="Profile recurrent networks")
    group.add_argument("--checkpoint", type=Path, help="Profile the winner of a trusted checkpoint or run")
    parser.add_argument("--training-only", action="store_true", help="Only measure three 2,000-step worlds")
    parser.add_argument("--json", type=Path, help="Record samples in a new file")
    args = parser.parse_args()
    if args.json and args.json.exists():
        parser.error("Choose a new output file")
    result = profile(optimized=not args.reference, recurrent=args.recurrent,
                     checkpoint=args.checkpoint, training_only=args.training_only)
    if args.json:
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
