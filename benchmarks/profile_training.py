"""Time disjoint phases of a seeded NEAT evaluation, including trained genomes."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
from time import perf_counter
from unittest.mock import patch

from agents.agents import NeatAgent, NeatCow, RandomAgent
from agents.neat_inference import CompiledNetwork
from agents.neat_checkpoint import checkpoint_location, latest_checkpoint, load_best_genome
from agents.training_setup import DEFAULT_SETUP, NEAT, load_setup
from benchmarks.paths import add_json_argument, write_result
from benchmarks.simulation import state_digest
from creatures import Cow
from simulation.world import World
from train_agents import evaluate_worlds, generation_seeds, new_population, training_rollout


def measure(genome, config, steps, seeds, *, optimized=True, scenario=None):
    if scenario:
        scenario = replace(scenario, rollout=replace(scenario.rollout, steps=steps))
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
        if scenario is None:
            job = replace(training_rollout(None), steps=steps)
            stack.enter_context(patch("train_agents.training_rollout", lambda seed: replace(job, seed=seed)))
        stack.enter_context(patch.object(World, "reset", build))

        def watch(cls, method, name, counter=None):
            times.setdefault(name, 0.)
            if counter:
                counts.setdefault(counter, 0)
            stack.enter_context(patch.object(cls, method, timed(getattr(cls, method), name, counter)))

        watch(World, "_step_day", "daily", "days")
        watch(World, "prepare_step_vegetation_mat", "growth")
        watch(World, "step_water_mat", "water")
        watch(World, "step_vegetation_mat", "spread")
        watch(World, "_step_turn", "turns", "turns")
        learner = NEAT[scenario.trainee.creature] if scenario else NeatCow
        watch(learner.species, "_update_obs", "observations")
        watch(learner, "predict", "policy", "actions")
        watch(learner, "learn", "rewards")
        species = {learner.species}
        if scenario:
            species.update(op.spec.species for op in scenario.opponents)
            for other in species - {learner.species}:
                watch(other, "_update_obs", "opponent_observations")
                watch(other, "_movement_frame", "opponent_movement_rows", "opponent_movement_rows")
                watch(other, "make_actions", "opponent_turns")
            # Instrument the base method so random agents still skip their frames.
            if any(op.spec.algorithm == "random" for op in scenario.opponents):
                watch(RandomAgent, "predict", "random_policy", "random_actions")
            if any(op.spec.algorithm == "neat" and NEAT[op.spec.creature] is not learner
                   for op in scenario.opponents):
                # Wrapping the opponent subclass would look like a custom
                # predictor and disable fusion. The learner is wrapped above.
                watch(NeatAgent, "predict", "opponent_policy", "opponent_actions")
                watch(CompiledNetwork, "activate_live", "opponent_live_inference", "opponent_actions")
        for action in {action for cls in species for action in cls.AVAILABLE_ACTIONS}:
            watch(action, "make_action", "actions")
        start = perf_counter()
        score, rewards = evaluate_worlds(genome, config, seeds, collect_rewards=True, optimized=optimized,
                                         scenario=scenario)
        elapsed = perf_counter() - start
    times["other"] = elapsed - sum(times.values())
    # Hash after the timed interval. A reward match alone can hide a changed world.
    states = [state_digest(world) for world in worlds]
    return dict(genome=genome.key, steps=steps, seeds=seeds, counts=counts, fitness=score, final_sha256=states,
                rewards_sha256=hashlib.sha256(rewards).hexdigest(), seconds=times, total=elapsed)


def profile(*, optimized=True, recurrent=False, checkpoint=None, training_only=False, setup=None):
    scenario, options = load_setup(setup) if setup else (None, {})
    spec = scenario.trainee if scenario else None
    if spec and spec.algorithm != "neat":
        raise ValueError("Select a NEAT learner to profile")
    if checkpoint is None:
        pop = new_population(recurrent=recurrent, spec=spec)
        config = pop.config
        genomes = list(pop.population.values())[:3]
    else:
        species = spec.species if spec else Cow
        path = checkpoint_location(checkpoint, species=species)
        best, config = load_best_genome(latest_checkpoint(path) if path.is_dir() else path,
                                        species=species, frame_stack=spec.frame_stack if spec else 1)
        genomes = [best]
    seed = options.get("world_seed")
    count = options.get("worlds_per_generation", 3)
    seeds = generation_seeds(42 if seed is None else seed, 0, count)
    measure(genomes[0], config, 10, seeds[:1], optimized=optimized, scenario=scenario)
    rows = []
    workloads = [(2000, 3)] if training_only else [(1000, 1), (2000, 1), (2000, 3)]
    if scenario:
        workloads = [(scenario.rollout.steps, count)]
    for steps, worlds in workloads:
        batch = [measure(g, config, steps, (seeds[i],) if worlds == 1 and not scenario else seeds,
                         optimized=optimized, scenario=scenario)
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
    group.add_argument("--checkpoint", help="Profile the winner of a trusted checkpoint or run")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--training-only", action="store_true", help="Only measure three 2,000-step worlds")
    workload.add_argument("--setup", nargs="?", const=DEFAULT_SETUP, help="Profile the configured NEAT roster")
    add_json_argument(parser)
    args = parser.parse_args()
    result = profile(optimized=not args.reference, recurrent=args.recurrent,
                     checkpoint=args.checkpoint, training_only=args.training_only, setup=args.setup)
    if args.json:
        write_result(args.json, result)
