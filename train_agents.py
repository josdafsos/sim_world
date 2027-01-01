"""Train the policy selected in training_setup.json with fixed opponents."""

import argparse
from array import array
from contextlib import nullcontext
from copy import copy, deepcopy
import csv
from dataclasses import replace
from functools import partial
import multiprocessing
from pathlib import Path
import pickle
import random
from shutil import copy2

if __name__ in ("__main__", "__mp_main__"):
    from build_seed_trials import ensure_extensions

    ensure_extensions(worker=__name__ == "__mp_main__")

import neat

from agents.agents import NeatCow
from agents.neat_checkpoint import agent_folder, checkpoint_location, latest_checkpoint, validate_network
from agents.neat_inference import build_network
from agents.rewards import DEFAULT_REWARD_WINDOW, HEADER, RewardLog, read_rewards
from agents.training_setup import DEFAULT_SETUP, NEAT, load_setup
from simulation.rollout import Rollout


DEFAULT_WORLDS = 3


def generation_seeds(world_seed, generation, count):
    """Recreate one generation's distinct worlds without touching NEAT's RNG."""
    rng = random.Random(f"{world_seed}:{generation}")
    return tuple(rng.sample(range(2**32), count))


def training_rollout(seed):
    """Keep the training and reproduction diagnostics on the same workload."""
    return Rollout(seed,
                   size=(25, 25),
                   steps=2000)


def eval_genome(genome, config, seed=None, *, collect_rewards=False):
    """Evaluate one world for standalone callers."""
    return evaluate_worlds(genome, config, (seed,), collect_rewards=collect_rewards)


def evaluate_worlds(genome, config, seeds, *, collect_rewards=False, optimized=True, scenario=None):
    """Build one worker-local network and score independent worlds equally."""
    if not seeds:
        raise ValueError("Provide at least one world seed")
    network = build_network(genome, config, optimized=optimized)
    rewards = array("d") if collect_rewards else None
    agent_type = NEAT[scenario.trainee.creature] if scenario else NeatCow
    frames = scenario.trainee.frame_stack if scenario else 1
    total = 0
    for seed in seeds:
        policy = agent_type(network, frame_stack=frames, reward_sink=rewards.append if collect_rewards else None)
        # Fitness depends only on outcome metadata. There is no replay buffer.
        policy.requires_next_observation = False
        policy.reuse_observation_frames = True
        policy.accepts_scalar_action = True
        if scenario is None:
            training_rollout(seed).run(policy)
        else:
            scenario.run(seed, policy)
        total += policy.sum_reward
    fitness = total / len(seeds)
    return (fitness, rewards) if collect_rewards else fitness


def new_population(*, recurrent=False, spec=None):
    config_path = Path(spec.config) if spec else Path(__file__).resolve().parent / "agents" / "config_neat_cow"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing NEAT configuration {config_path}")
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, str(config_path))
    if recurrent:
        config.genome_config.feed_forward = False
    if spec:
        validate_network(config, spec.species, spec.frame_stack)
        config.training_species = spec.creature
        config.training_frame_stack = spec.frame_stack
    return neat.Population(config)


def save_checkpoint(population, log, folder):
    # Keep the standard neat-python checkpoint format. Add training metadata
    # only while saving so it isn't sent to every worker with the config.
    config = population.config
    config.training_state = dict(rewards=log.state(), best=population.best_genome,
                                 rng=random.getstate())
    # neat-python 1.1 advances this counter when pickling the genome config.
    indexer = copy(config.genome_config.node_indexer)
    try:
        # A stopped write must not become the next --resume candidate.
        pending = folder / f".pending-{population.generation}"
        neat.Checkpointer(1, filename_prefix=str(folder / ".pending-")).save_checkpoint(
            config, population.population, population.species, population.generation)
        checkpoint = folder / f"neat-checkpoint-{population.generation}"
        pending.replace(checkpoint)
        print(f"Saved {checkpoint}")
    finally:
        config.genome_config.node_indexer = indexer
        del config.training_state


def _new_version(root):
    """Reserve a short, per-agent version even if two jobs start together."""
    root.mkdir(exist_ok=True, parents=True)
    number = max((int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()), default=0) + 1
    while True:
        folder = root / str(number)
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def _restore_history(folder, generation, state):
    """Keep the live run in place and preserve any later trajectory before a rewind."""
    path = folder / "rewards.csv"
    history = list(read_rewards(path)) if state and path.is_file() else []
    ahead = history and history[-1][0] > state["steps"]
    later = [p for p in folder.glob("neat-checkpoint-*") if p.is_file()
             and p.name.removeprefix("neat-checkpoint-").isdigit()
             and int(p.name.split("-")[-1]) > generation]
    if not later and not ahead:
        return
    archive = _new_version(folder / "history")
    print(f"Preserving later training data in {archive}")
    if path.is_file():
        copy2(path, archive / "rewards.csv.bak")
    for winner in folder.glob("winner-*.pickle"):
        copy2(winner, archive / (winner.name + ".bak"))
    for checkpoint in later:
        checkpoint.rename(archive / (checkpoint.name + ".bak"))
    if ahead:
        pending = folder / ".pending-rewards.csv"
        with pending.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(HEADER)
            writer.writerows(row for row in history if row[0] <= state["steps"])
        pending.replace(path)


def start_run(resume, reward_window, *, recurrent=False, spec=None):
    agent_type = NEAT[spec.creature] if spec else NeatCow
    root = agent_folder(agent_type.species)
    folder = None
    state = None
    if resume is None:
        population = new_population(recurrent=recurrent, spec=spec)
    else:
        if recurrent:
            raise ValueError("Resume uses the network type saved in the checkpoint. Omit --recurrent.")
        path = checkpoint_location(resume, species=agent_type.species)
        checkpoint = latest_checkpoint(path) if path.is_dir() or resume == "latest" else path
        if checkpoint.name in ("winner-feedforward.pickle", "winner-recurrent.pickle"):
            raise ValueError("Use the run directory to resume its population checkpoint")
        print(f"Restoring {checkpoint}")
        population = neat.Checkpointer.restore_checkpoint(str(checkpoint))
        validate_network(population.config, agent_type.species, spec.frame_stack if spec else 1)
        saved = vars(population.config).pop("training_state", None)
        if saved:
            state = saved["rewards"]
            population.best_genome = saved["best"]
            # Population.__init__ reseeds from config during restoration.
            random.setstate(saved["rng"])
        # A standalone legacy file outside a run gets its own managed version.
        if root in checkpoint.parents or (checkpoint.parent / "rewards.csv").is_file():
            folder = checkpoint.parent

    if reward_window is None:
        reward_window = state["window"] if state else DEFAULT_REWARD_WINDOW
    if reward_window < 1:
        raise ValueError("reward_window must be positive")

    if folder is None:
        folder = _new_version(root)
    else:
        _restore_history(folder, population.generation, state)
    return population, RewardLog(folder / "rewards.csv", reward_window, state=state)


def train_neat_cow(**options):
    """Keep the original single-species API for existing callers and benchmarks."""
    return train_neat(**options)


def train_neat(*, scenario=None, resume=None, generations=300, workers=None, checkpoint_interval=100,
               reward_window=None, worlds_per_generation=None, world_seed=None, recurrent=False,
               executor=None):
    """Run locally or use a caller-owned executor with an ordered map method."""
    if executor is not None and workers is not None:
        raise ValueError("Configure worker count on the supplied executor")
    if generations < 1 or checkpoint_interval < 1 or (workers is not None and workers < 1):
        raise ValueError("generations, checkpoint_interval and workers must be positive")
    if worlds_per_generation is not None and not 1 <= worlds_per_generation <= 2**32:
        raise ValueError("worlds_per_generation must be between 1 and 2**32")
    spec = scenario.trainee if scenario else None
    population, log = start_run(resume, reward_window, recurrent=recurrent, spec=spec)
    # NEAT serializes the config in each checkpoint. Older checkpoints have
    # neither setting, so they start a new random schedule on first resume.
    config = population.config
    if world_seed is None:
        world_seed = getattr(config, "world_seed", None)
    config.world_seed = random.SystemRandom().getrandbits(64) if world_seed is None else world_seed
    if worlds_per_generation is None:
        worlds_per_generation = getattr(config, "worlds_per_generation", DEFAULT_WORLDS)
    config.worlds_per_generation = worlds_per_generation
    folder = log.path.parent
    print(f"Training output: {folder}", flush=True)
    print("Network:", "feed-forward" if config.genome_config.feed_forward else "recurrent")
    print(f"World seed: {config.world_seed}, worlds per generation: {worlds_per_generation}", flush=True)
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)
    first = population.generation

    with (multiprocessing.Pool(workers) if executor is None else nullcontext(executor)) as pool:
        ordered_map = pool.imap if executor is None else pool.map

        def evaluate_generation(genomes, config):
            generation = population.generation
            if generation > first and (generation - first) % checkpoint_interval == 0:
                save_checkpoint(population, log, folder)
            # Elites can be re-evaluated in place on the next world's seed.
            if population.best_genome is not None:
                population.best_genome = deepcopy(population.best_genome)
            seeds = generation_seeds(config.world_seed, generation, config.worlds_per_generation)
            print(f"Generation {generation} world seeds: {seeds}", flush=True)
            evaluate = partial(evaluate_worlds, config=config, seeds=seeds, collect_rewards=True,
                               scenario=scenario)
            # Ordered results keep window boundaries independent of worker timing.
            results = ordered_map(evaluate, [genome for _, genome in genomes])
            for (_, genome), (fitness, rewards) in zip(genomes, results, strict=True):
                genome.fitness = fitness
                log.extend(rewards)

        winner = population.run(evaluate_generation, generations)

    save_checkpoint(population, log, folder)
    filename = "winner-feedforward.pickle" if config.genome_config.feed_forward else "winner-recurrent.pickle"
    with (folder / filename).open("wb") as file:
        pickle.dump(winner, file)
    print(f"Best genome {winner.key}, fitness {winner.fitness}")
    return winner, stats


def train_dqn(scenario, *, generations=300, worlds_per_generation=DEFAULT_WORLDS, workers=None,
              world_seed=None, checkpoint_interval=100, reward_window=DEFAULT_REWARD_WINDOW):
    """One online learner owns the replay buffer across successive worlds."""
    if workers not in (None, 1):
        raise ValueError("DQN uses a single online learner. Set workers to 1 or null.")
    if min(generations, worlds_per_generation, checkpoint_interval, reward_window) < 1:
        raise ValueError("Training counts and reward_window must be positive")
    spec = scenario.trainee
    policy = spec.dqn_class()(agent_version=spec.agent_version, reward_window=reward_window)
    if world_seed is None:
        world_seed = random.SystemRandom().getrandbits(64)
    print(f"Training {policy.model_path}, world seed {world_seed}", flush=True)
    for generation in range(generations):
        for seed in generation_seeds(world_seed, generation, worlds_per_generation):
            scenario.run(seed, policy)
        if (generation + 1) % checkpoint_interval == 0 or generation + 1 == generations:
            policy.save()
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP, help="Training JSON file")
    parser.add_argument("--train", help="Override the agent selected by the JSON")
    parser.add_argument("--steps", type=int, help="Override simulation steps per world")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="CHECKPOINT",
                        help="Continue the latest run, or supply a trusted checkpoint or run directory")
    parser.add_argument("--generations", type=int, help="Additional generations")
    parser.add_argument("--workers", type=int, help="Parallel processes (default CPU count)")
    parser.add_argument("--recurrent", action="store_true",
                        help="Allow recurrent connections for a new population. Resume uses saved configuration.")
    parser.add_argument("--worlds-per-generation", "--worlds", type=int,
                        help="Shared random worlds to average per genome (default 3 or saved count)")
    parser.add_argument("--world-seed", type=int,
                        help="Replay a world schedule (default random for new runs, saved on resume)")
    parser.add_argument("--checkpoint-interval", type=int, help="Generations per checkpoint")
    parser.add_argument("--reward-window", type=int, help="Transitions per average (default 1000 or saved window)")
    args = vars(parser.parse_args())
    try:
        scenario, options = load_setup(args.pop("setup"), train=args.pop("train"))
        steps = args.pop("steps")
        if steps is not None:
            if steps < 1:
                raise ValueError("steps must be positive")
            scenario = replace(scenario, rollout=replace(scenario.rollout, steps=steps))
        if args.pop("recurrent"):
            options["recurrent"] = True
        options.update({key: value for key, value in args.items() if value is not None})
    except (KeyError, TypeError, ValueError, OSError, pickle.UnpicklingError, EOFError) as exc:
        parser.error(f"Invalid training setup: {exc}")
    spec = scenario.trainee
    opponents = ", ".join(f"{o.spec.stacks} {o.spec.algorithm} {o.spec.creature}" for o in scenario.opponents)
    print(f"Training {spec.algorithm} {spec.creature}, {spec.frame_stack} frame(s), "
          f"{spec.stacks} stack(s), opponents: {opponents or 'none'}", flush=True)
    try:
        if spec.algorithm == "neat":
            train_neat(scenario=scenario, **options)
        else:
            if "resume" in options or "recurrent" in options:
                raise ValueError("DQN loads agent_version automatically. --resume and --recurrent require NEAT.")
            train_dqn(scenario, **options)
    except (ValueError, OSError, pickle.UnpicklingError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
