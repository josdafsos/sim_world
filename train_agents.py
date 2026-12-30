"""Train a NEAT cow population or continue from a trusted population checkpoint."""

import argparse
from array import array
from contextlib import nullcontext
from copy import copy, deepcopy
import csv
from datetime import datetime
from functools import partial
import multiprocessing
from pathlib import Path
import pickle
import random

import neat

import utils
from agents.agents import NeatCow
from agents.neat_checkpoint import latest_checkpoint
from agents.neat_inference import build_network
from agents.rewards import DEFAULT_REWARD_WINDOW, HEADER, RewardLog, read_rewards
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


def evaluate_worlds(genome, config, seeds, *, collect_rewards=False, optimized=True):
    """Build one worker-local network and score independent worlds equally."""
    if not seeds:
        raise ValueError("Provide at least one world seed")
    network = build_network(genome, config, optimized=optimized)
    rewards = array("d") if collect_rewards else None
    total = 0
    for seed in seeds:
        policy = NeatCow(network, reward_sink=rewards.append if collect_rewards else None)
        # Fitness depends only on outcome metadata. There is no replay buffer.
        policy.requires_next_observation = False
        policy.reuse_observation_frames = True
        training_rollout(seed).run(policy)
        total += policy.sum_reward
    fitness = total / len(seeds)
    return (fitness, rewards) if collect_rewards else fitness


def new_population(*, recurrent=False):
    config_path = Path(__file__).resolve().parent / "agents" / "config_neat_cow"
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, str(config_path))
    if recurrent:
        config.genome_config.feed_forward = False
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


def start_run(resume, reward_window, *, recurrent=False):
    root = Path(utils.agents_folder).resolve() / NeatCow.AGENT_NAME
    source = None
    state = None
    if resume is None:
        population = new_population(recurrent=recurrent)
    else:
        if recurrent:
            raise ValueError("Resume uses the network type saved in the checkpoint. Omit --recurrent.")
        path = root if resume == "latest" else Path(resume).resolve()
        checkpoint = latest_checkpoint(path) if path.is_dir() or resume == "latest" else path
        if checkpoint.name in ("winner-feedforward.pickle", "winner-recurrent.pickle"):
            raise ValueError("Use the run directory to resume its population checkpoint")
        print(f"Restoring {checkpoint}")
        population = neat.Checkpointer.restore_checkpoint(str(checkpoint))
        saved = vars(population.config).pop("training_state", None)
        if saved:
            state = saved["rewards"]
            population.best_genome = saved["best"]
            # Population.__init__ reseeds from config during restoration.
            random.setstate(saved["rng"])
            source = checkpoint.parent / "rewards.csv"

    if reward_window is None:
        reward_window = state["window"] if state else DEFAULT_REWARD_WINDOW
    if reward_window < 1:
        raise ValueError("reward_window must be positive")

    # Fork older checkpoints instead of appending to a newer trajectory.
    history = None
    if source and source.is_file():
        history = list(read_rewards(source))
        if (source.parent.parent == root and checkpoint == latest_checkpoint(source.parent)
                and (not history or history[-1][0] <= state["steps"])):
            return population, RewardLog(source, reward_window, state=state)

    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    path = folder / "rewards.csv"
    if history:
        with path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(HEADER)
            writer.writerows(row for row in history if row[0] <= state["steps"])
    return population, RewardLog(path, reward_window, state=state)


def train_neat_cow(*, resume=None, generations=300, workers=None, checkpoint_interval=100,
                   reward_window=None, worlds_per_generation=None, world_seed=None, recurrent=False,
                   executor=None):
    """Run locally or use a caller-owned executor with an ordered map method."""
    if executor is not None and workers is not None:
        raise ValueError("Configure worker count on the supplied executor")
    if generations < 1 or checkpoint_interval < 1 or (workers is not None and workers < 1):
        raise ValueError("generations, checkpoint_interval and workers must be positive")
    if worlds_per_generation is not None and not 1 <= worlds_per_generation <= 2**32:
        raise ValueError("worlds_per_generation must be between 1 and 2**32")
    population, log = start_run(resume, reward_window, recurrent=recurrent)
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
            evaluate = partial(evaluate_worlds, config=config, seeds=seeds, collect_rewards=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", nargs="?", const="latest", metavar="CHECKPOINT",
                        help="Continue the latest run, or supply a trusted checkpoint or run directory")
    parser.add_argument("--generations", type=int, default=300, help="Additional generations (default 300)")
    parser.add_argument("--workers", type=int, help="Parallel processes (default CPU count)")
    parser.add_argument("--recurrent", action="store_true",
                        help="Allow recurrent connections for a new population. Resume uses saved configuration.")
    parser.add_argument("--worlds-per-generation", "--worlds", type=int,
                        help="Shared random worlds to average per genome (default 3 or saved count)")
    parser.add_argument("--world-seed", type=int,
                        help="Replay a world schedule (default random for new runs, saved on resume)")
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Generations per checkpoint")
    parser.add_argument("--reward-window", type=int, help="Transitions per average (default 1000 or saved window)")
    try:
        train_neat_cow(**vars(parser.parse_args()))
    except (ValueError, FileNotFoundError, pickle.UnpicklingError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
