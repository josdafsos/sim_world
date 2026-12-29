"""Train a NEAT cow population or continue from a trusted population checkpoint."""

import argparse
from array import array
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
from agents.rewards import DEFAULT_REWARD_WINDOW, HEADER, RewardLog, read_rewards
from simulation.rollout import Rollout


def eval_genome(genome, config, seed=None, *, collect_rewards=False):
    """Keep scalar fitness for standalone evaluations. Workers never write files."""
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    rewards = array("d") if collect_rewards else None
    policy = NeatCow(network, reward_sink=rewards.append if collect_rewards else None)
    Rollout(seed, size=(25, 25)).run(policy)
    return (policy.sum_reward, rewards) if collect_rewards else policy.sum_reward


def new_population():
    config_path = Path(__file__).resolve().parent / "agents" / "config_neat_cow"
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, str(config_path))
    return neat.Population(config)


def latest_checkpoint(folder):
    files = (p for p in folder.rglob("neat-checkpoint-*")
             if p.is_file() and p.name.split("-")[-1].isdigit())
    latest = max(files, key=lambda p: (p.stat().st_mtime_ns, int(p.name.split("-")[-1])),
                 default=None)
    if latest is None:
        raise FileNotFoundError(f"No NEAT population checkpoints in {folder}")
    return latest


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


def start_run(resume, reward_window):
    root = Path(utils.agents_folder).resolve() / NeatCow.AGENT_NAME
    source = None
    state = None
    if resume is None:
        population = new_population()
    else:
        path = root if resume == "latest" else Path(resume).resolve()
        checkpoint = latest_checkpoint(path) if path.is_dir() or resume == "latest" else path
        if checkpoint.name == "winner-feedforward.pickle":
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
                   reward_window=None):
    """Run additional generations. Only the coordinator writes training artifacts."""
    if generations < 1 or checkpoint_interval < 1 or (workers is not None and workers < 1):
        raise ValueError("generations, checkpoint_interval and workers must be positive")
    population, log = start_run(resume, reward_window)
    folder = log.path.parent
    print(f"Training output: {folder}", flush=True)
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)
    first = population.generation

    with multiprocessing.Pool(workers) as pool:
        def evaluate_generation(genomes, config):
            generation = population.generation
            if generation > first and (generation - first) % checkpoint_interval == 0:
                save_checkpoint(population, log, folder)
            # Elites can be re-evaluated in place on the next world's seed.
            if population.best_genome is not None:
                population.best_genome = deepcopy(population.best_genome)
            seed = None if config.seed is None else config.seed + generation
            evaluate = partial(eval_genome, config=config, seed=seed, collect_rewards=True)
            # Ordered results keep window boundaries independent of worker timing.
            results = pool.imap(evaluate, (genome for _, genome in genomes))
            for (_, genome), (fitness, rewards) in zip(genomes, results):
                genome.fitness = fitness
                log.extend(rewards)

        winner = population.run(evaluate_generation, generations)

    save_checkpoint(population, log, folder)
    with (folder / "winner-feedforward.pickle").open("wb") as file:
        pickle.dump(winner, file)
    print(f"Best genome {winner.key}, fitness {winner.fitness}")
    return winner, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", nargs="?", const="latest", metavar="CHECKPOINT",
                        help="Continue the latest run, or supply a trusted checkpoint or run directory")
    parser.add_argument("--generations", type=int, default=300, help="Additional generations (default 300)")
    parser.add_argument("--workers", type=int, help="Parallel processes (default CPU count)")
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Generations per checkpoint")
    parser.add_argument("--reward-window", type=int, help="Transitions per average (default 1000 or saved window)")
    try:
        train_neat_cow(**vars(parser.parse_args()))
    except (ValueError, FileNotFoundError, pickle.UnpicklingError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
