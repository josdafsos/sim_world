"""Find trusted local NEAT checkpoints and load cow policies for viewing."""

import gzip
from pathlib import Path
import pickle

import neat

import utils
from agents.agents import NeatCow
from creatures import Cow


def latest_checkpoint(folder):
    files = (p for p in Path(folder).rglob("neat-checkpoint-*")
             if p.is_file() and p.name.split("-")[-1].isdigit())
    latest = max(files, key=lambda p: (p.stat().st_mtime_ns, int(p.name.split("-")[-1])),
                 default=None)
    if latest is None:
        raise FileNotFoundError(f"No NEAT population checkpoints in {folder}")
    return latest


def viewer_checkpoint(path=None):
    if path is not None:
        path = Path(path)
        return latest_checkpoint(path) if path.is_dir() else path
    root = Path(utils.agents_folder) / NeatCow.AGENT_NAME
    try:
        return latest_checkpoint(root)
    except FileNotFoundError:
        # Older training scripts saved directly beside main.py.
        legacy = (p for p in root.parent.parent.glob("neat-checkpoint*")
                  if p.is_file() and p.name.split("-")[-1].isdigit())
        latest = max(legacy, key=lambda p: p.stat().st_mtime_ns, default=None)
        if latest is None:
            raise FileNotFoundError(f"No checkpoints in {root}. Supply --checkpoint PATH") from None
        return latest


def load_best_cow(path):
    """Return a read-only policy and its genome from a trusted neat-python 1.1 file."""
    # restore_checkpoint reseeds the process RNG and replaces the reporters
    # that hold the only historical winners in older checkpoints.
    try:
        with gzip.open(path, "rb") as file:
            _, config, population, species, _ = pickle.load(file)
        shape, actions = Cow.get_observation_action_spaces()
        settings = config.genome_config
        if (not settings.feed_forward or settings.num_inputs != shape[0]
                or settings.num_outputs not in (1, actions)):
            raise ValueError(f"Expected a feed-forward cow network with {shape[0]} inputs "
                             f"and 1 or {actions} outputs")
        best = getattr(config, "training_state", {}).get("best")
        if best is None:
            # The next generation includes offspring that have never been scored.
            candidates = list(population.values())
            for reporter in species.reporters.reporters:
                if isinstance(reporter, neat.StatisticsReporter):
                    candidates.extend(reporter.most_fit_genomes)
            best = max((g for g in candidates if g.fitness is not None),
                       key=lambda g: g.fitness, default=None)
        if best is None or best.fitness is None:
            raise ValueError(f"No evaluated genomes in {path}")
        model = neat.nn.FeedForwardNetwork.create(best, config)
    except (gzip.BadGzipFile, EOFError, pickle.UnpicklingError, AttributeError, ImportError,
            TypeError, KeyError) as exc:
        raise ValueError(f"Cannot load {path} as a NEAT population checkpoint: {exc}") from exc
    return NeatCow(model, learning_enabled=False), best
