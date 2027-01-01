"""Find trusted local NEAT checkpoints and load evaluated policies."""

import gzip
from pathlib import Path
import pickle

import neat

import utils
from agents.agents import NeatCow
from agents.neat_inference import build_network
from creatures import Cow


def agent_folder(species):
    return Path(utils.agents_folder).resolve() / f"neat_{species.TYPE}"


def _newest(folder, filename=None):
    files = (p for p in Path(folder).rglob("neat-checkpoint-*")
             if p.is_file() and p.name.removeprefix("neat-checkpoint-").isdigit()
             and (filename is None or p.name == filename))
    return max(files, key=lambda p: (p.stat().st_mtime_ns, int(p.name.split("-")[-1]),
                                     int(p.parent.name) if p.parent.name.isdigit() else 0), default=None)


def latest_checkpoint(folder):
    latest = _newest(folder)
    if latest is None:
        raise FileNotFoundError(f"No NEAT population checkpoints in {folder}")
    return latest


def checkpoint_location(value=None, *, species=Cow, base=None):
    """Resolve short names inside the species folder. Keep explicit paths portable."""
    root = agent_folder(species)
    if value is None or str(value) in ("latest", root.name):
        return root
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    if str(value).startswith(("./", ".\\", "../", "..\\")):
        return (Path(base or Path.cwd()) / path).resolve()
    if len(path.parts) == 1:
        if path.name.startswith("neat-checkpoint-"):
            return _newest(root, path.name) or root / path
        return root / path
    # A version and filename can be supplied together, e.g. 2/neat-checkpoint-100.
    if path.parts and (path.parts[0].isdigit() or (root / path.parts[0]).is_dir()):
        return (root / path).resolve()
    return (Path(base or Path.cwd()) / path).resolve()


def viewer_checkpoint(path=None):
    location = checkpoint_location(path)
    return latest_checkpoint(location) if location.is_dir() else location


def validate_network(config, species, frame_stack):
    shape, actions = species.get_observation_action_spaces()
    inputs = shape[0] * frame_stack
    settings = config.genome_config
    if (getattr(config, "training_species", species.TYPE) != species.TYPE
            or settings.num_inputs != inputs or settings.num_outputs not in (1, actions)):
        raise ValueError(f"Expected a {species.TYPE} network with {inputs} inputs "
                         f"and 1 or {actions} outputs, got {settings.num_inputs} and {settings.num_outputs}")


def load_best_genome(path, *, species=Cow, frame_stack=1):
    """Read the winner and its config without restoring the training process."""
    # restore_checkpoint reseeds the process RNG and replaces the reporters
    # that hold the only historical winners in older checkpoints.
    try:
        with gzip.open(path, "rb") as file:
            _, config, population, species_set, _ = pickle.load(file)
        validate_network(config, species, frame_stack)
        best = getattr(config, "training_state", {}).get("best")
        if best is None:
            # The next generation includes offspring that have never been scored.
            candidates = list(population.values())
            for reporter in species_set.reporters.reporters:
                if isinstance(reporter, neat.StatisticsReporter):
                    candidates.extend(reporter.most_fit_genomes)
            best = max((g for g in candidates if g.fitness is not None),
                       key=lambda g: g.fitness, default=None)
        if best is None or best.fitness is None:
            raise ValueError(f"No evaluated genomes in {path}")
        return best, config
    except (gzip.BadGzipFile, EOFError, pickle.UnpicklingError, AttributeError, ImportError,
            TypeError, KeyError) as exc:
        raise ValueError(f"Cannot load {path} as a NEAT population checkpoint: {exc}") from exc


def load_best_cow(path):
    """Return a read-only policy and its genome from a trusted neat-python 1.1 file."""
    best, config = load_best_genome(path)
    return NeatCow(build_network(best, config), learning_enabled=False), best
