"""JSON training scenarios and worker-local opponent policies."""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle

import utils
from agents.agents import NeatCow, NeatWolf, RandomCow, RandomWolf
from agents.neat_checkpoint import checkpoint_location, latest_checkpoint, load_best_genome
from agents.neat_inference import build_network
from creatures import Cow, Wolf
from simulation.rollout import Rollout


DEFAULT_SETUP = Path(__file__).resolve().parents[1] / "training_setup.json"
SPECIES = {"cow": Cow, "wolf": Wolf}
NEAT = {"cow": NeatCow, "wolf": NeatWolf}
RANDOM = {"cow": RandomCow, "wolf": RandomWolf}


@dataclass(frozen=True)
class AgentSpec:
    algorithm: str
    creature: str
    stacks: int
    frame_stack: int = 1
    config: str | None = None
    checkpoint: str | None = None
    on_missing_checkpoint: str | None = None
    resume: str | None = None
    agent_version: str | None = None
    spawn: tuple[str, ...] = ()

    @property
    def species(self):
        return SPECIES[self.creature]

    def dqn_class(self):
        # Keep Torch out of NEAT-only workers.
        from agents.dqn import DQNCow, DQNWolf, DQNMemoryWolf
        if self.creature == "cow":
            return DQNCow
        return DQNMemoryWolf if self.frame_stack > 1 else DQNWolf

    def dqn_path(self):
        return Path(utils.agents_folder) / self.dqn_class().AGENT_NAME / (self.agent_version + ".zip")

    def validate(self):
        if self.creature not in SPECIES or self.algorithm not in ("random", "neat", "dqn"):
            raise ValueError(f"Unknown creature or algorithm: {self.creature}, {self.algorithm}")
        if any(type(n) is not int or n < 1 for n in (self.stacks, self.frame_stack)):
            raise ValueError("stacks and frame_stack must be positive integers")
        if self.algorithm == "neat" and not self.config:
            raise ValueError("NEAT agents require a config file")
        if self.algorithm == "dqn":
            if not self.agent_version or Path(self.agent_version).name != self.agent_version:
                raise ValueError("DQN requires an agent_version name without a directory")
        if self.algorithm != "neat" and self.frame_stack != 1:
            if (self.algorithm, self.creature, self.frame_stack) != ("dqn", "wolf", 10):
                raise ValueError("Only NEAT and the 10-frame DQN wolf support stacked observations")


@lru_cache(maxsize=8)
def _frozen_network(data):
    genome, config = pickle.loads(data)
    return build_network(genome, config)


@lru_cache(maxsize=4)
def _frozen_dqn(spec, path, digest):
    # Workers may use a different model directory. Never initialize a fresh opponent.
    if hashlib.sha256(path.read_bytes()).digest() != digest:
        raise ValueError(f"Frozen DQN model differs from the coordinator's copy: {path}")
    model = spec.dqn_class()(agent_version=spec.agent_version, learning_enabled=False)
    model.epsilon = 0.0
    return model


@dataclass(frozen=True)
class Opponent:
    spec: AgentSpec
    network: bytes | None = None
    dqn_digest: bytes | None = None

    @classmethod
    def prepare(cls, spec):
        if spec.algorithm == "neat":
            if not spec.checkpoint:
                raise ValueError("A frozen NEAT agent requires a population checkpoint or run directory")
            path = checkpoint_location(spec.checkpoint, species=spec.species)
            if path.is_dir():
                try:
                    path = latest_checkpoint(path)
                except FileNotFoundError as exc:
                    raise FileNotFoundError(
                        f"No saved NEAT {spec.creature} checkpoint in {path}. "
                        "Wait for training to save a population checkpoint or set checkpoint to an existing file."
                    ) from exc
            if not path.is_file():
                raise FileNotFoundError(f"Missing frozen {spec.creature} checkpoint {path}. "
                                        "Set checkpoint to a saved population file or run directory.")
            genome, config = load_best_genome(path, species=spec.species, frame_stack=spec.frame_stack)
            vars(config).pop("training_state", None)
            print(f"Frozen {spec.creature}: genome {genome.key}, fitness {genome.fitness} from {path}")
            # Send just the winner and its config, never the population or a local path dependency.
            return cls(spec, pickle.dumps((genome, config)))
        if spec.algorithm == "dqn":
            path = spec.dqn_path()
            if not path.is_file():
                raise FileNotFoundError(f"Missing frozen DQN model {path}")
            return cls(spec, dqn_digest=hashlib.sha256(path.read_bytes()).digest())
        return cls(spec)

    def policy(self, world):
        spec = self.spec
        if spec.algorithm == "random":
            return RANDOM[spec.creature](world.rng)
        if spec.algorithm == "dqn":
            return _frozen_dqn(spec, spec.dqn_path(), self.dqn_digest)
        agent = NEAT[spec.creature](_frozen_network(self.network), frame_stack=spec.frame_stack,
                                    learning_enabled=False)
        agent.requires_next_observation = False
        agent.reuse_observation_frames = True
        agent.accepts_scalar_action = True
        return agent


@dataclass(frozen=True)
class Scenario:
    rollout: Rollout
    trainee: AgentSpec
    opponents: tuple[Opponent, ...]

    def groups(self, world, policy):
        """Use the same initial populations and respawn order in training and playback."""
        yield self.trainee.species, policy, self.trainee.stacks
        for other in self.opponents:
            yield other.spec.species, other.policy(world), other.spec.stacks

    def run(self, seed, policy):
        return replace(self.rollout, seed=seed).run(groups=lambda world: self.groups(world, policy))


def load_setup(path=DEFAULT_SETUP, *, train=None, allow_fallback=True):
    """Resolve paths at the coordinator and load only the active opponents."""
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    selected = train or data["train"]
    agents = {}
    for name, options in data["agents"].items():
        fields = dict(options)
        if fields.get("config"):
            fields["config"] = str((path.parent / fields["config"]).resolve())
        spawn = fields.get("spawn", [])
        if not isinstance(spawn, list) or not all(isinstance(s, str) for s in spawn):
            raise ValueError(f"{name}.spawn must be a list of agent names")
        spec = AgentSpec(**dict(fields, spawn=tuple(spawn)))
        spec.validate()
        if spec.algorithm == "neat":
            for key in ("checkpoint", "resume"):
                value = getattr(spec, key)
                if value is not None:
                    location = checkpoint_location(value, species=spec.species, base=path.parent)
                    spec = replace(spec, **{key: str(location)})
        agents[name] = spec
    if selected not in agents or agents[selected].algorithm == "random":
        raise ValueError(f"Select a trainable NEAT or DQN agent, got {selected!r}")
    target = agents[selected]
    names = (selected, *target.spawn)
    if len(set(names)) != len(names) or not all(n in agents for n in names):
        raise ValueError(f"Unknown or repeated agent in training roster: {names}")
    world = data["world"]
    size = tuple(world["size"])
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in (*size, world["steps"])):
        raise ValueError("World size needs two positive dimensions and steps must be positive")
    if sum(agents[n].stacks for n in names) > size[0] * size[1]:
        raise ValueError("The configured stacks do not fit in the world")
    rollout = Rollout(seed=None, population=0, **dict(world, size=size))
    if rollout.generation_method not in ("random", "consistent_random"):
        raise ValueError("Unknown world generation_method")
    if type(rollout.reset_on_dead_world) is not bool or type(rollout.jit) is not bool:
        raise ValueError("reset_on_dead_world and jit must be booleans")
    options = dict(data.get("training", {}))
    allowed = {"workers", "generations", "worlds_per_generation", "world_seed",
               "checkpoint_interval", "reward_window"}
    if options.keys() - allowed:
        raise ValueError(f"Unknown training options: {sorted(options.keys() - allowed)}")
    for key, value in options.items():
        if value is None and key in ("workers", "world_seed"):
            continue
        if type(value) is not int or (key != "world_seed" and value < 1):
            raise ValueError(f"Invalid training value for {key}: {value!r}")
    if target.resume:
        options["resume"] = target.resume
    opponents = []
    for name in target.spawn:
        spec = agents[name]
        try:
            opponents.append(Opponent.prepare(spec))
        except FileNotFoundError:
            fallback = spec.on_missing_checkpoint
            if not allow_fallback or not fallback:
                raise
            other = agents.get(fallback)
            if other is None or other.algorithm != "random" or other.creature != spec.creature:
                raise ValueError(f"{name}.on_missing_checkpoint must name a random {spec.creature} policy")
            print(f"Missing checkpoint for {name}. Using {fallback} for this run.", flush=True)
            opponents.append(Opponent(replace(other, stacks=spec.stacks)))
    return Scenario(rollout, target, tuple(opponents)), options
