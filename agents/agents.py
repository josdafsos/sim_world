""" Module containing agents implementations """

import random

from agents.core import Agent, EvolBaseClass, MemoryFrameStack
from simulation.random_stream import has_native_stream
import creatures


def _cow_reward(metadata):
    # A full merge ends a stack's trajectory without any casualties.
    died = metadata.get("dead", metadata["species_cnt"] < 1)
    return metadata["species_cnt_change"] - int(died)


class RandomAgent(Agent):
    def __init__(self, rng=None):
        self.rng = random if rng is None else rng
        _, self.action_space = self.species.get_observation_action_spaces()
        self.learning_enabled = type(self).learn is not Agent.learn
        self._native_randint = None
        if (has_native_stream(self.rng, getattr(self.rng, "random", None))
                and self.rng.draw_action is not None and 0 < self.action_space <= 0x7fffffff):
            self._native_randint = self.rng.randint

    @property
    def requires_observation(self):
        # A custom decision or transition callback may read the frame.
        return type(self).predict is not RandomAgent.predict or self.learning_enabled

    def predict(self, obs) -> int:
        # Keep overrides and instrumentation installed after construction live.
        if self._native_randint is not None and self.rng.randint == self._native_randint:
            return self.rng.draw_action(self.action_space)
        return self.rng.randint(0, self.action_space - 1)


class RandomCow(RandomAgent):
    species = creatures.Cow


class RandomWolf(RandomAgent):
    species = creatures.Wolf


class NeatAgent(MemoryFrameStack, EvolBaseClass):
    """Fitness belongs to the population member. Each stack owns its memory."""

    DEFAULT_FRAMES = 1

    def __init__(self, model, *, frame_stack=None, reward_sink=None, learning_enabled=True):
        MemoryFrameStack.__init__(self, self.DEFAULT_FRAMES if frame_stack is None else frame_stack)
        EvolBaseClass.__init__(self, self.species, reward_sink=reward_sink, learning_enabled=learning_enabled)
        self.model = model

    def for_stack(self):
        from agents.neat_inference import CompiledNetwork, stack_network

        if (not self.learning_enabled and self.reuse_observation_frames
                and self.get_memory_frame_stack_length() == 1
                and isinstance(self.model, CompiledNetwork) and not self.model.recurrent):
            # Only the graph is shared. A split must never overwrite its parent's frame.
            controller = type(self)(self.model.fresh(), frame_stack=1, learning_enabled=False)
            controller.decision_input = controller.model.input_frame
            if type(self).predict is NeatAgent.predict:
                controller.live_predictor = controller.model.activate_live
            return controller
        model = stack_network(self.model)
        if model is self.model:
            return self
        return type(self)(model, frame_stack=self.get_memory_frame_stack_length(), learning_enabled=False)

    def predict(self, obs) -> int:
        if hasattr(type(self.model), "activate_action"):
            return self.model.activate_action(obs, self.action_space)
        outputs = self.model.activate(obs)
        if len(outputs) == 1:
            # Previously saved single-output genomes used tanh. Cover the full
            # action space and clamp outliers from other activation functions.
            index = int((outputs[0] + 1) * self.action_space / 2)
            return max(0, min(self.action_space - 1, index))
        if len(outputs) != self.action_space:
            raise ValueError(f"Expected {self.action_space} NEAT outputs, got {len(outputs)}")
        return max(range(self.action_space), key=outputs.__getitem__)


class NeatCow(NeatAgent):
    AGENT_NAME = "neat_cow"
    species = creatures.Cow

    def _compute_reward(self, old_obs, new_obs, action, metadata):
        return _cow_reward(metadata)


class NeatWolf(NeatAgent):
    AGENT_NAME = "neat_wolf"
    species = creatures.Wolf
    DEFAULT_FRAMES = 5

    def _compute_reward(self, old_obs, new_obs, action, metadata):
        # A birth and a casualty can occur before the same decision.
        change = metadata["species_cnt_change"]
        births = max(change, metadata.get("births", 0))
        deaths = births - change
        return 0.05 * births - deaths + (0.1 if metadata.get("ate_food") else 0.0)


def __getattr__(name):
    """Preserve the original DQN imports without loading Torch in every worker."""
    if name in {"DQNCow", "DQNMemoryWolf", "DQNWolf"}:
        from agents import dqn
        return getattr(dqn, name)
    raise AttributeError(name)
