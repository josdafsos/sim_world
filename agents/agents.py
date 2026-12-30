""" Module containing agents implementations """

import random

from agents.core import Agent, EvolBaseClass
import creatures


def _cow_reward(metadata):
    # A full merge ends a stack's trajectory without any casualties.
    died = metadata.get("dead", metadata["species_cnt"] < 1)
    return metadata["species_cnt_change"] - int(died)


class RandomCow(Agent):
    def __init__(self, rng=None):
        self.rng = random if rng is None else rng
        _, self.action_space = creatures.Cow.get_observation_action_spaces()

    def predict(self, obs) -> int:
        return self.rng.randint(0, self.action_space - 1)


class NeatCow(EvolBaseClass):
    AGENT_NAME = "neat_cow"

    def __init__(self, model, *, reward_sink=None, learning_enabled=True):
        super().__init__(creature_cls_or_operation_space=creatures.Cow, reward_sink=reward_sink,
                         learning_enabled=learning_enabled)
        self.model = model

    def for_stack(self):
        from agents.neat_inference import stack_network

        model = stack_network(self.model)
        if model is self.model:
            return self
        return NeatCow(model, learning_enabled=False)

    def _compute_reward(self, old_obs, new_obs, action, metadata):
        return _cow_reward(metadata)

    def predict(self, obs) -> int:
        outputs = self.model.activate(obs)
        if len(outputs) == 1:
            # Previously saved single-output genomes used tanh. Cover the full
            # action space and clamp outliers from other activation functions.
            index = int((outputs[0] + 1) * self.action_space / 2)
            return max(0, min(self.action_space - 1, index))
        if len(outputs) != self.action_space:
            raise ValueError(f"Expected {self.action_space} NEAT outputs, got {len(outputs)}")
        return max(range(self.action_space), key=outputs.__getitem__)


def __getattr__(name):
    """Preserve the original DQN imports without loading Torch in every worker."""
    if name in {"DQNCow", "DQNMemoryWolf", "DQNWolf"}:
        from agents import dqn
        return getattr(dqn, name)
    raise AttributeError(name)
