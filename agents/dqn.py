"""Stable Baselines policies, loaded only when a DQN is requested."""

import creatures
from agents.base_agents import DQNBaseClass, MemoryFrameStack
from agents.agents import _cow_reward
from agents.rewards import DEFAULT_REWARD_WINDOW


class DQNCow(DQNBaseClass):

    AGENT_NAME = "dqn_cow"

    def __init__(self,
                 agent_version: str = "new_agent",
                 verbose: int = 0,
                 epsilon: float | tuple[float, float, int] = 0.3,
                 learning_enabled: bool = True,
                 reward_window: int = DEFAULT_REWARD_WINDOW):

        super().__init__(agent_version,
                         verbose,
                         creatures.Cow,
                         reward_window=reward_window,
                         epsilon=epsilon,
                         gradient_steps=-1,
                         learning_enabled=learning_enabled)

    def _get_is_done(self, new_obs, metadata):
        return metadata["species_cnt"] < 1

    def _compute_reward(self, old_obs, new_obs, action, metadata):
        return _cow_reward(metadata)


class DQNWolf(DQNBaseClass):

    AGENT_NAME = "dqn_wolf"

    def __init__(self,
                 agent_version: str = "new _agent",
                 verbose: int = 0,
                 learning_enabled: bool = True,
                 epsilon: float = 0.1,
                 reward_window: int = DEFAULT_REWARD_WINDOW):

        super().__init__(agent_version,
                         verbose,
                         creatures.Wolf,
                         reward_window=reward_window,
                         epsilon=epsilon,
                         gradient_steps=-1,
                         learning_enabled=learning_enabled)

    def _get_is_done(self, new_obs, metadata=None):
        if metadata and "species_cnt" in metadata:
            return metadata["species_cnt"] < 1
        return new_obs[-creatures.Wolf.OBSERVATION_SPACE[0] + 4] < 1e-5

    def _compute_reward(self, old_obs, new_obs, action, metadata=None):
        if metadata and "species_cnt_change" in metadata:
            return metadata["species_cnt_change"]
        return new_obs[-creatures.Wolf.OBSERVATION_SPACE[0] + 5]


class DQNMemoryWolf(MemoryFrameStack, DQNWolf):

    AGENT_NAME = "dqn_memory_wolf"

    def __init__(self, agent_version: str = "new_agent", verbose: int = 0,
                 learning_enabled: bool = True, reward_window: int = DEFAULT_REWARD_WINDOW):
        MemoryFrameStack.__init__(self, memory_frame_stack_length=10)
        DQNWolf.__init__(self, agent_version, verbose, learning_enabled, epsilon=0.20,
                         reward_window=reward_window)
