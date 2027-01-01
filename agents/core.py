"""Agent interfaces shared by all policies, including headless workers."""

import numpy as np


class Agent:
    """
    Base class of any agent. Must be inherited by any agent implementation.
    Any agent must implement own predict function. Implementation of learn function is optional.
    """
    # Opt out only when both predict and learn accept None for observations.
    requires_observation = True
    # Opt out only if learn accepts new_obs=None at the end of a turn.
    requires_next_observation = True
    # Opt in only when predict and learn release both frames after each transition.
    reuse_observation_frames = False
    # Replay agents receive a separate one-element action array by default.
    accepts_scalar_action = False

    def predict(self, obs) -> int:
        """Choose an index in the creature's discrete action space."""
        raise NotImplementedError

    def learn(self, old_obs, new_obs, action, metadata=None) -> None:
        """ Implements learning of an _agent. Unnecessary to implement if _agent does not learn. """
        pass


class MemoryFrameStack:
    """
        Class implements stack of observation frames. Any class to inherit it must contain
        observation_space attribute. Note: value of observation_space attribute will be modified.
    """

    def __init__(self, memory_frame_stack_length: int, *args, **kwargs):
        """
        :param memory_frame_stack_length: {positive integer}, if more than 1, requires several observation frames
        to stack together
        :param args:
        :param kwargs:
        """

        assert not hasattr(self, 'observation_space'), "MemoryFrameStack class must be initializaed before observation space attribute"

        if memory_frame_stack_length < 1:
            raise ValueError("memory_frame_stack_length must be positive")
        else:
            self._memory_frame_stack_length = memory_frame_stack_length

    def get_memory_frame_stack_length(self):
        return self._memory_frame_stack_length


class Observable:
    """
        Class to implement observation space.
        Must be inherited by any agent that intended to have an observation space.
        The class must be inherited after all observation space modifying classes.
    """

    def __init__(self,
                 observation_space: int | None = None,
                 creature_cls_or_operation_space=None,
                 *args, **kwargs):
        """
        :param observation_space default None, use this argument to set observation set manually
        :param creature_cls_or_operation_space default None, if value is given observation and action spaces are automatically parsed
        if both parameters are not None, then creature_cls_or_operation_space is used
        """

        if creature_cls_or_operation_space is not None:
            if isinstance(creature_cls_or_operation_space, tuple):
                self.observation_space, self.action_space = creature_cls_or_operation_space
            else:
                self.observation_space, self.action_space = creature_cls_or_operation_space.get_observation_action_spaces()
        elif observation_space is not None:
            self.observation_space = np.array(observation_space)
        else:
            raise ValueError("Provide observation_space or creature_cls_or_operation_space")

        if isinstance(self, MemoryFrameStack):
            assert hasattr(self, '_memory_frame_stack_length'), "MemoryFrameStack must be inherited before any class containing Observable"
            # Creature concatenates frames into a single flat vector.
            self.observation_space = (int(np.prod(self.observation_space)) * self._memory_frame_stack_length,)


class EvolBaseClass(Agent, Observable):
    """ Base class for all Evolutionary agents """

    AGENT_NAME = "NEATBaseClass"
    AGENT_SAVING_FREQUENCY = 1_000_000

    def __init__(self,
                 creature_cls_or_operation_space,
                 learning_enabled: bool = True,
                 reward_sink=None,
                 *args, **kwargs):
        """
        :param creature_cls_or_operation_space: class of a creature to be controlled by the agent. Use to automatically get
        observation and action spaces. Alternatively, tuple[int, int] can be given with manually set
        [observation space, action space] values
        :param learning_enabled - default True. Allows agent to learn. Set to False to disable learning and
        decrease computation time
        """
        Observable.__init__(self, creature_cls_or_operation_space=creature_cls_or_operation_space)
        self.learning_enabled: bool = learning_enabled
        self.reward_sink = reward_sink
        self.sum_reward: float = 0.0
        self.sum_steps: int = 0

    def _compute_reward(self, old_obs, new_obs, action, metadata: dict = None) -> float:
        """ Computes a reward for a given state"""
        raise NotImplementedError

    def learn(self, old_obs, new_obs, action, metadata: dict = None):
        if not self.learning_enabled:
            return
        if metadata is None:
            metadata = {}

        reward = self._compute_reward(old_obs, new_obs, action, metadata)

        self.sum_reward += reward
        self.sum_steps += 1
        if self.reward_sink is not None:
            self.reward_sink(reward)
