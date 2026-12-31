"""Stable Baselines DQN adapter for the simulation's manual rollout loop."""

import os
import random
from datetime import datetime
from pathlib import Path
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common import logger
import gymnasium as gym
import torch

import utils
from agents.core import Agent, EvolBaseClass, MemoryFrameStack, Observable
from agents.rewards import DEFAULT_REWARD_WINDOW, RewardLog


class EmptyEnvironment(gym.Env):
    """ Supplementary class to create StableBaselines agents. """

    def __init__(self, obs_shape=(4,), n_actions=2):
        super().__init__()

        # Define observation and action spaces
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(n_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, True, False, {}


class DQNBaseClass(Agent, Observable):
    """ Base class for all DQN agents """

    AGENT_NAME = "DQNBaseClass"
    AGENT_SAVING_FREQUENCY = 100_000

    def __init__(self, agent_version,
                 verbose: int,
                 creature_cls_or_operation_space: tuple | type,
                 learning_rate: float = 1e-5,
                 batch_size: int = 32,
                 epsilon: float | tuple[float, float, int] = 0.1,
                 gradient_steps: int = 1,
                 policy_kwargs: dict = None,
                 learning_enabled: bool = True,
                 reward_window: int = DEFAULT_REWARD_WINDOW,
                 *args,
                 **kwargs
                 ):
        """
        :param agent_version:
        :param verbose: {0, 1, 2} if more than 0 adds status information into console,
        1 - base information, 2 - all information
        :param creature_cls_or_operation_space: class of a creature to be controlled by the agent. Use to automatically get
        observation and action spaces. Alternatively, tuple[int, int] can be given with manually set
        [observation space, action space] values
        :param learning_rate:
        :param batch_size:
        :param epsilon: float [0, 1] probability of taking a random action instead of using agent's predict function
        tuple(initial epsilon value, final epsilon value, step to reach final value),
        epsilon will be linearly reduced until it reaches the final value at which it will be kept.
        :param gradient_steps: positive number of updates, or -1 for one per collected transition
        :param policy_kwargs: dictionary to define neural network topology. If None, default topology is used
        :param memory_frame_stack_length: {positive integer} number of observation frames stacked together
        :param learning_enabled - default True. Allows agent to learn. Set to False to disable learning and
        decrease computation time
        """

        self.model = None
        self.learning_rate: float = learning_rate  # for the model
        self.batch_size: int = batch_size  # for model
        self.verbose: int = verbose  # if > 0 then outputs _agent states and related info
        self.learning_enabled = learning_enabled

        Observable.__init__(self, creature_cls_or_operation_space=creature_cls_or_operation_space)

        self.sum_reward: float = 0  # total reward before model is saved
        self.sum_steps: int = 0  # total steps before model is saved
        self._steps_done: int = 0  # counter on how many predictions has been made since agent's initialization

        if isinstance(epsilon, float):
            self.epsilon: float = epsilon  # defines the current probability of taking a non-greedy action
            self.initial_epsilon, self.final_epsilon, self.max_epsilon_steps = None, None, None
        else:
            self.initial_epsilon = epsilon[0]
            self.epsilon = self.initial_epsilon
            self.final_epsilon = epsilon[1]
            self.max_epsilon_steps = epsilon[2]

        # SB3 normally expands -1 during rollout collection. Each call to learn()
        # collects exactly one transition and calls train() directly.
        self.gradient_steps = 1 if gradient_steps == -1 else gradient_steps
        if self.gradient_steps < 1:
            raise ValueError("gradient_steps must be positive or -1")
        self._saving_counter: int = 0  # counter to save model after a certain number of learning steps

        self.model_path = os.path.join(utils.agents_folder, self.AGENT_NAME, agent_version)  # path to the model

        # defines the topology of the neural network
        if policy_kwargs is None:
            self._policy_kwargs = dict(
                net_arch=[256, 256],  # hidden layers with VALUE neurons each
                # activation_fn=torch.nn.ReLU
                activation_fn=torch.nn.ELU
            )
        else:
            self._policy_kwargs = policy_kwargs
        if Path(self.model_path + ".zip").exists():
            self._load_model()
        else:
            self._get_new_model()

        self.model.set_logger(logger.Logger(None, []))
        self.reward_log = None
        if learning_enabled:
            self.reward_log = RewardLog(
                self.model_path + "_rewards.csv", reward_window, steps=self.model.num_timesteps,
                state=getattr(self.model, "reward_log_state", None),
            )

    def _load_model(self):
        if self.verbose > 0:
            print("loading DQN model: ", self.model_path)
        custom_objects = {'learning_rate': self.learning_rate}
        self.model = DQN.load(self.model_path, custom_objects=custom_objects)
        # Old checkpoints counted empty train(-1) calls as negative updates.
        self.model._n_updates = max(0, self.model._n_updates)
        self.model.gradient_steps = self.gradient_steps

    def _get_new_model(self):
        env = EmptyEnvironment(obs_shape=self.observation_space, n_actions=self.action_space)
        self.model = DQN("MlpPolicy",
                         env,
                         learning_rate=self.learning_rate,
                         policy_kwargs=self._policy_kwargs,
                         exploration_fraction=0.3,
                         exploration_initial_eps=0.07,
                         exploration_final_eps=0.07,
                         gradient_steps=self.gradient_steps,
                         batch_size=self.batch_size,
                         verbose=self.verbose)

        if self.verbose > 0:
            print("New model was generated for ", self.AGENT_NAME)
            print(self.model.policy)

    def save(self):
        """Persist the online learner and its reward window at a run boundary."""
        self._save_model()

    def _save_model(self):
        if self.verbose > 0:
            if self.sum_steps != 0:
                average_reward = self.sum_reward / self.sum_steps
            else:
                average_reward = 0
                print("sum steps equals zero, average reward cannot be computed")
            self.sum_steps = 0
            self.sum_reward = 0
            print("saving model, " + self.AGENT_NAME + " ", datetime.now(),
                  ". Average reward for saving iteration: ", average_reward,
                  " Epsilon: ", self.epsilon)
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        if self.reward_log is not None:
            self.model.reward_log_state = self.reward_log.state()
        self.model.save(self.model_path)

    def _train_network(self):
        if self.model.replay_buffer.size() > self.model.batch_size:
            self.model.train(batch_size=self.model.batch_size, gradient_steps=self.gradient_steps)
            self._saving_counter += 1
            if self.verbose > 2:
                print("training ongoing")
            if self._saving_counter > self.AGENT_SAVING_FREQUENCY:
                self._save_model()
                self._saving_counter = 0

    def _compute_reward(self, old_obs, new_obs, action, metadata=None) -> float:
        """ Computes a reward for a given state"""
        raise NotImplementedError

    def _get_is_done(self, new_obs, metadata=None) -> bool:
        """ Returns True if an episode is finished for the _agent. Returns False otherwise """
        raise NotImplementedError

    def predict(self, obs) -> int:
        if self.epsilon > 0 and random.random() < self.epsilon:
            action_idx = random.randint(0, self.action_space-1)
        else:
            action_idx, _ = self.model.predict(obs, deterministic=True)

        if self.max_epsilon_steps is not None:  # linearly decreasing epsilon if required
            self.epsilon = (self.final_epsilon +
                            (self.initial_epsilon - self.final_epsilon) *
                            (1 - self._steps_done / self.max_epsilon_steps))

            if self._steps_done >= self.max_epsilon_steps:
                self.max_epsilon_steps = None

        self._steps_done += 1
        return int(action_idx)

    def learn(self, old_obs, new_obs, action, metadata=None):
        if not self.learning_enabled:
            return

        reward = self._compute_reward(old_obs, new_obs, action, metadata)

        self.sum_reward += reward
        self.sum_steps += 1

        done = self._get_is_done(new_obs, metadata)
        self.model.replay_buffer.add(old_obs, new_obs, action, reward, done, [{}])
        # The manual rollout also owns the SB3 clock and target-network update.
        self.model.num_timesteps += 1
        self.reward_log.add(reward)
        self.model._on_step()
        self._train_network()
