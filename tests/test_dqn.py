from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.support import SimulationTest, empty_world

import numpy as np
import torch
from stable_baselines3 import DQN

import utils
from agents.agents import DQNCow, DQNMemoryWolf, DQNWolf
from agents.base_agents import EmptyEnvironment
from agents.rewards import read_rewards
from agents.training_setup import DEFAULT_SETUP, load_setup
from train_agents import train_dqn
from creature_actions import EatAround, Move
from creatures import Cow, Wolf


def weights(network):
    return torch.nn.utils.parameters_to_vector(network.parameters()).detach().clone()


class DQNTests(SimulationTest):
    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(123)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        # Never load the user's agents or write training logs or checkpoints.
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        paths = patch.object(utils, "agents_folder", folder.name)
        paths.start()
        self.addCleanup(paths.stop)

    def make_agent(self, agent_type=DQNCow, **kwargs):
        # Real SB3 replay buffer, policy, target network and optimizer, with a
        # small CPU-only buffer and a short interval for observing target updates.
        small_dqn = partial(DQN, device="cpu", buffer_size=128,
                            learning_starts=0, target_update_interval=2)
        with patch("agents.base_agents.DQN", small_dqn):
            return agent_type(**kwargs)

    def feed_transitions(self, agent):
        old = np.zeros(agent.observation_space, dtype=np.float32)
        new = old.copy()
        old[4], new[4], new[5] = 0.5, 0.6, 1
        for _ in range(agent.batch_size + 4):
            agent.learn(old, new, np.array([0]), {"species_cnt_change": 1, "species_cnt": 6})

    def test_policy_adapter_matches_gymnasium_contract(self):
        env = EmptyEnvironment((42,), 18)
        initial, info = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(initial))
        self.assertEqual(info, {})
        obs, reward, terminated, truncated, info = env.step(0)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual((reward, terminated, truncated, info), (0.0, True, False, {}))

    def test_disabled_learning_keeps_replay_and_weights_unchanged(self):
        agent = self.make_agent(learning_enabled=False)
        before = weights(agent.model.q_net)
        self.feed_transitions(agent)
        self.assertEqual(agent.model.replay_buffer.size(), 0)
        self.assertTrue(torch.equal(before, weights(agent.model.q_net)))
        self.assertFalse(list(Path(utils.agents_folder).rglob("*.csv")))

    def test_checkpoints_preserve_partial_reward_windows(self):
        agent = self.make_agent(agent_version="trial", reward_window=3)
        obs = np.zeros(agent.observation_space, dtype=np.float32)
        for value in (1, -2, 4, 3):
            agent.learn(obs, obs, np.array([0]), {"species_cnt_change": value, "species_cnt": 6})
        path = Path(utils.agents_folder) / "dqn_cow" / "trial_rewards.csv"
        self.assertEqual(list(read_rewards(path)), [(3, 1)])
        agent._save_model()
        restored = DQNCow(agent_version="trial", reward_window=3)
        for value in (0, -6):
            restored.learn(obs, obs, np.array([0]), {"species_cnt_change": value, "species_cnt": 6})
        self.assertEqual(list(read_rewards(path)), [(3, 1), (6, -1)])

    def test_wolf_variants_log_per_model(self):
        for species in (DQNWolf, DQNMemoryWolf):
            agent = self.make_agent(species, agent_version="test", reward_window=1)
            obs = np.zeros(agent.observation_space, dtype=np.float32)
            agent.learn(obs, obs, np.array([0]), {"species_cnt_change": 2, "species_cnt": 6})
            path = Path(utils.agents_folder) / species.AGENT_NAME / "test_rewards.csv"
            self.assertEqual(list(read_rewards(path)), [(1, 2)])

    def test_json_dqn_training_and_frozen_opponent(self):
        setup = json.loads(DEFAULT_SETUP.read_text())
        setup["world"].update(steps=8, size=[7, 7])
        setup["train"] = "dqn_cow"
        setup["agents"]["dqn_cow"].update(stacks=1, spawn=["random_wolf"])
        path = Path(utils.agents_folder) / "setup.json"
        path.write_text(json.dumps(setup))
        scenario, _ = load_setup(path)
        small = partial(DQN, device="cpu", buffer_size=128)
        with patch("agents.base_agents.DQN", small), patch("builtins.print"):
            learner = train_dqn(scenario, generations=1, worlds_per_generation=1, world_seed=8)
        self.assertGreater(learner.model.num_timesteps, 0)
        self.assertTrue(Path(learner.model_path + ".zip").is_file())
        setup["agents"]["neat_wolf"]["spawn"] = ["dqn_cow"]
        path.write_text(json.dumps(setup))
        opponent = load_setup(path, train="neat_wolf")[0].opponents[0]
        frozen = opponent.policy(empty_world())
        self.assertFalse(frozen.learning_enabled)
        self.assertEqual(frozen.epsilon, 0)
        self.assertIsNone(frozen.reward_log)
        self.assertTrue(torch.equal(weights(frozen.model.q_net), weights(learner.model.q_net)))

    def test_death_is_recorded_as_a_negative_terminal_transition(self):
        agent = self.make_agent()
        old = np.zeros(agent.observation_space, dtype=np.float32)
        old[4] = 0.1
        new = np.zeros_like(old)
        new[5] = -1
        agent.learn(old, new, np.array([0]), {"species_cnt_change": -1, "species_cnt": 0})
        replay = agent.model.replay_buffer
        self.assertEqual(replay.size(), 1)
        self.assertTrue(replay.dones[0, 0])
        self.assertLess(replay.rewards[0, 0], 0)

    def test_merge_ends_the_source_trajectory_without_a_death_penalty(self):
        agent = self.make_agent()
        world = empty_world()
        source, target = Cow(agent), Cow(agent)
        world.add_creature(source, (3, 3))
        world.add_creature(target, (3, 4))
        move = next(i for i, (action, option) in enumerate(source._action_mapping_tuple)
                    if isinstance(action, Move) and action.TILE_POS_ACTION_MAPPING[option] == (0, 1))
        with patch.object(agent, "predict", return_value=move):
            source.make_actions()
        replay = agent.model.replay_buffer
        self.assertEqual(world.creatures, [target])
        self.assertTrue(replay.dones[0, 0])
        self.assertEqual(replay.rewards[0, 0], 0)
        self.assertFalse(source.tile.has_meat())

    def test_loading_a_legacy_checkpoint_recovers_training(self):
        agent = self.make_agent()
        agent.model._n_updates = -100
        agent.model.gradient_steps = -1
        agent._save_model()
        restored = DQNCow()
        before = weights(restored.model.q_net)
        self.assertTrue(torch.equal(before, weights(agent.model.q_net)))
        self.feed_transitions(restored)
        self.assertGreater(restored.model._n_updates, 0)
        self.assertFalse(torch.equal(before, weights(restored.model.q_net)))

    def test_one_explicit_gradient_step_updates_weights(self):
        agent = self.make_agent()
        agent.gradient_steps = 1
        before = weights(agent.model.q_net)
        self.feed_transitions(agent)
        self.assertGreater(agent.model.replay_buffer.size(), agent.batch_size)
        self.assertFalse(torch.equal(before, weights(agent.model.q_net)))

    def test_default_cow_training_updates_weights(self):
        agent = self.make_agent()
        before = weights(agent.model.q_net)
        self.feed_transitions(agent)
        self.assertEqual(agent.model.num_timesteps, agent.batch_size + 4)
        self.assertGreater(agent.model._n_updates, 0)
        self.assertFalse(torch.equal(before, weights(agent.model.q_net)),
                         "The default DQN completed warmup without changing any weights")

    def test_training_also_refreshes_the_target_network(self):
        agent = self.make_agent()
        agent.gradient_steps = 1  # isolate synchronization from the default-step bug
        before = weights(agent.model.q_net_target)
        self.feed_transitions(agent)
        self.assertFalse(torch.equal(before, weights(agent.model.q_net_target)),
                         "The target stayed frozen across multiple update intervals")

    def wolf(self, agent_type):
        agent = self.make_agent(agent_type)
        wolf = Wolf(agent, texture=(255, 255, 255))
        world = empty_world()
        world.add_creature(wolf, (3, 3))
        return wolf, agent

    def test_memory_wolf_declares_the_shape_it_observes(self):
        wolf, agent = self.wolf(DQNMemoryWolf)
        self.assertEqual(agent.observation_space, wolf.observation.shape)

    def test_turn_refresh_preserves_one_memory_frame_per_decision(self):
        wolf, agent = self.wolf(DQNMemoryWolf)
        with patch.object(agent, "predict", return_value=EatAround.ACTION_SPACE_SIZE):
            wolf.world.step()
            wolf.world.step()
        frames = wolf.observation.reshape(-1, Wolf.OBSERVATION_SPACE[0])
        self.assertEqual(np.count_nonzero(frames[:, 0]), 3)
        self.assertTrue(np.all(np.diff(frames[-3:, 2]) < 0))

    def check_wolf_transition(self, agent_type):
        wolf, agent = self.wolf(agent_type)
        with patch.object(agent, "predict", return_value=EatAround.ACTION_SPACE_SIZE):  # sleep
            wolf.world.step()
        replay = agent.model.replay_buffer
        self.assertEqual(replay.size(), 1)
        self.assertFalse(replay.dones[0, 0], "Sleeping is not terminal")
        self.assertEqual(replay.rewards[0, 0], 0)
        np.testing.assert_allclose(replay.next_observations[0, 0], wolf.observation)

    def test_wolf_accepts_a_live_transition(self):
        self.check_wolf_transition(DQNWolf)

    def test_memory_wolf_accepts_a_live_transition(self):
        self.check_wolf_transition(DQNMemoryWolf)
