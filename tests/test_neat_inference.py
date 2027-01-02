"""Verify inference against the installed neat-python reference implementation."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import neat
import numpy as np

import train_agents
import utils
from agents.agents import NeatCow
from agents.neat_checkpoint import load_best_cow
from agents.neat_inference import CompiledNetwork, build_network, compile_network
from creature_actions import Split
from creatures import Cow
from simulation.rollout import Rollout
from tests.support import SimulationTest, empty_world
from tests.test_agents import neat_config


class NeatInferenceTests(SimulationTest):
    def test_fused_decisions_match_separate_frames_and_honor_predict_override(self):
        inputs = list(range(-1, -43, -1))
        outputs = list(range(18))
        nodes = [(i, neat.activations.identity_activation, neat.aggregations.sum_aggregation,
                  float(i == 0), 1., []) for i in outputs]  # always eat
        model = compile_network(neat.nn.FeedForwardNetwork(inputs, outputs, nodes))
        policy = NeatCow(model, learning_enabled=False)
        policy.reuse_observation_frames = True
        world = empty_world((3, 5))
        frames = []
        live = CompiledNetwork.activate_live

        def verify(network, animal, *args):
            expected = animal.get_current_obs()
            action = live(network, animal, *args)
            np.testing.assert_array_equal(network.input_frame, expected)
            self.assertEqual(action, policy.predict(expected))
            frames.append(expected)
            return action

        with patch.object(CompiledNetwork, "activate_live", verify):
            cow = Cow(policy)
            world.add_creature(cow, (0, 0))
            cow.movement_points = 3
            cow.species_cnt_change = 1
            world.step()
            # The first post-action frame precedes the counter reset.
            self.assertEqual([frame[5] for frame in frames], [1, 1, 0])
            self.assertIsNone(cow.observation)
            with patch.object(cow._controller, "predict", return_value=1) as predict:
                world.step()
            predict.assert_called_once()
            self.assertEqual(len(frames), 3)
            self.assertEqual(cow.movement_points, cow.MAX_MOVEMENT_POINTS)

    def test_frozen_single_frames_write_to_private_feedforward_inputs(self):
        config = neat_config()
        config.pop_size = 3
        config.genome_config.feed_forward = True
        genome = next(iter(neat.Population(config).population.values()))
        shared = build_network(genome, config)
        policy = NeatCow(shared, learning_enabled=False)
        policy.reuse_observation_frames = True
        policy.requires_next_observation = False
        world = empty_world()
        parent = Cow(policy)
        world.add_creature(parent, (0, 0))
        parent._update_obs(refresh=True)
        frame = parent.observation
        model = parent._controller.model
        self.assertTrue(np.shares_memory(frame, model.previous))
        self.assertIs(model.plan, shared.plan)
        expected = parent.get_current_obs()
        with patch.object(model, "_step", side_effect=AssertionError):
            self.assertEqual(parent._controller.predict(frame), policy.predict(expected))
        Split(parent).make_action(0, False)
        child = world.creatures[-1]
        self.assertFalse(np.shares_memory(frame, child.observation))
        np.testing.assert_array_equal(frame, expected)
        # If learning resumes, retain both sides of the transition.
        policy.learning_enabled = True
        with (patch.object(parent._controller, "predict", return_value=1),
              patch.object(policy, "learn") as learn):
            parent.make_actions()
        self.assertIsNot(learn.call_args.args[0], frame)

    def test_hidden_nodes_outputs_and_repeated_actions_match_reference(self):
        inputs = np.random.default_rng(42).normal(size=(50, 42))
        for recurrent in (False, True):
            config = neat_config()
            config.pop_size = 3
            config.genome_config.feed_forward = not recurrent
            config.genome_config.num_hidden = 3
            genome = next(iter(neat.Population(config).population.values()))
            for i, node in enumerate(genome.nodes.values()):
                node.activation = ("tanh", "sigmoid", "relu", "identity")[i % 4]
            model = build_network(genome, config)
            reference = build_network(genome, config, optimized=False)
            self.assertIsInstance(model, CompiledNetwork)
            self.assertEqual(model.recurrent, recurrent)
            expected = [reference.activate(obs) for obs in inputs]
            actual = [model.activate(obs) for obs in inputs]
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(np.argmax(actual, axis=1), np.argmax(expected, axis=1))
            model.reset()
            policy = NeatCow(model)
            with patch.object(model, "activate", side_effect=AssertionError):
                self.assertEqual([policy.predict(obs) for obs in inputs], np.argmax(expected, axis=1).tolist())
            model.reset()
            np.testing.assert_allclose(model.activate(inputs[0]), expected[0])
            with self.assertRaises(ValueError):
                model.activate(inputs[0, :-1])

    def test_compiled_action_ties_legacy_clamping_and_shape_errors(self):
        def network(outputs):
            nodes = [(i, neat.activations.identity_activation, neat.aggregations.sum_aggregation,
                      0., 1., [(-1, 1.)]) for i in range(outputs)]
            return compile_network(neat.nn.FeedForwardNetwork([-1], list(range(outputs)), nodes))

        model = network(3)
        self.assertEqual(model.activate_action([0.75], 3), 0)
        with self.assertRaisesRegex(ValueError, "outputs"):
            model.activate_action([1.], 2)
        with self.assertRaisesRegex(ValueError, "inputs"):
            model.activate_action([], 3)
        legacy = network(1)
        for value, expected in [(-12., 0), (-1., 0), (0., 5), (0.25, 6), (1., 9), (12., 9)]:
            self.assertEqual(legacy.activate_action([value], 10), expected)

    def test_custom_activations_and_aggregations_use_original_network(self):
        for activation, aggregation in ((lambda x: x * 2, neat.aggregations.sum_aggregation),
                                        (neat.activations.tanh_activation, neat.aggregations.max_aggregation)):
            network = neat.nn.FeedForwardNetwork([-1], [0], [(0, activation, aggregation, 0, 1, [(-1, 1)])])
            self.assertIs(compile_network(network), network)

    def test_recurrent_splits_keep_distinct_memory_and_shared_fitness(self):
        for optimized in (False, True):
            network = neat.nn.RecurrentNetwork(
                [-1], [0], [(0, neat.activations.identity_activation,
                             neat.aggregations.sum_aggregation, 0., 1., [(-1, 1.), (0, 1.)])])
            agent = NeatCow(compile_network(network) if optimized else network)
            world = empty_world()
            parent = Cow(agent)
            world.add_creature(parent, (2, 2))
            self.assertEqual(parent._controller.model.activate([1]), [1])
            Split(parent).make_action(0, False)
            child = world.creatures[1]
            self.assertEqual(child._controller.model.activate([2]), [2])
            self.assertEqual(parent._controller.model.activate([2]), [3])
            self.assertIs(parent._agent, agent)
            self.assertIs(child._agent, agent)
            self.assertEqual(Cow(agent)._controller.model.activate([0]), [0])

    def test_recurrent_checkpoint_and_caller_owned_executor(self):
        population = train_agents.new_population(recurrent=True)
        self.assertFalse(population.config.genome_config.feed_forward)
        executor = Mock()
        executor.map.side_effect = lambda evaluate, genomes: ((g.key, [g.key]) for g in genomes)
        with (TemporaryDirectory() as folder, patch.object(utils, "agents_folder", folder),
              patch.object(train_agents, "new_population", return_value=population),
              redirect_stdout(StringIO())):
            train_agents.train_neat_cow(recurrent=True, generations=1, executor=executor)
            executor.map.assert_called_once()
            executor.shutdown.assert_not_called()
            checkpoint = train_agents.latest_checkpoint(Path(folder))
            self.assertTrue((checkpoint.parent / "winner-recurrent.pickle").is_file())
            loaded, _ = load_best_cow(checkpoint)
            self.assertTrue(loaded.model.recurrent)
            self.assertFalse(loaded.learning_enabled)
            resumed, _ = train_agents.start_run(checkpoint, None)
            self.assertFalse(resumed.config.genome_config.feed_forward)

    def test_recurrent_evaluation_starts_fresh_on_each_world(self):
        config = neat_config()
        config.pop_size = 3
        config.genome_config.feed_forward = False
        genome = next(iter(neat.Population(config).population.values()))
        with patch.object(train_agents, "training_rollout", lambda seed: Rollout(seed, steps=150)):
            score, rewards = train_agents.evaluate_worlds(
                genome, config, (124,), optimized=False, collect_rewards=True)
            self.assertTrue(rewards)
            self.assertEqual(train_agents.evaluate_worlds(
                genome, config, (124, 124), collect_rewards=True), (score, rewards * 2))
