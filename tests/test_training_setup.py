"""Mixed training jobs use only temporary checkpoints and reward logs."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import neat
import numpy as np
import pygame

import main
import train_agents
import utils
from agents.agents import NeatWolf, RandomCow
from agents.neat_checkpoint import load_best_genome, latest_checkpoint, viewer_checkpoint
from agents.neat_inference import _live_action, build_network
from agents.rewards import read_rewards
from agents.training_setup import DEFAULT_SETUP, load_setup
from benchmarks.profile_training import measure
from creatures import Cow, Wolf
from simulation.snapshot import capture
from tests.support import SimulationTest
from tests.test_agents import neat_config


class TrainingSetupTests(SimulationTest):
    def setUp(self):
        super().setUp()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        paths = patch.object(utils, "agents_folder", self.root)
        paths.start()
        self.addCleanup(paths.stop)
        self.path = self.root / "setup.json"
        self.data = json.loads(DEFAULT_SETUP.read_text())
        self.data["world"].update(size=[8, 8], steps=12, reset_on_dead_world=False)
        self.agents = self.data["agents"]
        self.wolf = self.agents["neat_wolf"]
        self.wolf["spawn"] = ["neat_cow"]
        config = (DEFAULT_SETUP.parent / self.wolf["config"]).read_text()
        (self.root / "wolf.config").write_text(config.replace("pop_size              = 100",
                                                            "pop_size              = 4"))
        self.wolf["config"] = "wolf.config"
        self.agents["neat_cow"]["checkpoint"] = "prey/neat-checkpoint-1"

    def load(self, **kwargs):
        self.path.write_text(json.dumps(self.data))
        return load_setup(self.path, **kwargs)

    def save_cow(self):
        config = neat_config()
        config.pop_size = 3
        population = neat.Population(config)
        population.best_genome = population.population[1]
        population.best_genome.fitness = 4
        population.generation = 1
        folder = self.root / "prey"
        log = train_agents.RewardLog(folder / "rewards.csv")
        train_agents.save_checkpoint(population, log, folder)

    def test_short_checkpoint_names_are_scoped_to_the_agent(self):
        name = "neat-checkpoint-1"
        (self.root / name).write_bytes(b"wrong root")
        wolves = self.root / "neat_wolf" / "2"
        wolves.mkdir(parents=True)
        (wolves / name).write_bytes(b"wrong species")
        self.agents["neat_cow"].update(checkpoint=name, resume="2")
        with self.assertRaisesRegex(FileNotFoundError, "cow checkpoint"):
            self.load(allow_fallback=False)
        with redirect_stdout(StringIO()):
            self.save_cow()
            cows = self.root / "neat_cow" / "2"
            cows.mkdir(parents=True)
            (cows / name).write_bytes((self.root / "prey" / name).read_bytes())
            scenario, _ = self.load()
        spec = scenario.opponents[0].spec
        self.assertEqual(Path(spec.checkpoint), cows / name)
        self.assertEqual(Path(spec.resume), cows)
        self.assertEqual(viewer_checkpoint(name), cows / name)
        self.assertEqual(viewer_checkpoint("2/" + name), cows / name)
        self.assertEqual(viewer_checkpoint("latest"), cows / name)

    def test_configured_wolf_and_frozen_prey_survive_serialization_and_resets(self):
        with redirect_stdout(StringIO()):
            self.save_cow()
            scenario, _ = self.load()
        # The worker does not need the coordinator's checkpoint filesystem.
        scenario = pickle.loads(pickle.dumps(scenario))
        population = train_agents.new_population(spec=scenario.trainee)
        genome = population.population[1]
        model = build_network(genome, population.config)
        self.assertTrue(model.recurrent)
        self.assertEqual((model.n_inputs, model.n_outputs), (210, 26))
        policy = NeatWolf(model, frame_stack=scenario.trainee.frame_stack)
        world = scenario.run(23, policy)
        self.assertGreater(policy.sum_steps, 0)
        prey = world.stack_groups[1][1]
        self.assertFalse(prey.learning_enabled)
        self.assertEqual((prey.sum_steps, prey.sum_reward), (0, 0))
        self.assertEqual(list(read_rewards(self.root / "prey" / "rewards.csv")), [])
        world.reset()
        self.assertEqual([type(c) for c in world.creatures], [Wolf] + [Cow] * 4)
        self.assertTrue(all(c._agent is prey for c in world.creatures[1:]))
        self.assertEqual(world.creatures[0].observation.shape, (210,))
        world.remove_creature(world.creatures[-1])
        world.monitor()
        self.assertEqual(len(world.creatures), 5)
        self.assertIs(world.creatures[-1]._agent, prey)

    def test_setup_viewer_renders_both_winners_without_training_or_file_changes(self):
        self.wolf["checkpoint"] = "neat_wolf"
        with redirect_stdout(StringIO()):
            self.save_cow()
            scenario, _ = self.load()
            train_agents.train_neat(scenario=scenario, generations=1, worlds_per_generation=1,
                                    world_seed=123, executor=SerialExecutor())
        checkpoint = latest_checkpoint(self.root / "neat_wolf")
        genome, config = load_best_genome(checkpoint, species=Wolf, frame_stack=5)
        expected = scenario.run(42, NeatWolf(build_network(genome, config), frame_stack=5))

        def files():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        before = files()
        screen = pygame.Surface((320, 320))
        with (patch.object(sys, "argv", ["main.py", "--setup", str(self.path), "--seed", "42"]),
              patch.object(main.graphics, "get_screen", return_value=screen),
              patch.object(main, "run") as run, patch("main.pygame.quit"), redirect_stdout(StringIO())):
            main.main()
        world = run.call_args.args[0]
        self.assertEqual(world.map_size, (8, 8))
        self.assertFalse(world.reset_on_dead_world)
        self.assertEqual(world.total_steps, 0)
        self.assertEqual([type(c) for c in world.creatures], [Wolf] + [Cow] * 4)
        self.assertTrue(world.creatures[0]._controller.model.recurrent)
        self.assertEqual(world.creatures[0].observation.shape, (210,))
        world.draw()
        self.assertTrue(any(pygame.image.tostring(screen, "RGB")))
        world.multiple_steps(scenario.rollout.steps)
        self.assertEqual(capture(world), capture(expected))
        world.reset()
        world.multiple_steps(5)
        for _, policy, _ in world.stack_groups:
            self.assertFalse(policy.learning_enabled)
            self.assertEqual((policy.sum_steps, policy.sum_reward), (0, 0))
        self.assertTrue(all(not c._controller.learning_enabled for c in world.creatures))
        self.assertEqual(files(), before)

    def test_setup_viewer_requires_both_checkpoints_before_opening_a_window(self):
        with (patch.object(main.graphics, "get_screen") as screen, redirect_stdout(StringIO())):
            self.load()
            with self.assertRaisesRegex(FileNotFoundError, "cow checkpoint"):
                main.setup_world(self.path)
            self.save_cow()
            with self.assertRaisesRegex(FileNotFoundError, "wolf checkpoint"):
                main.setup_world(self.path)
            screen.assert_not_called()

    def test_each_wolf_has_private_frames_and_private_recurrent_state(self):
        self.wolf.update(stacks=2, spawn=[])
        scenario, _ = self.load()
        pop = train_agents.new_population(spec=scenario.trainee)
        policy = NeatWolf(build_network(pop.population[1], pop.config), frame_stack=5)
        scenario = replace(scenario, rollout=replace(scenario.rollout, steps=0))
        world = scenario.run(8, policy)
        first, second = world.creatures
        self.assertIsNot(first._controller.model, second._controller.model)
        self.assertIsNot(first._observation_buffer, second._observation_buffer)
        first._controller.predict(first.observation)
        self.assertTrue(np.any(first._controller.model.previous))
        self.assertFalse(np.any(second._controller.model.previous))
        with patch.object(first._controller, "predict", return_value=9):
            with patch.object(Wolf, "CHANCE_OF_BIRTH", 1.0):
                first.new_day()
            first.make_actions()
            first.make_actions()
        self.assertEqual((policy.sum_steps, policy.sum_reward), (2, 0.05))
        self.assertEqual(np.count_nonzero(first.observation.reshape(5, 42)[:, 0]), 3)
        self.assertEqual(np.count_nonzero(second.observation.reshape(5, 42)[:, 0]), 1)
        world.reset()
        self.assertFalse(np.any(world.creatures[0]._controller.model.previous))

    def test_missing_checkpoint_fallback_is_explicit_and_random_cows_replay(self):
        with redirect_stdout(StringIO()) as output:
            scenario, _ = self.load()
        self.assertIn("Using random_cow", output.getvalue())
        pop = train_agents.new_population(spec=scenario.trainee)
        g = pop.population[1]
        world = scenario.run(70, NeatWolf(build_network(g, pop.config), frame_stack=5))
        self.assertIsInstance(world.stack_groups[1][1], RandomCow)
        self.assertIs(world.stack_groups[1][1].rng, world.rng)
        def run(seeds, optimized):
            return train_agents.evaluate_worlds(g, pop.config, seeds, scenario=scenario,
                                                optimized=optimized, collect_rewards=True)
        fitness, rewards = run((70,), False)
        self.assertTrue(rewards)
        self.assertEqual(run((70, 70), True), (fitness, rewards * 2))
        del self.agents["neat_cow"]["on_missing_checkpoint"]
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_profiler_counts_frozen_opponents_without_disabling_fusion(self):
        with redirect_stdout(StringIO()):
            self.save_cow()
            scenario, _ = self.load()
        pop = train_agents.new_population(spec=scenario.trainee)
        genome = pop.population[1]
        score, rewards = train_agents.evaluate_worlds(genome, pop.config, (42,), scenario=scenario,
                                                      collect_rewards=True)
        with patch("agents.neat_inference._live_action", wraps=_live_action) as fused:
            report = measure(genome, pop.config, scenario.rollout.steps, (42,), scenario=scenario)
        self.assertEqual(report["fitness"], score)
        self.assertEqual(report["counts"]["actions"], len(rewards))
        self.assertGreater(report["counts"]["opponent_actions"], 0)
        self.assertEqual(report["counts"]["opponent_actions"], fused.call_count)
        self.assertIn("opponent_live_inference", report["seconds"])

    def test_setup_profiler_preserves_wolf_and_random_opponent_behavior(self):
        self.wolf["spawn"] = ["random_cow"]
        scenario, _ = self.load()
        pop = train_agents.new_population(spec=scenario.trainee)
        genome = pop.population[1]
        score, rewards = train_agents.evaluate_worlds(genome, pop.config, (42,), scenario=scenario,
                                                      collect_rewards=True)
        with patch.object(Cow, "get_current_obs", side_effect=AssertionError):
            report = measure(genome, pop.config, scenario.rollout.steps, (42,), scenario=scenario)
        self.assertEqual(report["fitness"], score)
        self.assertEqual(report["counts"]["actions"], len(rewards))
        self.assertGreater(report["counts"]["random_actions"], 0)
        self.assertEqual(report["counts"]["turns"], scenario.rollout.steps)

    def test_trainer_resumes_only_the_wolf_and_keeps_cow_logs_separate(self):
        with redirect_stdout(StringIO()):
            self.save_cow()
            scenario, _ = self.load()
            for resume in (None, "latest"):
                train_agents.train_neat(scenario=scenario, generations=1, reward_window=2,
                                        worlds_per_generation=1, resume=resume, executor=SerialExecutor())
            path = latest_checkpoint(self.root / "neat_wolf")
            self.assertEqual(path.name, "neat-checkpoint-2")
            self.assertEqual(len(list((self.root / "neat_wolf").iterdir())), 1)
            self.assertTrue(list(read_rewards(path.parent / "rewards.csv")))
            self.assertEqual(list(read_rewards(self.root / "prey" / "rewards.csv")), [])
            _, cfg = load_best_genome(path, species=Wolf, frame_stack=5)
            self.assertEqual(cfg.training_species, "wolf")
            self.assertFalse(cfg.genome_config.feed_forward)
            with self.assertRaisesRegex(ValueError, "cow network"):
                load_best_genome(path)
            with self.assertRaisesRegex(ValueError, "wolf network"):
                train_agents.start_run(self.root / "prey", None, spec=scenario.trainee)

    def test_invalid_selection_config_and_mismatched_network_fail_early(self):
        with self.assertRaisesRegex(ValueError, "trainable"):
            self.load(train="random_cow")
        self.wolf["spawn"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "roster"):
            self.load()
        self.wolf.update(spawn=[], frame_stack=4)
        scenario, _ = self.load()
        with self.assertRaisesRegex(ValueError, "168 inputs"):
            train_agents.new_population(spec=scenario.trainee)
        del self.wolf["config"]
        with self.assertRaisesRegex(ValueError, "config"):
            self.load()


class SerialExecutor:
    map = staticmethod(map)
