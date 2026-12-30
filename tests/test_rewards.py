"""Training artifacts remain isolated from real models and user runs."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import neat

import train_agents
import utils
from agents.rewards import RewardLog, read_rewards
from plot_rewards import plot_rewards
from tests.test_agents import neat_config


class RewardTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        override = patch.object(utils, "agents_folder", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.addCleanup(random.setstate, random.getstate())

    def test_exact_windows_across_batches_and_restart(self):
        path = self.root / "rewards.csv"
        log = RewardLog(path)
        log.extend([1] * 999)
        self.assertEqual(list(read_rewards(path)), [])
        log.add(-1)
        log.extend([-1] * 1003)
        restored = RewardLog(path, state=log.state())
        restored.extend([1] * 997)
        self.assertEqual(list(read_rewards(path)), [(1000, 0.998), (2000, -1), (3000, 0.994)])
        self.assertEqual(path.read_text().count("steps,average_reward"), 1)
        with self.assertRaises(ValueError):
            RewardLog(path, window=0)

    def test_dqn_csv_ahead_of_checkpoint_keeps_increasing(self):
        path = self.root / "rewards.csv"
        log = RewardLog(path, 2)
        log.add(1)
        saved = log.state()
        log.extend([1, 2, 2])
        restored = RewardLog(path, 2, state=saved)
        restored.extend([3, 3])
        self.assertEqual(list(read_rewards(path)), [(2, 1), (4, 2), (6, 3)])

    def test_plot_directory_and_skip_incomplete_runs(self):
        log = RewardLog(self.root / "first_rewards.csv", 2)
        RewardLog(self.root / "second_rewards.csv", 2)
        output = self.root / "figures" / "progress.png"
        with redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "No complete"):
                plot_rewards([self.root], output)
            log.extend([1, 3, 5, 7])
            plot_rewards([self.root], output)
        self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_legacy_checkpoint_starts_new_log_under_agent_folder(self):
        config = neat_config()
        config.pop_size = 4
        population = neat.Population(config)
        path = self.root / "neat-checkpoint-10"
        with redirect_stdout(StringIO()):
            neat.Checkpointer(1, filename_prefix=str(self.root / "neat-checkpoint-")).save_checkpoint(
                config, population.population, population.species, 10)
            restored, log = train_agents.start_run(path, None)
        self.assertEqual(restored.generation, 10)
        self.assertEqual(log.path.parent.parent, self.root / "neat_cow")
        self.assertEqual(log.steps, 0)
        self.assertEqual(log.window, 1000)
        self.assertTrue(path.is_file())

    def test_neat_checkpoint_resumes_exact_window_and_branches_older_runs(self):
        config = neat_config()
        config.pop_size = 4
        config.species_set_config.compatibility_threshold = 100.0
        population = neat.Population(config)

        # Real evolution and serialization with cheap, deterministic worker results.
        schedules = []

        def results(evaluate, genomes):
            schedules.append(evaluate.keywords["seeds"])
            for i, genome in enumerate(genomes):
                yield 2 * i, [i, i]

        with (patch.object(train_agents, "new_population", return_value=population),
              patch("train_agents.multiprocessing.Pool") as pool,
              redirect_stdout(StringIO())):
            pool.return_value.__enter__.return_value.imap.side_effect = results
            train_agents.train_neat_cow(generations=1, reward_window=5, worlds_per_generation=2)
            root = self.root / "neat_cow"
            first = train_agents.latest_checkpoint(root)
            self.assertEqual(first.name, "neat-checkpoint-1")
            path = first.parent / "rewards.csv"
            self.assertTrue((first.parent / "winner-feedforward.pickle").exists())
            self.assertEqual(list(read_rewards(path)), [(5, 0.8)])
            rng = random.getstate()
            random.random()
            restored, log = train_agents.start_run(first, None)
            self.assertEqual(random.getstate(), rng)
            self.assertEqual(restored.generation, 1)
            self.assertIsInstance(restored.config.world_seed, int)
            self.assertEqual(restored.best_genome.fitness, 6)
            self.assertEqual(log.state(), dict(steps=8, window=5, count=3, total=8))
            train_agents.train_neat_cow(resume="latest", generations=2, checkpoint_interval=1)
            self.assertEqual(schedules, [train_agents.generation_seeds(restored.config.world_seed, i, 2)
                                         for i in range(3)])
            self.assertTrue((first.parent / "neat-checkpoint-2").exists())
            self.assertTrue((first.parent / "neat-checkpoint-3").exists())
            rows = list(read_rewards(path))
            self.assertEqual(rows[:2], [(5, 0.8), (10, 1.6)])
            self.assertEqual([x for x, _ in rows], [5, 10, 15, 20])
            _, branch = train_agents.start_run(first, None)
            self.assertNotEqual(branch.path.parent, first.parent)
            self.assertEqual(list(read_rewards(branch.path)), rows[:1])
            self.assertEqual(list(read_rewards(path)), rows)
