import gzip
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import neat
import numpy as np

import main
import utils
from agents.neat_checkpoint import load_best_cow, viewer_checkpoint
from benchmarks.profile_training import measure as profile_genome
from benchmarks.reproduction import Forager, measure
from creatures import Cow
from simulation.rollout import Rollout
from tests.support import SimulationTest
from tests.test_agents import neat_config


class NeatViewerTests(SimulationTest):
    def setUp(self):
        super().setUp()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name) / "agents"
        paths = patch.object(utils, "agents_folder", root)
        paths.start()
        self.addCleanup(paths.stop)
        self.path = root / "neat_cow" / "run" / "neat-checkpoint-2"
        self.path.parent.mkdir(parents=True)
        self.config = neat_config()
        self.config.pop_size = 3
        self.pop = neat.Population(self.config)
        self.winner = self.pop.population.pop(1)
        self.winner.fitness = 10

    def save(self):
        with gzip.open(self.path, "wb") as file:
            pickle.dump((2, self.config, self.pop.population, self.pop.species,
                         random.getstate()), file)

    def test_viewer_uses_saved_best_without_learning(self):
        self.config.training_state = {"best": self.winner}
        self.save()
        self.assertEqual(viewer_checkpoint(), self.path)
        self.assertEqual(viewer_checkpoint(self.path.parent), self.path)
        with (patch.object(sys, "argv", ["main.py", "--agent", "neat", "--checkpoint", str(self.path)]),
              patch.object(main.graphics, "get_screen", return_value=None),
              patch.object(main, "run") as run, patch("main.pygame.quit"), patch("builtins.print")):
            main.main()
        world = run.call_args.args[0]
        agent = world.creatures_to_respawn[0][1]
        expected = neat.nn.FeedForwardNetwork.create(self.winner, self.config)
        obs = np.arange(42) / 42
        self.assertEqual(agent.model.activate(obs), expected.activate(obs))
        world.multiple_steps(5)
        self.assertFalse(agent.learning_enabled)
        self.assertEqual(agent.sum_steps, 0)

    def test_legacy_history_survives_reproduction_and_loading_preserves_rng(self):
        stats = neat.StatisticsReporter()
        stats.most_fit_genomes.append(self.winner)
        self.pop.add_reporter(stats)
        self.pop.population[2].fitness = 3
        self.save()
        random.random()
        state = random.getstate()
        _, best = load_best_cow(self.path)
        self.assertEqual((best.key, best.fitness), (1, 10))
        self.assertEqual(random.getstate(), state)

    def test_ignore_unscored_offspring_and_reject_empty_history(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "No evaluated genomes"):
            load_best_cow(self.path)
        self.pop.population[3].fitness = -4
        self.save()
        _, best = load_best_cow(self.path)
        self.assertEqual(best.key, 3)

    def test_diagnostic_separates_births_from_spawns_and_splits(self):
        baseline = measure(303, Forager(False))
        split = measure(303, Forager(True))
        self.assertEqual((baseline.spawned, baseline.births, baseline.splits), (10, 10, 0))
        self.assertGreater(split.splits, 0)
        self.assertGreater(split.fitness, 10)
        self.assertEqual(split.fitness, split.credited_births - split.deaths - split.stack_deaths)

    def test_birth_at_rollout_boundary_is_only_credited_on_the_next_turn(self):
        # Spawn on the first update, take four turns, then give birth.
        with patch.object(Cow, "CHANCE_OF_BIRTH", 1.0):
            for steps, credited in [(5, 0), (6, 1)]:
                job = Rollout(303, steps=steps, population=1, reset_on_dead_world=False)
                with patch("benchmarks.reproduction.training_rollout", return_value=job):
                    result = measure(job.seed, Forager(False))
                self.assertEqual((result.births, result.credited_births), (1, credited))
                self.assertEqual(result.fitness, credited)

    def test_training_profile_separates_nested_phases_and_preserves_results(self):
        first = profile_genome(self.winner, self.config, 100, (42, 43))
        second = profile_genome(self.winner, self.config, 100, (42, 43), optimized=False)
        for key in ("counts", "fitness", "rewards_sha256", "final_sha256"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(len(first["final_sha256"]), 2)
        counts = first["counts"]
        self.assertEqual(counts["worlds"], 2)
        # Each world starts with an empty day, then 99 turns include 24 nights.
        self.assertEqual((counts["days"], counts["turns"]), (50, 198))
        self.assertGreater(counts["actions"], 0)
        self.assertAlmostEqual(sum(first["seconds"].values()), first["total"])
        for key in ("growth", "water", "spread", "actions", "observations", "policy", "rewards"):
            self.assertGreater(first["seconds"][key], 0)
