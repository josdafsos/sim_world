"""Seeded workers must replay Python's scalar and interleaved integer draws."""

import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np

from simulation.random_stream import WorldRandom, bind_action, bind_random


class WorldRandomTests(unittest.TestCase):
    @unittest.skipIf(bind_action is None, "optional action sampler unavailable")
    def test_bound_action_sampler_shares_state_and_owns_its_generator(self):
        rng, expected = WorldRandom(18), random.Random(18)
        draw = rng.draw_action
        for size in (1, 2, 8, 18, 26, 2**31 - 1):
            self.assertEqual(draw(size), expected.randrange(size))
            self.assertEqual(rng.random(), expected.random())
        self.assertEqual(rng.getstate(), expected.getstate())
        with self.assertRaises(ValueError):
            draw(0)
        with self.assertRaises(TypeError):
            bind_action(random.random)
        del rng
        self.assertEqual(draw(18), expected.randrange(18))

    def test_action_draws_match_python_when_interleaved_with_world_draws(self):
        rng, reference = WorldRandom(73), random.Random(73)
        for size in (1, 2, 8, 18, 26, 256, 2**31 - 1, 2**31, 2**70):
            for _ in range(100):
                self.assertEqual(rng.randint(0, size - 1), reference.randrange(size))
                self.assertEqual(rng.random(), reference.random())
                self.assertEqual(rng.randint(1, 7), reference.randint(1, 7))
            self.assertEqual(rng.getstate(), reference.getstate())
        with patch("simulation.random_stream.population_draw", None):
            self.assertEqual(rng.randint(0, 25), reference.randint(0, 25))
        with self.assertRaises(ValueError):
            rng.randint(0, -1)
        self.assertEqual(rng.getstate(), reference.getstate())

    def test_population_draws_match_rejection_sampling_and_fallback_ranges(self):
        rng, reference = WorldRandom(918), random.Random(918)
        for limit in (1, 2, 3, 4, 8, 10, 128, 255, 2**31 - 1, 2**31, 2**70):
            for _ in range(100):
                self.assertEqual(rng.randint(1, limit), reference.randint(1, limit))
            self.assertEqual(rng.getstate(), reference.getstate())
        with self.assertRaises(ValueError):
            rng.randint(1, 0)
        self.assertEqual(rng.getstate(), reference.getstate())

    def test_interleaved_draws_and_reseeding_match_python(self):
        rng, reference = WorldRandom(17), random.Random(17)
        for seed in (17, -129, 2**80 + 7, "generation 3"):
            rng.seed(seed)
            reference.seed(seed)
            for _ in range(100):
                self.assertEqual(rng.random(), reference.random())
                for bits in (0, 1, 17, 32, 33, 64, 129):
                    self.assertEqual(rng.getrandbits(bits), reference.getrandbits(bits))
                self.assertEqual(rng.randint(1, 3), reference.randint(1, 3))
                self.assertEqual(rng.choice(range(25)), reference.choice(range(25)))
            self.assertEqual(rng.getstate(), reference.getstate())

    def test_state_transfers_both_ways_and_survives_pickle(self):
        source = random.Random(42)
        source.gauss(0, 1)
        rng = WorldRandom(1)
        rng.setstate(source.getstate())
        self.assertEqual(rng.random(), source.random())
        copied = pickle.loads(pickle.dumps(rng))
        restored = random.Random()
        restored.setstate(rng.getstate())
        for stream in (rng, copied, restored):
            self.assertEqual(stream.getstate(), source.getstate())
        for _ in range(8):
            expected = source.gauss(0, 1)
            for stream in (rng, copied, restored):
                self.assertEqual(stream.gauss(0, 1), expected)

    @unittest.skipIf(bind_random is None, "optional native draw buffer unavailable")
    def test_native_fill_only_touches_requested_range_and_uses_live_state(self):
        from simulation._seed_trials import fill_draws

        rng, reference = WorldRandom(789), random.Random(789)
        buffer = np.full(1026, -1.0)
        fill_draws(rng.random, buffer, 1, 1024)
        expected = [-1.] + [reference.random() for _ in range(1024)] + [-1.]
        np.testing.assert_array_equal(buffer, expected)
        for start, count in ((-1, 2), (0, -1), (1026, 1)):
            with self.assertRaises(ValueError):
                fill_draws(rng.random, buffer, start, count)
        with self.assertRaises(ValueError):
            fill_draws(rng.random, np.empty(10, dtype=np.int64), 0, 1)
        self.assertEqual(rng.getstate(), reference.getstate())

        draws = iter([0.75])
        with self.assertRaises(StopIteration):
            fill_draws(draws.__next__, buffer, 0, 2)
        self.assertEqual(buffer[0], 0.75)
        self.assertEqual(buffer[1], expected[1])
