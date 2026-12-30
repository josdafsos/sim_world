import numpy as np
from unittest.mock import patch

from tests.support import SimulationTest, empty_world

from base_creatures import get_movement_difficulty_walk_swim
from benchmarks.maps import encode, tiles
from simulation.grid import _build_uncached_grid
from simulation.world import World
from vegetation import Grass


class TerrainTests(SimulationTest):
    def test_erosion_partition_preserves_thresholds_and_row_major_order(self):
        from simulation.jit_water import erosion_targets

        edge = 1e-7 / 3e-4
        values = np.array([0.0, -0.5, 0.75, edge, -edge, np.nextafter(edge, 1.), -0.8])
        for flow in (np.zeros(7), np.ones(7), np.array([0., 1e-8, 0., 1., 0., 1., 0.])):
            change = values.copy()
            sand, rock = erosion_targets(change, flow)
            scaled = values * 3e-4
            active = np.abs(scaled) > 1e-7
            np.testing.assert_array_equal(sand, np.flatnonzero(active & (flow < 1e-8)))
            np.testing.assert_array_equal(rock, np.flatnonzero(active & (flow >= 1e-8)))
            np.testing.assert_array_equal(change[sand], -scaled[sand] * 0.01)
            np.testing.assert_array_equal(change[rock], -np.abs(scaled[rock]))

    def test_cached_neighborhoods_match_fresh_generation_and_share_no_tiles(self):
        for size in ((1, 1), (1, 2), (3, 5), (25, 25)):
            for method in ("random", "consistent_random"):
                with self.subTest(size=size, method=method):
                    with patch("simulation.world.build_grid", _build_uncached_grid):
                        reference = World(size, generation_method=method, seed=19)
                    other = World(size, generation_method=method, seed=42)
                    actual = World(size, generation_method=method, seed=19)
                    self.assertEqual(encode(tiles(actual)), encode(tiles(reference)))
                    self.assertEqual(actual.rng.getstate(), reference.rng.getstate())
                    np.testing.assert_equal(actual.numpy_rng.get_state(), reference.numpy_rng.get_state())
                    self.assertTrue(set(other.flat_tiles).isdisjoint(actual.flat_tiles))
                    for a, b in zip(actual.flat_tiles, reference.flat_tiles):
                        self.assertEqual([t.in_map_position for t in a.get_surrounding_tile(2)],
                                         [t.in_map_position for t in b.get_surrounding_tile(2)])
                        self.assertTrue(all(t.world is actual for t in a.get_surrounding_tile(2)))

    def check_wrapping(self, size):
        world = empty_world(size)
        corner = world.get_tile_by_index((0, 0))
        opposite = world.get_tile_by_index((0, 0), (-1, -1))
        self.assertEqual(opposite.in_map_position, (size[0] - 1, size[1] - 1))
        self.assertIn(corner, opposite.get_surrounding_tile("1"))
        self.assertIs(world.get_tile_by_index(size), corner)
        world.step()
        self.assertEqual(world.moisture_level_mat.shape, size)

    def test_square_map_wraps(self):
        self.check_wrapping((7, 7))

    def test_wide_map_wraps(self):
        self.check_wrapping((15, 12))

    def test_tall_map_wraps(self):
        self.check_wrapping((12, 15))

    def test_water_flows_across_edges_and_conserves_mass_without_sinks(self):
        world = empty_world()
        world.absorbtion_coeff_mat.fill(0)
        world.height_mat.fill(0)
        world.height_mat[0, 0] = 1
        world.moisture_level_mat[0, 0] = 0.5
        world.step_water_mat()
        water = world.moisture_level_mat
        self.assertAlmostEqual(water.sum(), 0.5)
        self.assertGreater(water[-1, 0], 0)
        self.assertGreater(water[0, -1], 0)
        self.assertAlmostEqual(water[-1, 0], water[1, 0])
        self.assertAlmostEqual(water[0, -1], water[0, 1])

    def test_compiled_flow_and_erosion_match_numpy_exactly(self):
        rng = np.random.default_rng(42)
        for size in ((1, 1), (1, 2), (2, 5), (8, 3), (25, 25)):
            with self.subTest(size=size):
                expected = World(size, seed=7, jit=False)
                actual = World(size, seed=7)
                self.assertIsNone(expected.water_flow)
                self.assertIsNotNone(actual.water_flow)
                for field in ("moisture_level_mat", "water_relative_height", "water_source_mat"):
                    values = rng.random(size) * (1 if field == "moisture_level_mat" else 0.05)
                    for world in (expected, actual):
                        getattr(world, field)[:] = values
                moisture, depth = actual.moisture_level_mat, actual.water_relative_height
                for _ in range(10):
                    expected.step_water_mat()
                    actual.step_water_mat()
                    np.testing.assert_array_equal(moisture, expected.moisture_level_mat)
                    np.testing.assert_array_equal(depth, expected.water_relative_height)
                    np.testing.assert_array_equal(actual.height_mat, expected.height_mat)
                    np.testing.assert_array_equal(actual.absorbtion_coeff_mat, expected.absorbtion_coeff_mat)
                self.assertIs(moisture, actual.moisture_level_mat)
                self.assertIs(depth, actual.water_relative_height)
                self.assertEqual(encode(tiles(actual)), encode(tiles(expected)))

    def test_flooding_a_destination_increases_movement_cost(self):
        world = empty_world()
        start = world.get_tile_by_index((3, 3))
        destination = world.get_tile_by_index((3, 4))
        dry = get_movement_difficulty_walk_swim(start, destination)
        world.update_water_source(destination.in_map_position, 1.0)
        world.step_water_mat()
        self.assertGreater(world.water_relative_height[destination.in_map_position], 0)
        wet = get_movement_difficulty_walk_swim(start, destination)
        self.assertGreater(wet, dry)

    def test_recalculating_unchanged_soil_preserves_nutrition(self):
        tile = empty_world().get_tile_by_index((3, 3))
        original = tile.nutrition
        tile.change_height_and_content(0)
        self.assertAlmostEqual(tile.nutrition, original)

    def test_repeated_erosion_keeps_soil_and_nutrition_bounded(self):
        tile = empty_world().get_tile_by_index((3, 3))
        for _ in range(100):
            tile.change_height_and_content(-0.02, "rock")
            self.assertAlmostEqual(sum(tile.content_dict.values()), 1)
            self.assertGreaterEqual(min(tile.content_dict.values()), 0)
            self.assertLessEqual(tile.nutrition, 1)

    def test_grass_samples_the_whole_wrapped_moisture_neighborhood(self):
        world = empty_world()
        tile = world.get_tile_by_index((0, 0))
        Grass(tile)
        grass = tile.vegetation_dict[Grass.TYPE]
        # Both opposite corners of the search area count, the next tile does not.
        radius = grass.MOISTURE_SEARCH_RADIUS
        for pos in [(radius, radius), (-radius, -radius), (radius + 1, 0)]:
            world.update_water_source(pos, 0.2)
        world.step_water_mat()
        grass.prepare_step_vegetation()
        water = world.moisture_level_mat
        self.assertAlmostEqual(grass.moisture_buffer_value,
                               water[radius, radius] + water[-radius, -radius])
