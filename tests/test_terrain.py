import numpy as np

from tests.support import SimulationTest, empty_world

from base_creatures import get_movement_difficulty_walk_swim
from vegetation import Grass


class TerrainTests(SimulationTest):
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
