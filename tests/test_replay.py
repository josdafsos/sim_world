"""Replaying the same simulation should be independent of viewers."""

from tests.support import SimulationTest, empty_world, seed_world

import pygame

from vegetation import Grass


def grass_history(draw=False):
    seed_world(42)
    screen = pygame.Surface((300, 300)) if draw else None
    world = empty_world(screen=screen)
    tile = world.get_tile_by_index((3, 3))
    Grass(tile)
    grass = tile.vegetation_dict[Grass.TYPE]
    grass.size = 0.5
    world.update_water_source(tile.in_map_position, 0.1)

    history = []
    for _ in range(4):
        world.step()
        if draw:
            world.draw()
        history.append(grass.size)
    return history


class ReplayTests(SimulationTest):
    def test_seeded_headless_runs_repeat(self):
        first = grass_history()
        self.assertGreater(len(set(first)), 1)
        self.assertEqual(first, grass_history())

    def test_rendering_does_not_change_subsequent_growth(self):
        self.assertEqual(grass_history(), grass_history(draw=True))
