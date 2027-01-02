"""Invariants at simulation, policy, worker and viewer boundaries."""

import json
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame

from agents.agents import RandomCow
from benchmarks.maps import read_map
from benchmarks.simulation import scenario, state_digest
from benchmarks.work import count_work
from creatures import Cow, Wolf
from simulation.rollout import Rollout
from simulation import grid
from simulation.snapshot import capture
from simulation.world import World
from tests.support import SimulationTest, empty_world
from vegetation import Grass
from viewers.pygame_view import PygameView, day_phase
from world_properties import world_generation_properties


class SimulationBoundaryTests(SimulationTest):
    def test_seeded_rollouts_reuse_only_the_initial_map_and_restore_both_streams(self):
        job = Rollout(0, steps=0, size=(5, 7), population=0)
        settings = {"generation probabilities": [("water source", 1.0), ("grass", 1.0)]}
        with patch.dict(grid._initial_grids, clear=True), patch.dict(world_generation_properties, settings):
            reference = World(job.size, seed=job.seed, generation_method=job.generation_method)
            first = job.create_world()
            first.flat_tiles[0].content_dict.clear()
            first.flat_tiles[0].modifiers[0][1] = -1
            first.flat_tiles[0].consume_vegetation(("grass",))
            first.height_mat.fill(-1)
            with patch.object(grid.Tile, "_update_nutrition", side_effect=AssertionError):
                second = job.create_world()
            self.assertIsNot(first.plants, second.plants)
            self.assertIsNot(first.flat_tiles[1].vegetation_dict["grass"], second.flat_tiles[1].vegetation_dict["grass"])
            self.assertEqual(second.flat_tiles[0].modifiers, reference.flat_tiles[0].modifiers)
            for _ in range(2):
                self.assertEqual(state_digest(second), state_digest(reference))
                self.assertEqual(second.rng.getstate(), reference.rng.getstate())
                np.testing.assert_equal(second.numpy_rng.get_state(), reference.numpy_rng.get_state())
                second.reset()
                reference.reset()
            world_generation_properties["generation probabilities"] = []
            self.assertFalse(job.create_world().vegetation_presence_map.any())

    def test_starting_grid_cache_is_bounded_and_skips_unseeded_worlds(self):
        with patch.dict(grid._initial_grids, clear=True):
            Rollout(None, steps=0, population=0).create_world()
            self.assertFalse(grid._initial_grids)
            for seed in range(grid._GRID_LIMIT + 1):
                Rollout(seed, size=(2, 2), population=0).create_world()
            self.assertEqual(len(grid._initial_grids), grid._GRID_LIMIT)
            self.assertNotIn(0, [key[0] for key in grid._initial_grids])

    def assert_index(self, world):
        occupied = {t.occupant for t in world.flat_tiles if t.occupant is not None}
        self.assertEqual(occupied, set(world.creatures))
        self.assertEqual(len(world.creatures), len(occupied))
        for tile in world.flat_tiles:
            if tile.occupant:
                self.assertIs(tile.occupant.tile, tile)
                self.assertIs(tile.occupant.world, world)
                self.assertGreater(tile.occupant.species_cnt, 0)
                self.assertIs(world.get_creature_on_tile(tile), tile.occupant)

    def test_occupancy_survives_turns_deaths_respawn_and_reset(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, True) as (world, _):
            for _ in range(45):
                world.step()
                self.assert_index(world)
            old_tiles = world.flat_tiles
            world.reset()
            self.assertTrue(all(tile.occupant is None for tile in old_tiles))
            self.assert_index(world)

    def test_invalid_moves_are_atomic_and_placement_updates_both_sides(self):
        world = empty_world()
        cow = Cow(None)
        wolf = Wolf(None)
        world.add_creature(cow, (0, 0))
        world.add_creature(wolf, (1, 0))
        origin = cow.tile
        with self.assertRaises(ValueError):
            world.add_creature(Cow(None), (0, 0))
        with self.assertRaises(ValueError):
            world.add_creature(cow, (2, 0))
        with self.assertRaises(ValueError):
            cow.set_tile(wolf.tile)
        with self.assertRaises(ValueError):
            world.move_creature(cow, empty_world().flat_tiles[0])
        self.assertIs(cow.tile, origin)
        self.assert_index(world)
        cow.set_tile(world.get_tile_by_index((0, -1)))
        self.assertIsNone(origin.occupant)
        self.assert_index(world)
        self.assertTrue(world.remove_creature(cow))
        self.assertFalse(world.remove_creature(cow))
        self.assert_index(world)

    def test_casualties_do_not_build_a_second_policy_observation(self):
        world = empty_world()
        cow = Cow(None)
        cow.species_cnt = 1
        world.add_creature(cow, (0, 0))
        with patch.object(Cow, "get_current_obs", side_effect=AssertionError):
            cow.apply_damage(cow.MAX_HP)
        tile = capture(world)["tiles"][0][0]
        self.assertEqual(tile["body_species"], "cow")
        self.assertEqual(tile["bodies"], 1)
        self.assertIsNone(tile["occupant"])

    def test_batched_growth_matches_scalar_sums_even_on_small_wrapped_maps(self):
        for size in ((1, 2), (3, 5), (11, 7)):
            with self.subTest(size=size):
                world = empty_world(size)
                water = world.moisture_level_mat
                water[:] = np.random.random(size)
                expected = []
                for tile in world.flat_tiles:
                    Grass(tile)
                    plant = tile.vegetation_dict[Grass.TYPE]
                    plant.size = 0.9
                    y, x = tile.in_map_position
                    offsets = np.arange(-2, 3)
                    cells = water[np.ix_((y + offsets) % size[0], (x + offsets) % size[1])]
                    expected.append((plant, np.sum(cells)))
                world.prepare_step_vegetation_mat()
                for plant, amount in expected:
                    self.assertEqual(plant.moisture_buffer_value, amount)

    def test_first_day_uses_batched_growth_and_indexed_lookups(self):
        snapshot, _ = read_map(30)
        with scenario(snapshot, True) as (world, agent):
            with count_work(world) as work:
                world.multiple_steps(4)
            self.assertEqual(agent.actions, 262)
            self.assertEqual(work["observations"], 0)
            self.assertGreater(work["tile_lookups"], 0)
            self.assertEqual(work["stack_probes"], 0)
            self.assertEqual(work["plant_sums"], 1)
            self.assertEqual(work["plant_sum_cells"], 298 * 25)
            self.assertEqual(work["water_pads"], 0)
            self.assertEqual(work["mask_scans"], 2)
            self.assertEqual(work["mask_cells"], 2 * 30 * 30)
            self.assertLessEqual(work["movement_costs"], 952)
            self.assertIsNone(world.movement_cache)

    def test_seeded_worlds_are_independent_when_interleaved(self):
        def new_world(seed):
            world = World((9, 8), seed=seed, generation_method="consistent_random",
                            reset_on_dead_world=False)
            world.add_creature(Cow(RandomCow(world.rng)), (2, 3))
            return world

        python_state, numpy_state = random.getstate(), np.random.get_state()
        reference = new_world(42)
        reference.multiple_steps(30)
        target, noise = new_world(42), new_world(7)
        for _ in range(30):
            noise.step()
            target.step()
        self.assertEqual(capture(target), capture(reference))
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)

    def test_clean_worker_avoids_optional_backends(self):
        code = """
import sys
from simulation.rollout import Rollout
from agents.agents import NeatCow
world = Rollout(42, steps=5).run()
assert world.creatures[0].observation is None
world.creatures[0].get_current_obs()
assert world.movement_frame.nopython_signatures
assert not set(sys.modules).intersection({"torch", "stable_baselines3", "pygame", "gymnasium"})
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=30)

    def test_frames_are_optional_detached_and_do_not_change_the_rollout(self):
        spec = Rollout(124, steps=21)
        with patch("simulation.rollout.capture", side_effect=AssertionError):
            reference = spec.run()
        frames = []
        observed = spec.run(publish=frames.append, frame_interval=5)
        self.assertEqual(len(frames), 5)
        self.assertEqual(frames[-1], capture(reference))
        self.assertEqual(frames[-1], capture(observed))
        frames[-1]["tiles"][0][0]["height"] = -1
        self.assertEqual(capture(observed), capture(reference))

    def test_daylight_tracks_four_turns_and_returns_to_morning_after_daily_update(self):
        world = empty_world()
        cow = Cow(RandomCow(world.rng))
        world.add_creature(cow, (3, 3))
        screen = pygame.Surface((240, 240))
        viewer = PygameView(screen, world.map_size)
        viewer.fit()
        colors = []
        with patch.object(cow._controller, "predict", return_value=1):
            for expected in [0, 1, 2, 3, 0]:
                frame = json.loads(json.dumps(capture(world)))
                self.assertEqual(day_phase(frame["hour"]), expected)
                screen.fill((0, 0, 0))
                viewer.draw(frame)
                pixels = pygame.image.tostring(screen, "RGB")
                colors.append(tuple(screen.get_at((60, 170))[:3]))
                screen.fill((0, 0, 0))
                viewer.draw_world(world)
                self.assertEqual(pixels, pygame.image.tostring(screen, "RGB"))
                world.step()
        self.assertEqual(len(set(colors[:4])), 4)
        self.assertGreater(sum(colors[1]), sum(colors[0]))
        self.assertLess(sum(colors[3]), sum(colors[1]))
        self.assertEqual(colors[0], colors[4])

    def test_viewer_accepts_json_frames_and_crops_to_the_viewport(self):
        world = empty_world((7, 9))
        world.add_creature(Cow(None), (2, 3))
        tile = world.get_tile_by_index((2, 3))
        Grass(tile)
        tile.add_dead_creature(2, world.creatures[0])
        full = json.loads(json.dumps(capture(world), allow_nan=False))
        self.assertEqual(full["tiles"][2][3]["occupant"]["type"], "cow")
        self.assertEqual(full["tiles"][2][3]["bodies"], 2)
        screen = pygame.Surface((85, 85))
        viewer = PygameView(screen, world.map_size)
        viewer.move("right")
        viewer.move("right")
        viewer.draw(full)
        pixels = pygame.image.tostring(screen, "RGB")
        self.assertTrue(any(pixels))
        screen.fill((0, 0, 0))
        viewer.draw_world(world)
        self.assertEqual(pixels, pygame.image.tostring(screen, "RGB"))
        with self.assertRaises(ValueError):
            capture(world, (-1, 0, 3, 3))
        with self.assertRaises(ValueError):
            viewer.draw({**full, "version": -1})
