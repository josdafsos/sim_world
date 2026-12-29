"""Backward-compatible Terrain entry point for the interactive application.

Training workers can use simulation.world.World directly.
"""

from simulation.grid import Tile
from simulation.hydrology import Water
from simulation.world import DEFAULT_JIT, World


__all__ = ["Terrain", "Tile", "Water"]


class Terrain(World):
    def __init__(self, size, screen=None, enable_visualization=True,
                 enable_map_loop_visualization=False, verbose=0, is_round_map=True,
                 generation_method="random", reset_on_dead_world=True, steps_to_reset_world=-1,
                 creatures_to_respawn=None, *, seed=None, jit=DEFAULT_JIT):
        if not is_round_map:
            raise NotImplementedError("Bordered maps are not implemented")
        super().__init__(size, generation_method=generation_method, verbose=verbose,
                         reset_on_dead_world=reset_on_dead_world,
                         steps_to_reset_world=steps_to_reset_world,
                         creatures_to_respawn=creatures_to_respawn, seed=seed, jit=jit)
        self.is_round_map = is_round_map
        self.autoplay = False
        self.enable_visualization = enable_visualization
        self.enable_map_loop_visualization = enable_map_loop_visualization
        self.screen = screen
        self._viewer = None
        if screen is not None:
            from viewers.pygame_view import PygameView
            self._viewer = PygameView(screen, size)

    def camera_move(self, direction, is_camera_rescaled=False):
        if self._viewer:
            self._viewer.move(direction)

    def camera_fit_view(self):
        if self._viewer:
            self._viewer.fit()

    def draw(self):
        if self._viewer and self.enable_visualization:
            self._viewer.draw_world(self)
