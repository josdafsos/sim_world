"""Water state, flow and soil erosion on a wrapped grid."""

import numpy as np

import world_properties

try:
    from ._soil import erode
except ImportError:
    erode = None


SHIFTS = ((0, -1), (0, 1), (-1, 0), (1, 0))


class Water:
    __slots__ = ("tile", "absorption_coeff")

    # common water constants
    MOISTURE_LEVEL_TO_RISE_HEIGHT = 0.8  # if moisture reaches this level, water level starts to rise
    FLOW_RATE_TIME_CONSTANT = 0.5  # defines the speed at which water propagates into nearby tiles
    MAX_SOURCE_OUTPUT = 0.05
    MIN_SOURCE_OUTPUT = 0.001
    MOISTURE_TO_WATER_LEVEL_COEFF = 0.10  # defines the ratio at which water level increases wrt to moisture increase

    def __init__(self, self_tile):
        self.tile = self_tile
        self.absorption_coeff = 0.0

    # The matrix solver is the single source of water state for physics and drawing.
    @property
    def moisture_level(self):
        return self.tile.world.moisture_level_mat[self.tile.in_map_position]

    @property
    def relative_height(self):
        return self.tile.world.water_relative_height[self.tile.in_map_position]

    @property
    def absolute_height(self):
        return self.tile.height_level + self.relative_height

    @property
    def source_intensity(self):
        return self.tile.world.water_source_mat[self.tile.in_map_position]

    def add_water_source(self, intensity: float):
        self.tile.world.update_water_source(self.tile.in_map_position, intensity)

    def update_absorbtion_coeff(self):
        self.absorption_coeff = 0.0
        for soil_type in self.tile.content_dict:  # taking absorption proportionally to the soil %
            self.absorption_coeff += (world_properties.soil_types[soil_type]["water absorption"] *
                                      self.tile.content_dict[soil_type])
        self.tile.world.update_absorbtion_coeff(self.tile.in_map_position, self.absorption_coeff)


def _numpy_flow(world):
    """Distribute water to lower cardinal neighbors, including wrapped edges."""
    height = world.height_mat + world.water_relative_height
    padded_height = np.pad(height, 1, mode="wrap")
    rows, cols = world.map_size
    neighbors = tuple((slice(1 + dy, 1 + dy + rows), slice(1 + dx, 1 + dx + cols))
                      for dy, dx in SHIFTS)
    absorption = world.absorbtion_coeff_mat * (1 - 0.95 * world.height_mat)
    absorption *= 1 - 0.5 * world.vegetation_presence_map

    moisture = world.moisture_level_mat
    available = moisture * Water.FLOW_RATE_TIME_CONSTANT
    destinations = np.ones_like(height)  # include the source tile
    flow_out = np.zeros_like(height)
    for region in neighbors:
        lower = padded_height[region] < height
        np.add(flow_out, available, out=flow_out, where=lower)
        destinations += lower
    flow_out /= destinations

    padded_rate = np.pad(available / destinations, 1, mode="wrap")
    flow_in = np.zeros_like(height)
    for region in neighbors:
        np.add(flow_in, padded_rate[region], out=flow_in, where=padded_height[region] > height)

    flow_difference = flow_in - flow_out
    moisture += world.water_source_mat + flow_difference - absorption
    moisture[moisture < 1e-4] = 0
    np.minimum(moisture, 1, out=moisture)
    depth = world.water_relative_height
    np.subtract(moisture, Water.MOISTURE_LEVEL_TO_RISE_HEIGHT, out=depth)
    depth *= Water.MOISTURE_TO_WATER_LEVEL_COEFF
    np.maximum(depth, 0, out=depth)
    return flow_difference, flow_out


def _publish_soil(tile, height_change, dominant, nutrition, absorption):
    """Keep live tile views and movement invalidation in sync with the batch."""
    tile.height_level = max(0, min(1, tile.height_level + height_change))
    tile.nutrition = nutrition
    tile.highest_content_type = dominant
    if not isinstance(tile.texture, str):
        tile.texture = world_properties.soil_types[dominant]["color"]
    tile.water.absorption_coeff = absorption
    tile.world.update_absorbtion_coeff(tile.in_map_position, absorption)


def step_water(world):
    """Apply flow and then erode the affected cells in deterministic order."""
    if world.water_flow is None:
        flow_difference, flow_out = _numpy_flow(world)
    else:
        if world._flow_buffers is None:
            rows, cols = world.map_size
            world._flow_buffers = (np.empty((2, rows + 2, cols + 2)), np.empty((2, rows, cols)))
        flow_difference, flow_out = world.water_flow(
            world.height_mat, world.water_relative_height, world.moisture_level_mat,
            world.absorbtion_coeff_mat, world.vegetation_presence_map, world.water_source_mat,
            Water.FLOW_RATE_TIME_CONSTANT, Water.MOISTURE_LEVEL_TO_RISE_HEIGHT,
            Water.MOISTURE_TO_WATER_LEVEL_COEFF, world._flow_buffers)

    # Keep NumPy's tanh for identical erosion values on both paths.
    change = np.tanh(flow_difference, out=flow_difference).ravel()
    outgoing = flow_out.ravel()
    if world.erosion_targets is not None:
        if world._erosion_indices is None:
            world._erosion_indices = np.empty(change.size, dtype=np.intp)
        sand, rock = world.erosion_targets(change, outgoing, world._erosion_indices)
        if erode is not None and change.dtype == np.float64:
            if sand.size:
                erode(world.flat_tiles, change, sand.tolist(), "sand", world_properties.soil_types, _publish_soil)
            if rock.size:
                erode(world.flat_tiles, change, rock.tolist(), "rock", world_properties.soil_types, _publish_soil)
            return
    else:
        change *= 3e-4
        eroding = np.abs(change) > 1e-7
        intake = outgoing < 1e-8
        sand = np.flatnonzero(intake & eroding)
        rock = np.flatnonzero(~intake & eroding)
        change[sand] *= -0.01
        change[rock] = -np.abs(change[rock])

    # Resolve only eroding cells in Python, in their original row-major order.
    for i in sand.tolist():
        world.flat_tiles[i].change_height_and_content(change[i], "sand")
    for i in rock.tolist():
        world.flat_tiles[i].change_height_and_content(change[i], "rock")
