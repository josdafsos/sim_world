"""Plant life cycle and deterministic, batched daily growth."""

import numpy as np


def _scatter_python(draw, probability, tiles, land):
    """Draw lazily because landing a seed may advance the same random stream."""
    for tile in tiles:
        if draw() < probability:
            land(tile)


try:
    from simulation._seed_trials import scatter as _scatter
except ModuleNotFoundError:
    _scatter = _scatter_python


class Vegetation:
    """
    Base vegetation class, any vegetation class must inherit it.
    """
    __slots__ = ("tile", "size", "count", "moisture_buffer_value", "texture")

    MAX_CNT: int = 1  # maximum number of certain vegetation_dict type per tile
    MAX_LENGTH: float = 1.0  # visual length of vegetation_dict as ration of tile width
    MIN_NEW_PLANT_SIZE: float = 0.05  # plant dies if its size below this value
    MIN_PLANT_SIZE = 0.1  # minimum size of a newly created plant
    MIN_MOISTURE_REQUIRED: float = 0.05  # if surrounding tile don't provide enough moisture, plants will fade
    MOISTURE_SEARCH_RADIUS: int = 2  # defines the radius of the surrounding tile to compute moisture for the plant
    RANDOM_DECAY_PROBABILITY: float = 0.005  # probability that a plant will fade a bit
    PLANTING_PROBABILITY_COEFF: float = 0.2  # Affects how frequently the plant will spread its seeds.
    # Original 0.2, but lower might be more realistic at a big matp
    MASS: float = 1.0  # mass of a single plant (assumed in kg, kinda). Used in interactions with vegetation. # TODO implement

    TYPE = "base class"  # type is a unique identifier of a class
    GROUP = "base class group"  # group is an identifier of a collection of vegetation types, such as
    # various types of grass or trees

    def __init__(self,
                 self_tile,
                 must_be_planted: bool = True,
                 texture: str | tuple[int, int, int] = (255, 255, 255)):
        """
        Places vegetation on the corresponding Tile if that is possible.
        After initialization, interact with vegetation only via corresponding tile instance.
        :param self_tile: Tile on which vegetation instance is spawned
        :param must_be_planted: do not use it, it is an internal parameter for correct initialization
        :param texture: string, name of a texture file. Default None - rendered with primitives if implemented.
        """

        if self._check_same_group_exist(self_tile):  # block growing of vegetation of the same group in a tile
            self.texture = None  # some of the attributes are attempted to be access by child class
            # and thus they must be initialized even on failure to make a new plant on a tile
            return
        self.tile = self_tile
        self.size = -1  # max 1, size of all plants of this class on this tile
        self.count = 0

        self.moisture_buffer_value = 0.0
        self.texture = texture

        if must_be_planted:
            self.plant(self.tile)

    @property
    def rng(self):
        return self.tile.world.rng

    def _evolve(self) -> None:
        """
        Plant can evolve into another one if certain conditions are met.
        The function is called at the end of vegetation step function
        """
        pass

    def _check_same_group_exist(self, tile) -> bool:
        """
        Function checks if a vegetation of the same GROUP as self exists on a given tile
        :param tile: tile to verify
        :return: True if a plant of the same group already exists on a tile, otherwise returns False
        """
        for plant in tile.vegetation_dict.values():
            if plant.GROUP == self.GROUP and plant.TYPE != self.TYPE:
                return True
        return False

    def plant(self, tile, growing_power=-1.0) -> None:
        """
        Function to create a new plant on a tile
        :param tile: Tile to plant a plant
        :param growing_power:
        """
        plants = tile.vegetation_dict
        target = plants.get(self.TYPE)
        if target is None:
            if self._check_same_group_exist(tile):
                return
            target = self.__class__(tile, texture=self.texture, must_be_planted=False)
            plants[self.TYPE] = target
            tile.world.update_vegetation_presence(tile.in_map_position, 1.0)
        if target.size < 0:
            target.size = self.MIN_NEW_PLANT_SIZE + self.rng.random() * 0.5
        # A full target still consumes the original population draw.
        if growing_power < 0:
            added = 1 + self.rng.randint(1, self.MAX_CNT)
        else:
            added = 1 + int(self.rng.random() * 0.1 * growing_power)
        target.count = min(self.MAX_CNT, target.count + added)

    def _delete_plant(self):
        """
        Deletion of the plant instance from corresponding tile
        """
        if self.TYPE in self.tile.vegetation_dict:  # for some reason during evolution an error emerges here
            del self.tile.vegetation_dict[self.TYPE]
        if not self.tile.vegetation_dict:  # checking if the tile is completely free of vegetation
            self.tile.world.update_vegetation_presence(self.tile.in_map_position, 0.0)

    def clear_dead_plants(self):
        # removing plants with size less than minimal required for life
        if self.size < self.MIN_PLANT_SIZE:
            self.count -= self.rng.randint(1, 3)
            if self.count > 0:
                self.size = self.MIN_PLANT_SIZE
            else:
                self._delete_plant()

    def _compute_plant_growth(self):
        """
        Function to compute growth/decay of plant on a tile during simulation step.
        Can be redefined to obtain other plant growing behaviour.
        """

        tile_x, tile_y = self.tile.in_map_position
        total_moisture = self.moisture_buffer_value

        if self.tile.world.water_relative_height[tile_x, tile_y] > 1e-4:  # plant is dying due to high water level
            self.size *= 1 - 0.05 - self.rng.random() * 0.2
        elif total_moisture < self.MIN_MOISTURE_REQUIRED or self.rng.random() < self.RANDOM_DECAY_PROBABILITY:
            self.size *= 1 - 0.01 - self.rng.random() * 0.05 - 0.01 * (1 - self.tile.nutrition)
        else:
            self.size *= 1 + 0.01 + self.rng.random() * 0.1 * self.tile.nutrition
        self.size = min(self.size, 1)

    def prepare_step_vegetation(self, moisture=None):
        if moisture is None:
            # Individual updates and species with a custom search radius.
            water = self.tile.world.moisture_level_mat
            row, col = self.tile.in_map_position
            radius = self.MOISTURE_SEARCH_RADIUS
            offsets = np.arange(-radius, radius + 1)
            index = np.ix_((row + offsets) % water.shape[0], (col + offsets) % water.shape[1])
            moisture = np.sum(water[index])
        self.moisture_buffer_value = moisture
        self._compute_plant_growth()
        self.clear_dead_plants()

    def step_vegetation(self):
        growth_power = self.size * self.count
        tiles = self.tile.surround_tiles_dict["012"]
        probability = float(self.PLANTING_PROBABILITY_COEFF * growth_power / (self.MAX_CNT * len(tiles)))
        _scatter(self.rng.random, probability, tiles, self._land_seed)
        self._evolve()

    def _land_seed(self, tile):
        if tile.world.water_relative_height[tile.in_map_position] < 1e-5:
            self.plant(tile)


class Cactus(Vegetation):
    # TODO add effect of damaging anyone who try to eat it or to pass by

    MAX_LENGTH = 0.8
    MAX_CNT = 3
    MASS = 20
    TYPE = "cactus"
    GROUP = "grass"
    MAX_MOISTURE_REQUIRED: float = 1e-3  # cactus starts to die if there is too much moisture around
    PLANTING_PROBABILITY_COEFF = 0.025

    def __init__(self, self_tile, texture="cactus_t.png", **kwargs):
        super().__init__(self_tile,
                         texture=texture,  # texture="cow_t.png",
                         **kwargs,
                         )
        if not isinstance(self.texture, tuple):
            self.MAX_LENGTH = 2  # scaling size if texture exists

    def _has_neighbouring_cactus(self) -> bool:
        """
        :return: True if in a radius of one another cactus is presented
        """
        for tile in self.tile.get_surrounding_tile("1"):
            if self.TYPE in tile.vegetation_dict:
                return True
        return False

    def _compute_plant_growth(self):
        """
        Function to compute growth/decay of plant on a tile during simulation step.
        Can be redefined to obtain other plant growing behaviour.
        """

        tile_x, tile_y = self.tile.in_map_position
        total_moisture = self.moisture_buffer_value

        has_neighbour_cactus = self._has_neighbouring_cactus()  # neighbouring cactuses kill each other

        if self.tile.world.water_relative_height[tile_x, tile_y] > 1e-4:  # plant is dying due to high water level
            self.size *= 1 - 0.05 - self.rng.random() * 0.2
        elif (total_moisture > self.MAX_MOISTURE_REQUIRED or
              self.rng.random() < self.RANDOM_DECAY_PROBABILITY):
            self.size *= 1 - 0.01 - self.rng.random() * 0.05
        elif has_neighbour_cactus:
            self.size *= 1 - 0.0005 - self.rng.random() * 0.0005
        else:
            self.size *= 1 + 0.001 + self.rng.random() * 0.005
        self.size = min(self.size, 1)

    def plant(self, tile, growing_power=-1.0) -> None:
        """
        Cactus cannot be planted on anything but sand
        """
        if tile.highest_content_type != "sand" or self._has_neighbouring_cactus():
            return
        super().plant(tile, growing_power)


class Grass(Vegetation):
    __slots__ = ()
    MAX_LENGTH = 0.3
    MAX_CNT = 10
    MASS = 10
    TYPE = "grass"
    GROUP = "grass"

    def __init__(self, self_tile, texture=(0, 120, 0), **kwargs):
        super().__init__(self_tile,
                         texture=texture,  # texture="cow_t.png",
                         **kwargs
                         )

    def _evolve(self) -> None:
        """
        Grass can evolve into: cactus
        """

        if self.moisture_buffer_value < 1e-3 and self.tile.highest_content_type == 'sand':
            if self.rng.random() < 0.05:  # some percent chance to evolve into cactus
                self._delete_plant()
                Cactus(self.tile)


def prepare_growth(world):
    """Gather wrapped windows and retain surviving seed sources in row-major order."""
    active = np.flatnonzero(world.vegetation_presence_map)
    sources = []
    if not active.size:
        return sources
    radius = Vegetation.MOISTURE_SEARCH_RADIUS
    width = 2 * radius + 1
    water = np.pad(world.moisture_level_mat, radius, mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(water, (width, width))
    # Limit temporary storage to about 800 KiB for 5x5 neighborhoods.
    for start in range(0, active.size, 4096):
        indices = active[start:start + 4096]
        rows, cols = np.divmod(indices, world.map_size[1])
        values = windows[rows, cols].reshape(indices.size, width * width)
        sums = np.sum(values, axis=1)
        for index, total in zip(indices.tolist(), sums):
            plants = world.flat_tiles[index].vegetation_dict
            # Clearing dead plants can change this dictionary during growth.
            for plant in tuple(plants.values()):
                if plant.TYPE in plants:
                    plant.prepare_step_vegetation(total if plant.MOISTURE_SEARCH_RADIUS == radius else None)
                    if plants.get(plant.TYPE) is plant:
                        sources.append(plant)
    return sources


def spread_seeds(world, sources=None):
    """Only tiles populated at the start of this phase can spread today."""
    if sources is not None:
        for plant in sources:
            plant.step_vegetation()
        return
    # Standalone spread or an item changed the plant population after growth.
    for index in np.flatnonzero(world.vegetation_presence_map).tolist():
        plants = world.flat_tiles[index].vegetation_dict
        for plant in tuple(plants.values()):
            plant.step_vegetation()
