"""Items attached to a tile and optionally updated by the daily scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from base_creatures import Creature


class TileItem:
    HAS_PREPARE_STEP: bool = False  # for all items with such feature True,
    # prepare step calculations will be made on every step
    HAS_STEP: bool = False  # for all items with such feature True,
    # step calculations will be made on every step
    HAS_PASSIVE: bool = False  # for all items with the feature a passive triggering will be enabled by certain events (not specified which events exactly yet)
    DRAWING_PRIORITY: int = 1  # the higher the value, the later item will be drawn (i.e. will be less obscured by other items)
    TYPE: str = "BASE ITEM"  # There can be only one instance of particular TYPE on every tile

    def __init__(self, tile):
        """

        :param tile: Tile on which the item is initialized
        """
        super().__init__()
        self.tile = tile

    def prepare_step(self) -> None:
        """
        if self.HAS_PREPARE_STEP == True, then this function will be called on each terrain step
        :return:
        """
        pass

    def step(self) -> None:
        """
        if self.HAS_STEP == True, then this function will be called on each terrain step
        """
        pass


@dataclass(slots=True)
class _BodyBatch:
    expires: int
    species: str
    count: int


class DeadBody(TileItem):
    """Keep deaths on the same tile edible for their individual lifetimes."""

    HAS_STEP = True
    TYPE = "dead body"

    def __init__(self, tile, bodies_cnt: int, creature: Creature):
        super().__init__(tile=tile)
        self.dead_cnt = 0
        self._day = 0
        self._batches = []
        self.add_dead_creature(bodies_cnt, creature)

    @property
    def species(self):
        return self._batches[-1].species if self._batches else None

    def add_dead_creature(self, bodies_cnt: int, creature: Creature):
        self.dead_cnt += bodies_cnt
        # Store only the expiration day, species and count, never the dead policy.
        expires = self._day + creature.DAYS_TO_BODY_BE_ROTTEN
        self._batches.append(_BodyBatch(expires, creature.TYPE, bodies_cnt))

    def erase_dead_creature(self, bodies_cnt: int):
        """
        Reduces the number of bodies on the tile by a given amount.
        :param bodies_cnt: positive value of number of the bodies to be erased
        :return:
        """
        # Eat oldest casualties first. Partial meals keep the original expiry.
        while bodies_cnt > 0 and self._batches:
            batch = self._batches[0]
            consumed = min(bodies_cnt, batch.count)
            batch.count -= consumed
            bodies_cnt -= consumed
            self.dead_cnt -= consumed
            if not batch.count:
                self._batches.pop(0)
        if not self.dead_cnt:
            self.tile.delete_item(self)

    def step(self) -> None:
        self._day += 1
        # Different species can have different lifetimes on the same tile.
        for i in range(len(self._batches) - 1, -1, -1):
            if self._batches[i].expires <= self._day:
                self.dead_cnt -= self._batches.pop(i).count
        if not self.dead_cnt:
            self.tile.delete_item(self)
