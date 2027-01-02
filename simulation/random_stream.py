"""A seeded world's shared random stream for scalar and native simulation code."""

import operator
import random

import numpy as np

try:
    from ._seed_trials import bind_random
except ImportError:
    bind_random = None

try:
    from ._seed_trials import bind_action
except ImportError:
    bind_action = None

try:
    from ._seed_trials import population_draw
except ImportError:
    population_draw = None


class _WorldRandom(random.Random):
    """Keep Python's seeding and distribution rules, with one active MT19937 state."""

    def __init__(self, seed=None):
        self._bits = np.random.MT19937(0)
        self.random = self._native_draw = bind_random(self._bits)
        # Bind the generator once. Random policies still draw one action at
        # a time, interleaved with world events and population changes.
        self.draw_action = bind_action(self._native_draw) if bind_action else None
        self._growth_stream = None
        super().__init__(seed)

    def seed(self, a=None, version=2):
        super().seed(a, version)
        self._sync_state()

    def setstate(self, state):
        super().setstate(state)
        self._sync_state()

    def _sync_state(self):
        # Python and NumPy both expose the 624 MT words and next word index.
        words = super().getstate()[1]
        self._bits.state = {"bit_generator": "MT19937",
                            "state": {"key": words[:-1], "pos": words[-1]}}

    def getstate(self):
        state = self._bits.state["state"]
        return self.VERSION, (*state["key"].tolist(), state["pos"]), self.gauss_next

    def randint(self, a, b):
        if population_draw is not None and type(a) is int and type(b) is int:
            if a == 1 and 0 < b <= 0x7fffffff:
                return population_draw(self._bits.capsule, b)
            # Action indices use the same rejection sampler with a zero origin.
            if a == 0 and 0 <= b < 0x7fffffff:
                return population_draw(self._bits.capsule, b + 1) - 1
        return super().randint(a, b)

    def getrandbits(self, k):
        # Python takes the high bits of the final word, least significant word first.
        k = operator.index(k)
        if 0 < k <= 32:
            return self._bits.random_raw() >> (32 - k)
        if k <= 0:
            return super().getrandbits(k)
        result = 0
        for offset in range(0, k, 32):
            bits = self._bits.random_raw() >> max(0, offset + 32 - k)
            result |= bits << offset
        return result


WorldRandom = _WorldRandom if bind_random is not None else random.Random
_native_randint = _WorldRandom.randint


def has_native_stream(rng, draw):
    """Instrumented and overridden draws must pass through the caller's methods."""
    return (type(rng) is _WorldRandom and draw is rng._native_draw
            and getattr(rng.randint, "__func__", None) is _native_randint)


def growth_stream(rng, draw, wrap):
    if has_native_stream(rng, draw):
        if rng._growth_stream is None:
            rng._growth_stream = wrap(np.random.Generator(rng._bits))
        return rng._growth_stream
    return None
