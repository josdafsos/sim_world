"""Isolated simulation jobs for a local loop or process worker."""

from dataclasses import dataclass
from typing import Callable

from agents.agents import RandomCow
from creatures import Cow
from simulation.snapshot import capture
from simulation.world import DEFAULT_JIT, World


@dataclass(frozen=True, slots=True)
class Rollout:
    """One evaluation. A populated day takes four steps, an empty day one."""

    seed: int | None
    steps: int = 1000
    size: tuple[int, int] = (15, 15)
    population: int = 6
    generation_method: str = "consistent_random"
    jit: bool = DEFAULT_JIT
    reset_on_dead_world: bool = True

    def create_world(self, policy=None, *, species=Cow, groups=None, factory=World) -> World:
        """Build the same starting world for a worker or an interactive viewer."""
        # Genomes in one generation share seeds. Other factories retain their
        # own initialization and custom generation rules.
        options = {"cache_initial_grid": True} if factory is World else {}
        world = factory(self.size, seed=self.seed, jit=self.jit, **options,
                        reset_on_dead_world=self.reset_on_dead_world,
                        generation_method=self.generation_method, steps_to_reset_world=10_000)
        if groups is not None:
            # Bind random policies to this world's own stream before spawning.
            world.stack_groups = tuple(groups(world))
            world.restore_stacks()
        elif self.population:
            if policy is None:
                if species is not Cow:
                    raise ValueError("Provide a policy for this species")
                policy = RandomCow(world.rng)
            world.creatures_to_respawn = ((species, policy, self.population),)
        return world

    def run(self, policy=None, *, species=Cow, groups=None, publish: Callable[[dict], None] | None = None,
            frame_interval: int = 1) -> World:
        """Create a fresh world and optionally publish frames at step boundaries."""
        if self.steps < 0 or self.population < 0 or frame_interval < 1:
            raise ValueError("Steps and population must be nonnegative and frame_interval positive")
        world = self.create_world(policy, species=species, groups=groups)
        if publish is None:
            world.multiple_steps(self.steps)
        else:
            for start in range(0, self.steps, frame_interval):
                world.multiple_steps(min(frame_interval, self.steps - start))
                publish(capture(world))
        return world
