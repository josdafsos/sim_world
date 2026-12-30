"""Replay a trusted NEAT checkpoint and count births separately from fitness."""

import argparse
from dataclasses import dataclass
from statistics import mean

from agents.agents import NeatCow
from agents.neat_checkpoint import load_best_cow, viewer_checkpoint
from creatures import Cow
from train_agents import training_rollout


class Forager(NeatCow):
    """Control policies using only the cow's observations and action space."""

    def __init__(self, split):
        super().__init__(None)
        self.split = split

    def predict(self, obs):
        # Six self features, then four entries per tile (center first).
        # Action indices are eat, sleep, eight moves and eight splits.
        if self.split and obs[4] == 1:
            for i in range(8):
                if obs[10 + 4*i] and not obs[12 + 4*i]:
                    return 10 + i
        if obs[2] < 0.82:
            if obs[6]:
                return 0
            if obs[3] > 0.4:
                for i in range(8):
                    if obs[10 + 4*i] and not obs[12 + 4*i]:
                        return 2 + i
                # Search unoccupied tiles, favoring cardinal directions.
                for i in (4, 6, 3, 1, 7, 0, 2, 5):
                    if not obs[12 + 4*i]:
                        return 2 + i
        return 1


@dataclass
class Counts:
    births: int = 0
    credited_births: int = 0
    deaths: int = 0
    stack_deaths: int = 0
    splits: int = 0
    spawned: int = 0
    fitness: float = 0


def measure(seed, policy):
    counts = Counts()

    class ObservedCow(Cow):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if kwargs.get("creature_to_copy") is None:
                counts.spawned += self.species_cnt
            else:
                counts.splits += 1

        def new_day(self):
            before = self.species_cnt
            result = super().new_day()
            counts.births += self.species_cnt - before
            return result

        def make_actions(self):
            # Births are credited on the next action. A reset or rollout
            # boundary can end a stack's trajectory before that action.
            counts.credited_births += max(0, self.species_cnt_change)
            super().make_actions()

        def apply_damage(self, damage):
            before = self.species_cnt
            super().apply_damage(damage)
            counts.deaths += before - self.species_cnt
            if before and not self.species_cnt:
                counts.stack_deaths += 1

    initial = policy.sum_reward
    training_rollout(seed).run(policy, species=ObservedCow)
    counts.fitness = policy.sum_reward - initial
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Population checkpoint or run directory (default latest)")
    parser.add_argument("--seed", type=int, default=301, help="First world seed")
    parser.add_argument("--runs", type=int, default=10, help="Consecutive seeds per policy")
    parser.add_argument("--compare", action="store_true", help="Also test foraging with and without splitting")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    try:
        path = viewer_checkpoint(args.checkpoint)
        policy, genome = load_best_cow(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{path}, genome {genome.key}, saved fitness {genome.fitness}")
    # Learning callbacks accumulate fitness only. The network stays fixed.
    policies = {"NEAT": NeatCow(policy.model)}
    if args.compare:
        policies.update(forage=Forager(False), forage_split=Forager(True))
    print("Policy            Seed  Spawned  Births  Credited  Deaths  Stacks lost  Splits  Fitness")
    for name, agent in policies.items():
        runs = []
        for seed in range(args.seed, args.seed + args.runs):
            row = measure(seed, agent)
            runs.append(row)
            print(f"{name:<16} {seed:5} {row.spawned:8} {row.births:7} {row.credited_births:9} {row.deaths:7}"
                  f" {row.stack_deaths:12} {row.splits:7} {row.fitness:8g}", flush=True)
        print(f"{name} mean births {mean(r.births for r in runs):.2f}, "
              f"mean fitness {mean(r.fitness for r in runs):.2f}, "
              f"best fitness {max(r.fitness for r in runs):g}")


if __name__ == "__main__":
    main()
