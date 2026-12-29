"""Interactive Pygame entry point. Headless workers use simulation.rollout."""

import argparse

import pygame

import keyboard_actions
from agents import agents
from agents.rewards import DEFAULT_REWARD_WINDOW
from creatures import Cow
from graphics import graphics
from terrain import Terrain


def run(world):
    idle_clock = pygame.time.Clock()
    last_render = -50
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type in (pygame.KEYDOWN, pygame.KEYUP):
                keyboard_actions.parse_actions(world, event.key, event.type == pygame.KEYDOWN)

        if world.autoplay:
            world.step()
        else:
            idle_clock.tick(60)

        now = pygame.time.get_ticks()
        if world.enable_visualization and now - last_render >= 50:
            world.screen.fill((0, 0, 0))
            world.draw()
            pygame.display.flip()
            last_render = now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("dqn", "random"), default="dqn")
    parser.add_argument("--seed", type=int, help="World seed, also used by the random agent")
    parser.add_argument("--reward-window", type=int, default=DEFAULT_REWARD_WINDOW,
                        help="DQN transitions per CSV average (default 1000)")
    args = parser.parse_args()
    if args.reward_window < 1:
        parser.error("--reward-window must be positive")
    try:
        world = Terrain((25, 25), screen=graphics.get_screen(), generation_method="consistent_random",
                        steps_to_reset_world=100_000, seed=args.seed)
        if args.agent == "random":
            policy = agents.RandomCow(world.rng)
        else:
            policy = agents.DQNCow(verbose=1,
                                   reward_window=args.reward_window,
                                   epsilon=(1.0, 0.075, 2_000_000),
                                   agent_version="refactored_cow")
        world.creatures_to_respawn = ((Cow, policy, 6),)
        world.camera_fit_view()
        run(world)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
