"""Interactive Pygame entry point. Headless workers use simulation.rollout."""

import argparse
from dataclasses import replace
from functools import partial

if __name__ in ("__main__", "__mp_main__"):
    from build_seed_trials import ensure_extensions

    ensure_extensions(worker=__name__ == "__mp_main__")

import pygame

import keyboard_actions
from agents import agents
from agents.rewards import DEFAULT_REWARD_WINDOW
from creatures import Cow
from graphics import graphics
from terrain import Terrain
from viewers.playback import PlaybackControls


def run(world):
    idle_clock = pygame.time.Clock()
    playback = PlaybackControls(world.screen)
    last_render = -50
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type in (pygame.KEYDOWN, pygame.KEYUP):
                keyboard_actions.parse_actions(world, event.key, event.type == pygame.KEYDOWN)
            elif world.enable_visualization and playback.handle_event(event):
                world.autoplay = not world.autoplay

        if playback.should_step(pygame.time.get_ticks(), world.autoplay):
            world.step()
        else:
            idle_clock.tick(60)

        now = pygame.time.get_ticks()
        if world.enable_visualization and now - last_render >= 50:
            world.screen.fill((0, 0, 0))
            world.draw()
            playback.draw(world.screen, playing=world.autoplay)
            pygame.display.flip()
            last_render = now


def setup_world(path=None, *, seed=None, checkpoint=None):
    """View the configured roster from the first turn, with every policy frozen."""
    from agents.training_setup import DEFAULT_SETUP, Opponent, load_setup

    scenario, options = load_setup(path or DEFAULT_SETUP, allow_fallback=False)
    spec = scenario.trainee
    if checkpoint is not None:
        if spec.algorithm != "neat":
            raise ValueError("--checkpoint requires a NEAT agent selected in the setup")
        spec = replace(spec, checkpoint=checkpoint)
    primary = Opponent.prepare(spec)
    job = replace(scenario.rollout, seed=options.get("world_seed") if seed is None else seed)
    return job.create_world(factory=partial(Terrain, screen=graphics.get_screen()),
                            groups=lambda world: scenario.groups(world, primary.policy(world)))


def cow_world(args):
    if args.agent == "neat":
        from agents.neat_checkpoint import load_best_cow, viewer_checkpoint

        path = viewer_checkpoint(args.checkpoint)
        policy, genome = load_best_cow(path)
        print(f"NEAT cow from {path}, genome {genome.key}, saved fitness {genome.fitness}")
    world = Terrain((25, 25), screen=graphics.get_screen(), generation_method="consistent_random",
                    steps_to_reset_world=100_000, seed=args.seed)
    if args.agent == "random":
        policy = agents.RandomCow(world.rng)
    elif args.agent == "dqn":
        policy = agents.DQNCow(verbose=1, reward_window=args.reward_window,
                               epsilon=(1.0, 0.075, 2_000_000), agent_version="refactored_cow")
    world.creatures_to_respawn = ((Cow, policy, 6),)
    return world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent", choices=("dqn", "random", "neat"), default="dqn")
    mode.add_argument("--setup", nargs="?", const="", metavar="JSON",
                      help="View all agents without learning (default training_setup.json)")
    parser.add_argument("--checkpoint", "--neat-checkpoint", metavar="PATH",
                        help="Trusted NEAT checkpoint or run folder for the primary agent")
    parser.add_argument("--seed", type=int, help="World seed, also used by the random agent")
    parser.add_argument("--reward-window", type=int, default=DEFAULT_REWARD_WINDOW,
                        help="DQN transitions per CSV average (default 1000)")
    args = parser.parse_args()
    if args.reward_window < 1:
        parser.error("--reward-window must be positive")
    if args.checkpoint is not None and args.setup is None and args.agent != "neat":
        parser.error("--checkpoint requires --agent neat or --setup")
    try:
        try:
            if args.setup is not None:
                world = setup_world(args.setup, seed=args.seed, checkpoint=args.checkpoint)
            else:
                world = cow_world(args)
        except (KeyError, TypeError, OSError, ValueError) as exc:
            parser.error(str(exc))
        world.camera_fit_view()
        run(world)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
