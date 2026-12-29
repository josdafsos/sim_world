"""Plot one or more training reward CSV files or agent directories."""

import argparse
from pathlib import Path

from agents.rewards import read_rewards


def reward_paths(inputs):
    files = []
    for path in inputs:
        if path.is_dir():
            files.extend(sorted(path.rglob("*rewards.csv")))
        else:
            files.append(path)
    if not files:
        raise ValueError("No reward CSV files found")
    return list(dict.fromkeys(files))


def plot_rewards(paths, output=None):
    if output:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    try:
        for path in reward_paths(paths):
            rows = list(read_rewards(path))
            if not rows:
                print(f"Skipping {path} (no complete reward windows yet)")
                continue
            label = path.parent.name if path.name == "rewards.csv" else path.stem.removesuffix("_rewards")
            group = path.parent.parent.name if path.name == "rewards.csv" else path.parent.name
            steps, averages = zip(*rows)
            ax.plot(steps, averages, label=f"{group}/{label}", linewidth=1.5,
                    marker="o" if len(rows) < 30 else None)
        if not ax.lines:
            raise ValueError("No complete reward windows to plot")
        ax.set(title="Learning progress", xlabel="Learning steps", ylabel="Average reward per step")
        ax.grid(alpha=0.25)
        ax.legend()
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=160)
        else:
            plt.show()
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Reward CSV files or agent directories")
    parser.add_argument("-o", "--output", type=Path, help="Save a plot instead of opening a window")
    args = parser.parse_args()
    try:
        plot_rewards(args.paths, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
