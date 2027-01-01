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
    import plotly.graph_objects as go

    fig = go.Figure()
    for path in reward_paths(paths):
        rows = list(read_rewards(path))
        if not rows:
            print(f"Skipping {path} (no complete reward windows yet)")
            continue
        label = path.parent.name if path.name == "rewards.csv" else path.stem.removesuffix("_rewards")
        group = path.parent.parent.name if path.name == "rewards.csv" else path.parent.name
        steps, averages = zip(*rows)
        fig.add_scatter(x=steps, y=averages, name=f"{group}/{label}",
                        mode="lines+markers" if len(rows) < 30 else "lines",
                        hovertemplate="%{fullData.name}  %{y:.6g}<extra></extra>")
    if not fig.data:
        raise ValueError("No complete reward windows to plot")
    fig.update_layout(
        title="Learning progress", template="plotly_white", hovermode="x unified",
        xaxis_title="Learning steps", yaxis_title="Average reward per step",
        xaxis=dict(tickformat=",d", hoverformat=",d"),
        yaxis=dict(zerolinecolor="#91a2ba", zerolinewidth=1.5),
        showlegend=True, legend=dict(orientation="h", y=-0.18),
    )
    if output is None:
        fig.show()
    else:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() in (".html", ".htm"):
            fig.write_html(output, include_plotlyjs=True, auto_open=False)
        else:
            fig.write_image(output, width=1200, height=600)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Reward CSV files or agent directories")
    parser.add_argument("-o", "--output", type=Path, help="Write interactive HTML or a static image")
    args = parser.parse_args()
    try:
        plot_rewards(args.paths, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
