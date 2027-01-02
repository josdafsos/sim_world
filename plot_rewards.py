"""Plot one or more training reward CSV files or agent directories."""

import argparse
from pathlib import Path

from agents.rewards import read_rewards


DEFAULT_ROLLING_WINDOW = 10


def rolling_mean(values, width):
    """Trailing mean aligned to each logged step, using available rows at the start."""
    if width < 1:
        raise ValueError("The rolling window must be at least one row")
    total = 0.0
    result = []
    for i, value in enumerate(values):
        if i >= width:
            total -= values[i - width]
        total += value
        result.append(total / min(i + 1, width))
    return result


# Recompute only the selected window in the browser. Embedding a trace for
# every possible width would make a standalone HTML file grow quadratically.
_WINDOW_CONTROL = """
(() => {
    const plot = document.getElementById('{plot_id}');
    const raw = plot.data.filter((_, i) => i % 2 === 0);
    const targets = raw.map((_, i) => 2 * i + 1);
    const controls = document.createElement('div');
    controls.style.cssText = 'display:flex;align-items:center;gap:12px;padding:12px 4%;' +
        'font:14px Arial,sans-serif;color:#2a3f5f';
    controls.innerHTML = `
        <label for="reward-window">Rolling window</label>
        <input id="reward-window" type="range" min="1" style="flex:1;min-width:50px">
        <input type="number" min="1" aria-label="Window in rows" style="width:7em;padding:4px">
        <span>rows</span>`;
    const [slider, number] = controls.querySelectorAll('input');
    slider.max = number.max = Math.max(...raw.map(trace => trace.y.length));
    slider.value = number.value = plot.data[1].meta;
    plot.style.height = 'max(360px, calc(100vh - 80px))';
    plot.after(controls);
    Plotly.Plots.resize(plot);

    function update() {
        const width = slider.valueAsNumber;
        const y = raw.map(trace => {
            let total = 0;
            return trace.y.map((value, i, values) => {
                if (i >= width) total -= values[i - width];
                total += value;
                return total / Math.min(i + 1, width);
            });
        });
        const name = raw.map(trace => trace.name + ' · rolling (' + width + ')');
        Plotly.restyle(plot, {y, name, meta: width}, targets);
    }

    let pending;
    slider.oninput = () => {
        number.value = slider.value;
        cancelAnimationFrame(pending);
        pending = requestAnimationFrame(update);
    };
    number.onchange = () => {
        if (number.value) slider.value = number.value;
        slider.oninput();
    };
})();
"""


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


def plot_rewards(paths, output=None, *, rolling_window=DEFAULT_ROLLING_WINDOW):
    import plotly.graph_objects as go
    from plotly.colors import qualitative

    series = []
    for path in reward_paths(paths):
        rows = list(read_rewards(path))
        if not rows:
            print(f"Skipping {path} (no complete reward windows yet)")
            continue
        label = path.parent.name if path.name == "rewards.csv" else path.stem.removesuffix("_rewards")
        group = path.parent.parent.name if path.name == "rewards.csv" else path.parent.name
        steps, averages = zip(*rows)
        series.append((f"{group}/{label}", steps, averages))
    if not series:
        raise ValueError("No complete reward windows to plot")
    width = min(rolling_window, max(len(values) for _, _, values in series))
    fig = go.Figure()
    for i, (name, steps, averages) in enumerate(series):
        color = qualitative.Plotly[i % len(qualitative.Plotly)]
        mode = "lines+markers" if len(steps) < 30 else "lines"
        fig.add_scatter(x=steps, y=averages, name=name, mode=mode, opacity=0.45,
                        line=dict(color=color, width=1.5),
                        hovertemplate="%{fullData.name}  %{y:.6g}<extra></extra>")
        fig.add_scatter(x=steps, y=rolling_mean(averages, width), meta=width,
                        name=f"{name} · rolling ({width})", mode=mode,
                        line=dict(color=color, width=2.5),
                        hovertemplate="%{fullData.name}  %{y:.6g}<extra></extra>")
    fig.update_layout(
        title="Learning progress", template="plotly_white", hovermode="x unified",
        xaxis_title="Learning steps", yaxis_title="Average reward per step",
        xaxis=dict(tickformat=",d", hoverformat=",d"),
        yaxis=dict(zerolinecolor="#91a2ba", zerolinewidth=1.5),
        showlegend=True, legend=dict(orientation="h", y=-0.18),
    )
    if output is None:
        fig.show(renderer="browser", post_script=_WINDOW_CONTROL)
    else:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() in (".html", ".htm"):
            fig.write_html(output, include_plotlyjs=True, auto_open=False, post_script=_WINDOW_CONTROL)
        else:
            fig.write_image(output, width=1200, height=600)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Reward CSV files or agent directories")
    parser.add_argument("-o", "--output", type=Path, help="Write interactive HTML or a static image")
    parser.add_argument("--rolling-window", type=int, default=DEFAULT_ROLLING_WINDOW,
                        help="Initial trailing average width in reward CSV rows (default: %(default)s)")
    args = parser.parse_args()
    try:
        plot_rewards(args.paths, args.output, rolling_window=args.rolling_window)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
