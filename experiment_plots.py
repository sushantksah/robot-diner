"""
experiment_plots.py - turns the CSVs written by environment_experiments.py into
PNG charts for report sections 4.2 (communication) and 4.3 (environment complexity).

Colour rules (dataviz skill): blue = map sharing ON, orange = sharing OFF, always.
One y-scale per chart (no dual axes); each metric gets its own small panel.
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"  # validated reference palette
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})


def read(out_dir, name):
    """Load a CSV, turning numeric-looking strings into numbers."""
    rows = []
    with open(os.path.join(out_dir, name)) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v in ("True", "False"):
                    r[k] = (v == "True")
                else:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            rows.append(r)
    return rows


def avg(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=160)
    plt.close(fig)


def plot_size(size, out_dir):
    """4.3: how cost grows with map size (4 robots, shipped/generated restaurants)."""
    labels = [r["map"] for r in size]
    panels = [("nodes_expanded", "A* nodes expanded\n(one robot, full map known)"),
              ("ticks", "Ticks until all 4 robots arrive"),
              ("messages", "Map-sharing messages")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (key, title) in zip(axes, panels):
        vals = [r[key] for r in size]
        bars = ax.bar(labels, vals, color=BLUE, width=0.6)
        ax.bar_label(bars, fmt="%d", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    save(fig, out_dir, "fig_size.png")


def plot_density(density, out_dir):
    """4.3: effect of obstacle density (mean over 20 random maps per level)."""
    levels = sorted({r["density"] for r in density})
    panels = [("detour", "Path length vs straight-line\n(detour factor)"),
              ("ticks", "Ticks to finish"),
              ("wait_ticks", "Robot-ticks spent waiting"),
              ("replans", "Replans")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (key, title) in zip(axes, panels):
        ys = [avg(r[key] for r in density if r["density"] == d) for d in levels]
        ax.plot(levels, ys, color=BLUE, lw=2, marker="o", ms=6)
        for x, y in zip(levels, ys):
            ax.annotate(f"{y:.2f}" if key == "detour" else f"{y:.1f}", (x, y),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("obstacle density")
        ax.set_xticks(levels)
        ax.margins(y=0.2)
    save(fig, out_dir, "fig_density.png")


def plot_robots(robots, out_dir):
    """4.3: more robots on the same map."""
    maps = []
    for r in robots:
        if r["map"] not in maps:
            maps.append(r["map"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in ((axes[0], "ticks", "Ticks to finish"),
                           (axes[1], "wait_ticks", "Robot-ticks spent waiting")):
        w = 0.8 / len(maps)
        shades = ["#9cc5f2", "#5a9fe8", BLUE]  # one hue, light -> dark = bigger map
        for i, m in enumerate(maps):
            rs = [r for r in robots if r["map"] == m]
            xs = [r["robots"] + (i - 1) * w for r in rs]
            ax.bar(xs, [r[key] for r in rs], width=w - 0.04, color=shades[i], label=m)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("number of robots")
        ax.set_title(title, fontsize=10)
    axes[0].legend(title="map", fontsize=8, frameon=False)
    save(fig, out_dir, "fig_robots.png")


def plot_sharing(sharing, out_dir):
    """4.2: sharing ON vs OFF. Left: restaurants (one run each). Right: random maps (mean of 20)."""
    rest = [r for r in sharing if r["group"] == "restaurant"]
    keys = [(r["map"], int(r["robots"])) for r in rest if r["sharing"]]
    on = [next(r["ticks"] for r in rest if r["map"] == m and int(r["robots"]) == n and r["sharing"]) for m, n in keys]
    off = [next(r["ticks"] for r in rest if r["map"] == m and int(r["robots"]) == n and not r["sharing"]) for m, n in keys]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    xs = range(len(keys))
    ax.bar([x - 0.2 for x in xs], on, 0.38, color=BLUE, label="sharing ON")
    ax.bar([x + 0.2 for x in xs], off, 0.38, color=ORANGE, label="sharing OFF")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{m}\n{n} robots" for m, n in keys], fontsize=7)
    ax.set_ylabel("ticks to finish (lower = better)")
    ax.set_title("Restaurant maps: one run each", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    dens = sorted({r["map"] for r in sharing if r["group"] != "restaurant"})
    ax.set_title("Random 20x30 maps: mean of 20", fontsize=10)
    for i, d in enumerate(dens):
        for j, (flag, col) in enumerate(((True, BLUE), (False, ORANGE))):
            v = avg(r["ticks"] for r in sharing if r["map"] == d and r["sharing"] == flag)
            ax.bar(i + (j - 0.5) * 0.38, v, 0.36, color=col)
            ax.text(i + (j - 0.5) * 0.38, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(dens)))
    ax.set_xticklabels(dens, fontsize=8)
    save(fig, out_dir, "fig_sharing.png")


def plot_sensor(sensor, out_dir):
    """4.2: sensor radius sweep, mean over 20 random maps."""
    radii = sorted({r["radius"] for r in sensor})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in ((axes[0], "ticks", "Ticks to finish (mean of 20 maps)"),
                           (axes[1], "replans", "Replans (mean of 20 maps)")):
        for flag, col, name in ((True, BLUE, "sharing ON"), (False, ORANGE, "sharing OFF")):
            ys = [avg(r[key] for r in sensor if r["radius"] == rad and r["sharing"] == flag) for rad in radii]
            ax.plot(radii, ys, color=col, lw=2, marker="o", label=name)
        ax.set_xlabel("sensor radius (cells)")
        ax.set_title(title, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out_dir, "fig_sensor.png")


def make_all_plots(size, density, robots, sharing, sensor, out_dir):
    """Called by environment_experiments.py; rows are lists of dicts (same as the CSVs)."""
    # round-trip through the CSVs so numbers/booleans have consistent types
    plot_size(read(out_dir, "size.csv"), out_dir)
    plot_density(read(out_dir, "density.csv"), out_dir)
    plot_robots(read(out_dir, "robots.csv"), out_dir)
    plot_sharing(read(out_dir, "sharing.csv"), out_dir)
    plot_sensor(read(out_dir, "sensor.csv"), out_dir)
    print("wrote fig_*.png")


if __name__ == "__main__":
    d = "results"
    make_all_plots(None, None, None, None, None, d)
