"""Compare shared-information cooperative runs across search configurations."""

import argparse
import os

import matplotlib.pyplot as plt

from cooperative_simulation import CooperativeSimulation
from environment import load_environment
from pathfinding import ALGORITHMS, HEURISTICS

ALGORITHM_NAMES = tuple(
    name for name in ALGORITHMS if name != "Generative AI"
)
HEURISTIC_NAMES = tuple(HEURISTICS)


def run_simulation(env, algorithm, heuristic, weight, sensor_radius, max_ticks):
    """
    Runs a shared-information cooperative simulation with the given parameters.
    """

    sim = CooperativeSimulation(
        env,
        algorithm=algorithm,
        heuristic=heuristic,
        weight=weight,
        sensor_radius=sensor_radius,
        share_maps=True,
    )
    for _ in range(max_ticks):
        if sim.done or sim.stalled:
            break
        sim.step()

    metrics = sim.metrics
    metrics["success_rate"] = metrics["arrived"] / env.num_robots
    metrics["stalled"] = sim.stalled
    return metrics


def plot_results(results, output=None, show=True):
    """
    Plots results of simulations across algorithms and heuristics.
    AI disclosure: ChatGPT was used to debug and develop subplots.
    """
    metric_specs = [
        ("messages", "Map messages", "messages", 1),
        ("cells_shared", "Map cells shared", "cells", 1),
        ("wait_ticks", "Waits", "robot-ticks", 1),
        ("planning_ms", "Planning time", "ms", 1),
        ("known_cells", "Known cells at finish", "cells", 1),
    ]
    labels = [result["label"] for result in results]
    figure_width = max(16, min(32, len(labels) * 0.45))
    fig, axes = plt.subplots(3, 2, figsize=(figure_width, 11))

    for ax, (key, title, ylabel, scale) in zip(axes.flat, metric_specs):
        values = [result[key] * scale for result in results]
        bars = ax.bar(range(len(labels)), values, color="#4c9f70")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
        if key == "success_rate":
            ax.set_ylim(0, 105)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.1f}" if isinstance(value, float) else str(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes.flat[-1].set_visible(False)
    fig.suptitle("Shared-information cooperative simulation metrics")
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    """
    Executed when script is run directly. Parses command-line arguments, runs simulations, and plots results.
    """
    parser = argparse.ArgumentParser(
        description="Compare cooperative runs across algorithms and heuristics."
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        default=[os.path.join("maps", "example.txt")],
        help="one or more environment map files",
    )
    parser.add_argument("--robots", type=int, help="number of robots to simulate")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHM_NAMES,
        default=ALGORITHM_NAMES,
        help="algorithms to compare (defaults to all except Generative AI)",
    )
    parser.add_argument(
        "--heuristics",
        nargs="+",
        choices=HEURISTIC_NAMES,
        default=HEURISTIC_NAMES,
        help="heuristics to compare (defaults to all)",
    )
    parser.add_argument("--weight", type=float, default=1.5)
    parser.add_argument("--sensor-radius", type=int, default=2)
    parser.add_argument("--max-ticks", type=int, default=10000)
    parser.add_argument("--output", help="optional path to save the chart")
    parser.add_argument("--no-show", action="store_true", help="save/print without opening a window")
    args = parser.parse_args()

    if args.max_ticks < 1:
        parser.error("--max-ticks must be at least 1")
    if args.sensor_radius < 1:
        parser.error("--sensor-radius must be at least 1")
    if args.robots is not None and args.robots < 1:
        parser.error("--robots must be at least 1")
    if "Weighted A*" in args.algorithms and not 1 <= args.weight <= 2:
        parser.error("--weight must be between 1 and 2 for Weighted A*")

    results = []
    for map_path in args.maps:
        env = load_environment(map_path)
        if args.robots is not None:
            try:
                env = env.with_robots(args.robots)
            except ValueError as exc:
                parser.error(str(exc))

        map_name = env.name or os.path.basename(map_path)
        for algorithm in args.algorithms:
            for heuristic in args.heuristics:
                metrics = run_simulation(
                    env, algorithm, heuristic, args.weight,
                    args.sensor_radius, args.max_ticks,
                )
                metrics["label"] = f"{algorithm} + {heuristic}"
                results.append(metrics)
                status = "arrived" if metrics["success_rate"] == 1 else (
                    "stalled" if metrics["stalled"] else "tick limit"
                )
                print(
                    f"{metrics['label']}: {status}; "
                    f"arrivals={metrics['arrived']}/{env.num_robots}, "
                    f"ticks={metrics['ticks']}, moves={metrics['total_moves']}, "
                    f"messages={metrics['messages']}, "
                    f"cells_shared={metrics['cells_shared']}, "
                    f"wait_ticks={metrics['wait_ticks']}"
                )

    plot_results(results, args.output, show=not args.no_show)


if __name__ == "__main__":
    main()
