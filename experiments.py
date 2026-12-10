"""Run empirical PRM scaling/profiling and optimality-gap experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from shapely.geometry import LineString

from src.core.env import Environment2D
from src.core.graph import NodeGraph
from src.core.prm import PRM2D
from src.core.state import State
from src.evaluate.benchmarking import create_z_corridor_map
from src.samplers.bridge_test import BridgeTestValidStateSampler
from src.samplers.uniform import UniformValidStateSampler
from src.samplers.space_info import SpaceInformation


DEFAULT_NODE_COUNTS = (100, 500, 1000, 5000, 10000)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty results file: {path}")

    with path.open("w", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_sampler(name: str, space_information: SpaceInformation, seed: int):
    if name == "Uniform":
        return UniformValidStateSampler(space_information, seed=seed)
    if name == "Bridge-test":
        return BridgeTestValidStateSampler(space_information, seed=seed)
    raise ValueError(f"Unknown sampler: {name}")


def run_scaling_experiment(
    node_counts: tuple[int, ...],
    runs: int,
    seed: int,
    output_dir: Path,
    k: int = 15,
) -> list[dict]:
    """Measure PRM runtime and its built-in phase timings in obstacle-free 2D."""
    if len(node_counts) < 2 or any(count <= 0 for count in node_counts):
        raise ValueError("Provide at least two positive node counts.")
    if tuple(sorted(set(node_counts))) != node_counts:
        raise ValueError("Node counts must be strictly increasing.")
    if runs <= 0 or k <= 0:
        raise ValueError("Runs and k must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    summary_rows = []

    for node_count in node_counts:
        count_rows = []
        for run_index in range(runs):
            run_seed = seed + run_index
            env = Environment2D(0.0, 20.0, 0.0, 20.0)
            space_information = env.create_space_information()
            planner = PRM2D(
                space_information,
                NodeGraph(),
                State([1.0, 1.0]),
                State([19.0, 19.0]),
                sampler=UniformValidStateSampler(space_information, seed=run_seed),
            )
            path = planner.run(
                sample_num=node_count,
                k=k,
                stop_when_found=False,
            )
            stats = planner.get_stats()
            row = {
                "requested_samples": node_count,
                "actual_nodes_including_start_goal": len(planner.graph.V),
                "run": run_index + 1,
                "seed": run_seed,
                "success": path is not None,
                **stats,
            }
            raw_rows.append(row)
            count_rows.append(row)

        runtimes = [row["total_time"] for row in count_rows]
        summary_rows.append({
            "requested_samples": node_count,
            "mean_total_time": float(np.mean(runtimes)),
            "std_total_time": float(np.std(runtimes)),
            "mean_sampling_time": float(np.mean(
                [row["sampling_time"] for row in count_rows]
            )),
            "mean_edge_connection_time": float(np.mean(
                [row["edge_connection_time"] for row in count_rows]
            )),
            "mean_pathfinding_time": float(np.mean(
                [row["pathfinding_time"] for row in count_rows]
            )),
            "mean_collision_checks": float(np.mean(
                [row["num_collision_checks"] for row in count_rows]
            )),
        })
        print(
            f"N={node_count}: {summary_rows[-1]['mean_total_time']:.3f}s "
            f"(mean over {runs} runs)"
        )

    _write_csv(output_dir / "exp3_profile.csv", raw_rows)
    _write_csv(output_dir / "exp3_scaling.csv", summary_rows)
    _plot_scaling(summary_rows, output_dir)
    _plot_phase_profile(summary_rows, output_dir)
    return summary_rows


def _plot_scaling(summary_rows: list[dict], output_dir: Path) -> None:
    node_counts = np.asarray(
        [row["requested_samples"] for row in summary_rows], dtype=float
    )
    runtimes = np.asarray(
        [row["mean_total_time"] for row in summary_rows], dtype=float
    )
    positive = runtimes > 0
    if np.count_nonzero(positive) < 2:
        raise RuntimeError("At least two positive runtime measurements are needed.")

    fitted_slope = float(np.polyfit(
        np.log(node_counts[positive]), np.log(runtimes[positive]), 1
    )[0])
    n_log_n = node_counts * np.log(node_counts)
    reference = n_log_n * (runtimes[positive][0] / n_log_n[positive][0])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(node_counts, runtimes, "o-", label="Measured mean runtime")
    ax.loglog(node_counts, reference, "--", label=r"Reference $N\log N$")
    ax.set_xlabel("Requested PRM samples (N)")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title(f"PRM scaling (measured log-log slope: {fitted_slope:.2f})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "exp3_runtime_loglog.png", dpi=200)
    plt.close(fig)


def _plot_phase_profile(summary_rows: list[dict], output_dir: Path) -> None:
    node_counts = np.asarray(
        [row["requested_samples"] for row in summary_rows], dtype=float
    )
    sampling = np.asarray(
        [row["mean_sampling_time"] for row in summary_rows], dtype=float
    )
    edge_connection = np.asarray(
        [row["mean_edge_connection_time"] for row in summary_rows], dtype=float
    )
    pathfinding = np.asarray(
        [row["mean_pathfinding_time"] for row in summary_rows], dtype=float
    )
    total = np.asarray(
        [row["mean_total_time"] for row in summary_rows], dtype=float
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.stackplot(
        node_counts,
        sampling,
        edge_connection,
        pathfinding,
        labels=("Sampling", "Edge connection", "Pathfinding"),
        alpha=0.75,
    )
    ax.plot(node_counts, total, "k--o", label="Total runtime")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Requested PRM samples (N)")
    ax.set_ylabel("Mean time (seconds)")
    ax.set_title("PRM phase timings from built-in counters")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "exp3_phase_profile.png", dpi=200)
    plt.close(fig)


def visibility_graph_lower_bound(
    env: Environment2D, start: State, goal: State
) -> tuple[float, list[State]]:
    """Find the exact polygonal-obstacle visibility-graph shortest path.

    Boundary contact is permitted for this reference path. This makes its
    length a lower bound (the infimum) for PRM paths, whose motion checker
    rejects obstacle-boundary contact.
    """
    if not env.is_state_valid(start) or not env.is_state_valid(goal):
        raise ValueError("Visibility-graph start and goal must be valid.")

    coordinates = [tuple(start.values), tuple(goal.values)]
    for obstacle in env.obstacles:
        coordinates.extend(
            tuple(coordinate)
            for coordinate in list(obstacle.exterior.coords)[:-1]
        )

    unique_coordinates = list(dict.fromkeys(coordinates))
    states = [State(coordinate) for coordinate in unique_coordinates]
    valid_indices = [
        index for index, state in enumerate(states) if env.is_state_valid(state)
    ]
    start_index = unique_coordinates.index(tuple(start.values))
    goal_index = unique_coordinates.index(tuple(goal.values))

    visibility_graph = nx.Graph()
    visibility_graph.add_nodes_from(valid_indices)
    for offset, first_index in enumerate(valid_indices):
        for second_index in valid_indices[offset + 1:]:
            segment = LineString([
                states[first_index].values,
                states[second_index].values,
            ])
            if any(
                segment.relate_pattern(obstacle, "T********")
                for obstacle in env.obstacles
            ):
                continue
            visibility_graph.add_edge(
                first_index,
                second_index,
                weight=states[first_index].distance(states[second_index]),
            )

    try:
        path_indices = nx.shortest_path(
            visibility_graph,
            source=start_index,
            target=goal_index,
            weight="weight",
        )
    except nx.NetworkXNoPath as error:
        raise RuntimeError("No visibility path exists between start and goal.") from error

    path = [states[index].copy() for index in path_indices]
    length = sum(first.distance(second) for first, second in zip(path, path[1:]))
    return length, path


def run_optimality_experiment(
    runs: int,
    sample_count: int,
    seed: int,
    output_dir: Path,
    k: int = 10,
) -> list[dict]:
    """Compare Uniform and Bridge-test PRM path lengths to a visibility bound."""
    if runs <= 0 or sample_count <= 0 or k <= 0:
        raise ValueError("Runs, sample_count, and k must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    env, start, goal = create_z_corridor_map(width=1.0, size=10.0)
    lower_bound, _ = visibility_graph_lower_bound(env, start, goal)
    print(f"Visibility-graph reference length: {lower_bound:.4f}")
    raw_rows = []

    for sampler_name in ("Uniform", "Bridge-test"):
        for run_index in range(runs):
            run_seed = seed + run_index
            space_information = env.create_space_information()
            planner = PRM2D(
                space_information,
                NodeGraph(),
                start,
                goal,
                sampler=_make_sampler(sampler_name, space_information, run_seed),
            )
            path = planner.run(
                sample_num=sample_count,
                k=k,
                max_attempts=max(100, sample_count * 50),
            )
            path_length = (
                sum(first.distance(second) for first, second in zip(path, path[1:]))
                if path is not None
                else None
            )
            stats = planner.get_stats()
            raw_rows.append({
                "sampler": sampler_name,
                "run": run_index + 1,
                "seed": run_seed,
                "success": path is not None,
                "sample_budget": sample_count,
                "visibility_lower_bound": lower_bound,
                "path_length": path_length,
                "optimality_gap_percent": (
                    (path_length / lower_bound - 1.0) * 100.0
                    if path_length is not None
                    else None
                ),
                **stats,
            })
            status = (
                f"path={path_length:.3f}, gap={raw_rows[-1]['optimality_gap_percent']:.1f}%"
                if path_length is not None
                else "no path"
            )
            print(f"{sampler_name} run {run_index + 1}/{runs}: {status}")

    summary_rows = []
    for sampler_name in ("Uniform", "Bridge-test"):
        sampler_runs = [row for row in raw_rows if row["sampler"] == sampler_name]
        successful = [row for row in sampler_runs if row["success"]]
        summary_rows.append({
            "sampler": sampler_name,
            "runs": runs,
            "success_rate_percent": len(successful) / runs * 100.0,
            "mean_path_length": (
                float(np.mean([row["path_length"] for row in successful]))
                if successful else None
            ),
            "mean_optimality_gap_percent": (
                float(np.mean([
                    row["optimality_gap_percent"] for row in successful
                ]))
                if successful else None
            ),
            "visibility_lower_bound": lower_bound,
        })

    _write_csv(output_dir / "exp4_runs.csv", raw_rows)
    _write_csv(output_dir / "exp4_summary.csv", summary_rows)
    _plot_optimality_gaps(raw_rows, output_dir)
    return summary_rows


def _plot_optimality_gaps(raw_rows: list[dict], output_dir: Path) -> None:
    sampler_names = ("Uniform", "Bridge-test")
    fig, ax = plt.subplots(figsize=(7, 5))
    plotted = False
    for position, sampler_name in enumerate(sampler_names, start=1):
        gaps = [
            row["optimality_gap_percent"]
            for row in raw_rows
            if row["sampler"] == sampler_name and row["success"]
        ]
        if not gaps:
            continue
        plotted = True
        jitter = np.linspace(-0.08, 0.08, len(gaps))
        ax.scatter(position + jitter, gaps, alpha=0.75, label=sampler_name)
        ax.plot(
            [position - 0.15, position + 0.15],
            [float(np.mean(gaps))] * 2,
            linewidth=2,
        )

    if not plotted:
        ax.text(0.5, 0.5, "No successful paths", ha="center", va="center")
    ax.axhline(0.0, color="black", linewidth=1, linestyle="--")
    ax.set_xticks([1, 2], sampler_names)
    ax.set_ylabel("Optimality gap (%)")
    ax.set_title("PRM path optimality gap vs. visibility-graph lower bound")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "exp4_optimality_gap.png", dpi=200)
    plt.close(fig)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-exp",
        "--experiment",
        choices=("empirical", "optimality", "all"),
        default="all",
        help="Which experiment to run (default: all).",
    )
    parser.add_argument(
        "--nodes",
        type=_positive_int,
        nargs="+",
        default=DEFAULT_NODE_COUNTS,
        help="Increasing PRM sample counts for Empirical Validation experiment.",
    )
    parser.add_argument("--runs", type=_positive_int, default=3)
    parser.add_argument("--samples", type=_positive_int, default=2500)
    parser.add_argument("--k", type=_positive_int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiment_results"),
        help="Directory for CSV results and plots.",
    )
    args = parser.parse_args()

    if args.experiment in ("empirical", "all"):
        run_scaling_experiment(
            tuple(args.nodes),
            args.runs,
            args.seed,
            args.output_dir,
            k=args.k,
        )
    if args.experiment in ("optimality", "all"):
        run_optimality_experiment(
            args.runs,
            args.samples,
            args.seed,
            args.output_dir,
            k=args.k,
        )


if __name__ == "__main__":
    main()
