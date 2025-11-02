"""Performance metrics tracking for algorithm comparison."""

import json
import time
import os
import statistics
from pathlib import Path
from typing import Dict, List
from utils.logger import algorithm_logger


class PerformanceMetrics:
    """Single algorithm performance metrics."""

    def __init__(self):
        self.move_times = []
        self.nodes_explored = []
        self.move_quality = []
        self.wins = 0
        self.losses = 0
        self.draws = 0

    def add_move(self, time: float, nodes: int, quality: float = None):
        """Add a single move's metrics."""
        self.move_times.append(time)
        self.nodes_explored.append(nodes)
        if quality is not None:
            self.move_quality.append(quality)

    def add_game_result(self, result: str):
        """Add game result: 'win', 'loss', or 'draw'."""
        if result == "win":
            self.wins += 1
        elif result == "loss":
            self.losses += 1
        else:
            self.draws += 1

    def get_summary(self) -> Dict:
        """Get performance summary."""
        total_games = self.wins + self.losses + self.draws

        summary = {
            "avg_time": statistics.mean(self.move_times) if self.move_times else 0,
            "median_time": statistics.median(self.move_times) if self.move_times else 0,
            "std_time": (
                statistics.stdev(self.move_times) if len(self.move_times) > 1 else 0
            ),
            "avg_nodes": (
                statistics.mean(self.nodes_explored) if self.nodes_explored else 0
            ),
            "median_nodes": (
                statistics.median(self.nodes_explored) if self.nodes_explored else 0
            ),
            "total_moves": len(self.move_times),
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "total_games": total_games,
            "win_rate": self.wins / total_games if total_games > 0 else 0,
        }

        if self.move_times and self.nodes_explored:
            valid_pairs = [
                (t, n) for t, n in zip(self.move_times, self.nodes_explored) if n > 0
            ]
            if valid_pairs:
                summary["time_per_node"] = statistics.mean(
                    [t / n for t, n in valid_pairs]
                )

        return summary


class MetricsComparison:
    """Compare metrics between algorithms."""

    def __init__(self):
        self.algorithms = {}

    def add_algorithm(self, name: str, metrics: PerformanceMetrics):
        """Add algorithm metrics."""
        self.algorithms[name] = metrics

    def get_comparison(self) -> Dict:
        """Generate comparison report."""
        comparison = {}

        for algo_name, metrics in self.algorithms.items():
            summary = metrics.get_summary()

            # Ensure we have data to report
            if not summary:
                summary = {
                    "avg_time": 0.0,
                    "median_time": 0.0,
                    "avg_nodes": 0,
                    "total_games": 0,
                    "wins": 0,
                    "losses": 0,
                    "draws": 0,
                    "win_rate": 0.0,
                }

            comparison[algo_name] = summary

        # Add speedup comparisons if we have data
        if all(comparison.values()):
            minimax_time = comparison.get("minimax", {}).get("avg_time", 1.0)
            mcts_time = comparison.get("mcts", {}).get("avg_time", 1.0)
            neural_time = comparison.get("neural_mcts", {}).get("avg_time", 1.0)

            if minimax_time > 0 and mcts_time > 0 and neural_time > 0:
                comparison["speedup"] = {
                    "mcts_vs_minimax": minimax_time / mcts_time if mcts_time > 0 else 0,
                    "neural_vs_minimax": (
                        minimax_time / neural_time if neural_time > 0 else 0
                    ),
                    "neural_vs_mcts": mcts_time / neural_time if neural_time > 0 else 0,
                }

        return comparison

    def save_report(self, filename: str = None) -> str:
        """Save performance report to JSON file."""
        if filename is None:
            timestamp = int(time.time())
            filename = f"logs/metrics/performance_report_{timestamp}.json"

        # Ensure directory exists
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        # Get comparison data
        comparison_data = self.get_comparison()

        # Prepare report with raw data
        report = {
            "summary": comparison_data,
            "raw_data": {
                algo: {
                    "move_times": metrics.move_times,
                    "nodes_explored": metrics.nodes_explored,
                    "wins": metrics.wins,
                    "losses": metrics.losses,
                    "draws": metrics.draws,
                }
                for algo, metrics in self.algorithms.items()
            },
            "timestamp": time.time(),
        }

        with open(filename, "w") as f:
            json.dump(report, f, indent=2)

        algorithm_logger.info(f"Performance report saved to {filename}")
        return filename


class PerformanceTracker:
    """Track and compare algorithm performance metrics."""

    def __init__(self, log_dir: str = "logs/metrics"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = {"minimax": [], "mcts": [], "neural_mcts": []}

    def log_move(
        self,
        algorithm: str,
        move_time: float,
        nodes_explored: int,
        move_quality: float = None,
    ):
        """Log a single move's performance."""
        self.metrics[algorithm].append(
            {
                "time": move_time,
                "nodes": nodes_explored,
                "quality": move_quality,
                "timestamp": time.time(),
            }
        )

    def get_summary(self, algorithm: str) -> Dict:
        """Get performance summary for an algorithm."""
        if not self.metrics[algorithm]:
            return {}

        times = [m["time"] for m in self.metrics[algorithm]]
        nodes = [m["nodes"] for m in self.metrics[algorithm]]

        return {
            "avg_time": statistics.mean(times),
            "median_time": statistics.median(times),
            "std_time": statistics.stdev(times) if len(times) > 1 else 0,
            "avg_nodes": statistics.mean(nodes),
            "median_nodes": statistics.median(nodes),
            "total_moves": len(times),
            "time_per_node": statistics.mean(
                [t / n for t, n in zip(times, nodes) if n > 0]
            ),
        }

    def compare_algorithms(self) -> Dict:
        """Compare all algorithms."""
        comparison = {}
        for algo in self.metrics.keys():
            comparison[algo] = self.get_summary(algo)

        # Add efficiency metrics
        if all(comparison.values()):
            minimax_time = comparison["minimax"]["avg_time"]
            comparison["speedup"] = {
                "mcts_vs_minimax": minimax_time / comparison["mcts"]["avg_time"],
                "neural_vs_minimax": minimax_time
                / comparison["neural_mcts"]["avg_time"],
                "neural_vs_mcts": comparison["mcts"]["avg_time"]
                / comparison["neural_mcts"]["avg_time"],
            }

        return comparison

    def save_report(self, filename: str = None):
        """Save performance report to JSON file."""
        if filename is None:
            timestamp = int(time.time())
            filename = f"logs/metrics/performance_report_{timestamp}.json"

        # Ensure directory exists
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        # Get comparison data
        comparison_data = self.get_comparison()

        # Prepare report with raw data
        report = {
            "summary": comparison_data,
            "raw_data": {
                algo: {
                    "move_times": metrics.move_times,
                    "nodes_explored": metrics.nodes_explored,
                    "wins": metrics.wins,
                    "losses": metrics.losses,
                    "draws": metrics.draws,
                }
                for algo, metrics in self.algorithms.items()
            },
            "timestamp": time.time(),
        }

        with open(filename, "w") as f:
            json.dump(report, f, indent=2)

        return filename
