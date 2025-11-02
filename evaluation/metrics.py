"""Performance metrics collection and analysis."""

import time
import json
import numpy as np
from typing import List, Dict
from datetime import datetime
from utils.config import Config

class PerformanceMetrics:
    """Collects and analyzes performance metrics for algorithms."""
    
    def __init__(self, algorithm_name: str):
        self.algorithm_name = algorithm_name
        self.move_times = []
        self.nodes_explored = []
        self.move_quality_scores = []
        self.game_results = []  # List of (result, moves_count)
        self.memory_usage = []
        self.start_time = None
    
    def start_game(self):
        """Mark the start of a game."""
        self.start_time = time.time()
    
    def record_move(self, move_time: float, nodes: int, quality_score: float = None):
        """Record metrics for a single move."""
        self.move_times.append(move_time)
        self.nodes_explored.append(nodes)
        if quality_score is not None:
            self.move_quality_scores.append(quality_score)
    
    def record_game_result(self, result: str, moves_count: int):
        """
        Record the result of a game.
        result: 'win', 'loss', 'draw'
        """
        self.game_results.append((result, moves_count))
    
    def get_statistics(self) -> Dict:
        """Calculate and return statistics."""
        stats = {
            'algorithm': self.algorithm_name,
            'total_moves': len(self.move_times),
            'total_games': len(self.game_results),
        }
        
        # Move time statistics
        if self.move_times:
            stats['avg_move_time'] = np.mean(self.move_times)
            stats['median_move_time'] = np.median(self.move_times)
            stats['min_move_time'] = np.min(self.move_times)
            stats['max_move_time'] = np.max(self.move_times)
            stats['std_move_time'] = np.std(self.move_times)
        
        # Nodes explored statistics
        if self.nodes_explored:
            stats['avg_nodes_explored'] = np.mean(self.nodes_explored)
            stats['median_nodes_explored'] = np.median(self.nodes_explored)
            stats['total_nodes_explored'] = np.sum(self.nodes_explored)
        
        # Move quality statistics
        if self.move_quality_scores:
            stats['avg_move_quality'] = np.mean(self.move_quality_scores)
            stats['std_move_quality'] = np.std(self.move_quality_scores)
        
        # Game result statistics
        if self.game_results:
            wins = sum(1 for r, _ in self.game_results if r == 'win')
            losses = sum(1 for r, _ in self.game_results if r == 'loss')
            draws = sum(1 for r, _ in self.game_results if r == 'draw')
            
            stats['wins'] = wins
            stats['losses'] = losses
            stats['draws'] = draws
            stats['win_rate'] = wins / len(self.game_results)
            stats['loss_rate'] = losses / len(self.game_results)
            stats['draw_rate'] = draws / len(self.game_results)
            
            game_lengths = [m for _, m in self.game_results]
            stats['avg_game_length'] = np.mean(game_lengths)
        
        return stats
    
    def save_to_file(self, filename: str = None):
        """Save metrics to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{Config.METRICS_LOG_PATH}{self.algorithm_name}_{timestamp}.json"
        
        stats = self.get_statistics()
        stats['raw_data'] = {
            'move_times': self.move_times,
            'nodes_explored': self.nodes_explored,
            'move_quality_scores': self.move_quality_scores,
            'game_results': self.game_results
        }
        
        with open(filename, 'w') as f:
            json.dump(stats, f, indent=2)
    
    def print_summary(self):
        """Print a summary of the metrics."""
        stats = self.get_statistics()
        print(f"\n{'='*50}")
        print(f"Performance Metrics: {self.algorithm_name}")
        print(f"{'='*50}")
        
        if 'total_games' in stats:
            print(f"Total Games: {stats['total_games']}")
            print(f"Win Rate: {stats.get('win_rate', 0):.2%}")
            print(f"Loss Rate: {stats.get('loss_rate', 0):.2%}")
            print(f"Draw Rate: {stats.get('draw_rate', 0):.2%}")
        
        if 'avg_move_time' in stats:
            print(f"\nAverage Move Time: {stats['avg_move_time']:.4f}s")
            print(f"Median Move Time: {stats['median_move_time']:.4f}s")
        
        if 'avg_nodes_explored' in stats:
            print(f"\nAverage Nodes Explored: {stats['avg_nodes_explored']:.0f}")
            print(f"Total Nodes Explored: {stats['total_nodes_explored']:.0f}")
        
        print(f"{'='*50}\n")


class MetricsComparison:
    """Compare metrics between multiple algorithms."""
    
    def __init__(self):
        self.algorithms_metrics = {}
    
    def add_algorithm_metrics(self, algorithm_name: str, metrics: PerformanceMetrics):
        """Add metrics for an algorithm."""
        self.algorithms_metrics[algorithm_name] = metrics
    
    def compare(self) -> Dict:
        """Generate comparison between algorithms."""
        comparison = {}
        
        for name, metrics in self.algorithms_metrics.items():
            comparison[name] = metrics.get_statistics()
        
        return comparison
    
    def print_comparison(self):
        """Print comparison table."""
        comparison = self.compare()
        
        print(f"\n{'='*80}")
        print(f"Algorithm Comparison")
        print(f"{'='*80}")
        
        # Print header
        algorithms = list(comparison.keys())
        print(f"{'Metric':<30}", end='')
        for algo in algorithms:
            print(f"{algo:<25}", end='')
        print()
        print('-' * 80)
        
        # Print metrics
        metrics_to_compare = [
            ('win_rate', 'Win Rate', lambda x: f"{x:.2%}"),
            ('avg_move_time', 'Avg Move Time (s)', lambda x: f"{x:.4f}"),
            ('avg_nodes_explored', 'Avg Nodes', lambda x: f"{x:.0f}"),
            ('avg_game_length', 'Avg Game Length', lambda x: f"{x:.1f}"),
        ]
        
        for key, label, formatter in metrics_to_compare:
            print(f"{label:<30}", end='')
            for algo in algorithms:
                value = comparison[algo].get(key, 'N/A')
                if value != 'N/A':
                    print(f"{formatter(value):<25}", end='')
                else:
                    print(f"{'N/A':<25}", end='')
            print()
        
        print(f"{'='*80}\n")
