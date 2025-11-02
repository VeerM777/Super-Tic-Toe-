"""Algorithm evaluation and comparison."""

import random
from typing import List, Tuple
from game.board import SuperBoard
from game.game_state import GameState
from evaluation.metrics import PerformanceMetrics, MetricsComparison
from algorithms.base_algorithm import BaseAlgorithm
from utils.logger import algorithm_logger

class AlgorithmEvaluator:
    """Evaluates and compares different AI algorithms."""
    
    def __init__(self):
        self.metrics_comparison = MetricsComparison()
    
    def evaluate_algorithm(self, algorithm: BaseAlgorithm,
                          opponent: BaseAlgorithm,
                          num_games: int = 100) -> PerformanceMetrics:
        """
        Evaluate an algorithm by playing against an opponent.
        
        Args:
            algorithm: The algorithm to evaluate
            opponent: The opponent algorithm
            num_games: Number of games to play
        
        Returns:
            PerformanceMetrics object with collected metrics
        """
        metrics = PerformanceMetrics(algorithm.get_algorithm_name())
        
        for game_num in range(num_games):
            # Alternate who goes first
            if game_num % 2 == 0:
                result = self._play_game(algorithm, opponent, metrics, algorithm_is_first=True)
            else:
                result = self._play_game(algorithm, opponent, metrics, algorithm_is_first=False)
            
            if (game_num + 1) % 10 == 0:
                algorithm_logger.info(
                    f"Completed {game_num + 1}/{num_games} games for {algorithm.get_algorithm_name()}"
                )
        
        return metrics
    
    def _play_game(self, algorithm: BaseAlgorithm, opponent: BaseAlgorithm,
                   metrics: PerformanceMetrics, algorithm_is_first: bool) -> str:
        """
        Play a single game between two algorithms.
        
        Returns: 'win', 'loss', or 'draw' from algorithm's perspective
        """
        board = SuperBoard()
        metrics.start_game()
        move_count = 0
        
        # Determine player assignments
        if algorithm_is_first:
            algorithm.player = 1
            algorithm.opponent = 2
            opponent.player = 2
            opponent.opponent = 1
            current_algo = algorithm
        else:
            algorithm.player = 2
            algorithm.opponent = 1
            opponent.player = 1
            opponent.opponent = 2
            current_algo = opponent
        
        while not board.is_terminal():
            move = current_algo.get_best_move(board)
            if move is None:
                break
            
            board_row, board_col, cell_row, cell_col = move
            board.make_move(board_row, board_col, cell_row, cell_col)
            
            # Record metrics only for the algorithm being evaluated
            if current_algo == algorithm:
                metrics.record_move(
                    current_algo.last_move_time,
                    current_algo.last_nodes_explored
                )
            
            # Switch players
            current_algo = opponent if current_algo == algorithm else algorithm
            move_count += 1
            
            # Safety check to prevent infinite games
            if move_count > 81:
                break
        
        # Determine result
        if board.game_winner == algorithm.player:
            result = 'win'
        elif board.game_winner == algorithm.opponent:
            result = 'loss'
        else:
            result = 'draw'
        
        metrics.record_game_result(result, move_count)
        return result
    
    def compare_algorithms(self, algorithms: List[BaseAlgorithm],
                          games_per_matchup: int = 50):
        """
        Compare multiple algorithms against each other.
        
        Args:
            algorithms: List of algorithms to compare
            games_per_matchup: Number of games per pair
        """
        print(f"\nComparing {len(algorithms)} algorithms...")
        print(f"Games per matchup: {games_per_matchup}\n")
        
        # Evaluate each algorithm against all others
        for i, algo1 in enumerate(algorithms):
            for j, algo2 in enumerate(algorithms):
                if i != j:
                    print(f"Evaluating {algo1.get_algorithm_name()} vs {algo2.get_algorithm_name()}...")
                    metrics = self.evaluate_algorithm(algo1, algo2, games_per_matchup)
                    
                    # Store metrics
                    matchup_name = f"{algo1.get_algorithm_name()} vs {algo2.get_algorithm_name()}"
                    self.metrics_comparison.add_algorithm_metrics(matchup_name, metrics)
                    metrics.print_summary()
        
        # Print final comparison
        self.metrics_comparison.print_comparison()
    
    def evaluate_against_random(self, algorithm: BaseAlgorithm,
                                num_games: int = 100) -> PerformanceMetrics:
        """
        Evaluate algorithm against random play.
        
        Args:
            algorithm: Algorithm to evaluate
            num_games: Number of games to play
        
        Returns:
            PerformanceMetrics object
        """
        from algorithms.minimax import MinimaxAlgorithm
        
        # Create a weak random player (depth 0 minimax)
        random_player = MinimaxAlgorithm(player=2, config={'max_depth': 0})
        
        metrics = self.evaluate_algorithm(algorithm, random_player, num_games)
        return metrics
