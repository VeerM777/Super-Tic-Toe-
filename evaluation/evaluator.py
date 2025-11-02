"""Algorithm evaluation and comparison module."""

import time
from typing import List, Dict
from game.game_state import GameState
from algorithms.minimax import MinimaxAlgorithm
from algorithms.mcts import MCTSAlgorithm
from algorithms.neural_mcts import NeuralMCTSAlgorithm
from evaluation.metrics import PerformanceMetrics, MetricsComparison
from utils.config import Config
from utils.logger import algorithm_logger


class AlgorithmEvaluator:
    """Evaluate and compare different algorithms."""

    def __init__(self):
        self.results = {}

    def create_algorithm(self, algorithm_name: str, player: int):
        """Create algorithm instance."""
        config = Config.get_algorithm_config(algorithm_name)

        if algorithm_name == "minimax":
            return MinimaxAlgorithm(player, config)
        elif algorithm_name == "mcts":
            return MCTSAlgorithm(player, config)
        elif algorithm_name == "neural_mcts":
            return NeuralMCTSAlgorithm(player, config)

    def play_game(self, algo1, algo2, verbose: bool = False) -> tuple:
        """
        Play a single game between two algorithms.
        Returns: (winner, metrics1, metrics2)
        """
        game_state = GameState()
        metrics1 = PerformanceMetrics()
        metrics2 = PerformanceMetrics()

        move_count = 0
        max_moves = 81

        while not game_state.board.is_terminal() and move_count < max_moves:
            # Determine current player from board state
            current_player = game_state.board.current_player
            current_algo = algo1 if current_player == 1 else algo2
            current_metrics = metrics1 if current_player == 1 else metrics2

            # Get move
            start_time = time.time()
            move = current_algo.select_move(game_state.board)
            move_time = (time.time() - start_time) * 1000  # Convert to ms

            if move is None:
                algorithm_logger.warning("No valid move returned!")
                break

            # Make move - board tracks current player internally
            board_row, board_col, cell_row, cell_col = move
            success = game_state.board.make_move(
                board_row, board_col, cell_row, cell_col
            )

            if not success:
                algorithm_logger.error(f"Invalid move: {move}")
                break

            # Log metrics
            nodes = getattr(current_algo, "last_nodes_explored", 0)
            current_metrics.add_move(move_time, nodes)

            if verbose:
                print(
                    f"Move {move_count + 1}: Player {current_player} -> {move} "
                    f"({move_time:.1f}ms, {nodes} nodes)"
                )

            move_count += 1

        # Determine winner - use game_winner attribute
        winner = game_state.board.game_winner

        # Record game results
        if winner == 1:
            metrics1.add_game_result("win")
            metrics2.add_game_result("loss")
        elif winner == 2:
            metrics1.add_game_result("loss")
            metrics2.add_game_result("win")
        else:
            metrics1.add_game_result("draw")
            metrics2.add_game_result("draw")

        return winner, metrics1, metrics2

    def compare_algorithms(
        self, algorithms: List[str], games_per_matchup: int = 20
    ) -> Dict:
        """
        Compare multiple algorithms by playing them against each other.
        Returns performance metrics for each algorithm.
        """
        algorithm_logger.info(
            f"Starting comparison: {algorithms} ({games_per_matchup} games per matchup)"
        )

        # Initialize metrics for each algorithm
        all_metrics = {algo: PerformanceMetrics() for algo in algorithms}

        # Store in instance variable for saving
        self.results = all_metrics

        # Play each algorithm against every other algorithm
        for i, algo1_name in enumerate(algorithms):
            for j, algo2_name in enumerate(algorithms):
                if i >= j:  # Skip self-play and duplicate matchups
                    continue

                algorithm_logger.info(f"\n{'='*60}")
                algorithm_logger.info(f"Matchup: {algo1_name} vs {algo2_name}")
                algorithm_logger.info(f"{'='*60}")

                matchup_results = {algo1_name: 0, algo2_name: 0, "draws": 0}

                for game_num in range(games_per_matchup):
                    try:
                        # Alternate who plays first
                        if game_num % 2 == 0:
                            algo1 = self.create_algorithm(algo1_name, player=1)
                            algo2 = self.create_algorithm(algo2_name, player=2)
                            p1_name, p2_name = algo1_name, algo2_name
                        else:
                            algo1 = self.create_algorithm(algo2_name, player=1)
                            algo2 = self.create_algorithm(algo1_name, player=2)
                            p1_name, p2_name = algo2_name, algo1_name

                        # Play game
                        winner, metrics1, metrics2 = self.play_game(
                            algo1, algo2, verbose=False
                        )

                        # Update overall metrics
                        if game_num % 2 == 0:
                            self._merge_metrics(all_metrics[algo1_name], metrics1)
                            self._merge_metrics(all_metrics[algo2_name], metrics2)
                        else:
                            self._merge_metrics(all_metrics[algo2_name], metrics1)
                            self._merge_metrics(all_metrics[algo1_name], metrics2)

                        # Track matchup results
                        if winner == 1:
                            matchup_results[p1_name] += 1
                        elif winner == 2:
                            matchup_results[p2_name] += 1
                        else:
                            matchup_results["draws"] += 1

                        algorithm_logger.info(
                            f"Game {game_num + 1}/{games_per_matchup}: "
                            f"Winner = Player {winner if winner else 'Draw'}"
                        )

                    except Exception as e:
                        algorithm_logger.error(f"Error in game {game_num + 1}: {e}")
                        import traceback

                        algorithm_logger.error(traceback.format_exc())
                        continue

                # Print matchup summary
                algorithm_logger.info(f"\nMatchup Results:")
                algorithm_logger.info(
                    f"  {algo1_name}: {matchup_results[algo1_name]} wins"
                )
                algorithm_logger.info(
                    f"  {algo2_name}: {matchup_results[algo2_name]} wins"
                )
                algorithm_logger.info(f"  Draws: {matchup_results['draws']}")

        # Create comparison report
        comparison = MetricsComparison()
        for algo_name, metrics in all_metrics.items():
            comparison.add_algorithm(algo_name, metrics)

        results = comparison.get_comparison()

        # Print final summary
        algorithm_logger.info(f"\n{'='*60}")
        algorithm_logger.info("FINAL COMPARISON SUMMARY")
        algorithm_logger.info(f"{'='*60}")

        for algo_name, summary in results.items():
            if algo_name == "speedup":
                continue
            algorithm_logger.info(f"\n{algo_name.upper()}:")
            algorithm_logger.info(f"  Average Time: {summary.get('avg_time', 0):.1f}ms")
            algorithm_logger.info(
                f"  Median Time: {summary.get('median_time', 0):.1f}ms"
            )
            algorithm_logger.info(f"  Average Nodes: {summary.get('avg_nodes', 0):.0f}")
            algorithm_logger.info(f"  Total Games: {summary.get('total_games', 0)}")
            algorithm_logger.info(f"  Wins: {summary.get('wins', 0)}")
            algorithm_logger.info(f"  Losses: {summary.get('losses', 0)}")
            algorithm_logger.info(f"  Draws: {summary.get('draws', 0)}")
            algorithm_logger.info(f"  Win Rate: {summary.get('win_rate', 0):.1%}")

        return results

    def _merge_metrics(self, target: PerformanceMetrics, source: PerformanceMetrics):
        """Merge source metrics into target."""
        target.move_times.extend(source.move_times)
        target.nodes_explored.extend(source.nodes_explored)
        target.move_quality.extend(source.move_quality)
        target.wins += source.wins
        target.losses += source.losses
        target.draws += source.draws

    def evaluate_all(self):
        """Evaluate all algorithms against each other."""
        algorithms = ["minimax", "mcts", "neural_mcts"]
        self.compare_algorithms(algorithms, games_per_matchup=10)
