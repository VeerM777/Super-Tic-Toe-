"""Minimax algorithm with Alpha-Beta pruning implementation."""

import time
from typing import Tuple, Optional
from .base_algorithm import BaseAlgorithm
from game.rules import GameRules
from utils.logger import algorithm_logger


class MinimaxAlgorithm(BaseAlgorithm):
    """Minimax algorithm with alpha-beta pruning."""

    def __init__(self, player: int, config: dict = None):
        super().__init__(player)

        # Use config or defaults
        if config is None:
            config = {}

        self.max_depth = config.get("max_depth", 3)
        self.use_alpha_beta = config.get("use_alpha_beta", True)
        self.time_limit = config.get("time_limit", 5.0)
        self.nodes_explored = 0

    def get_algorithm_name(self) -> str:
        return "Minimax with Alpha-Beta Pruning"

    def select_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """Find the best move using minimax algorithm."""
        return self.get_best_move(board_state)

    def get_best_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """Find the best move using minimax algorithm."""
        start_time = time.time()
        self.nodes_explored = 0

        valid_moves = board_state.get_valid_moves()
        if not valid_moves:
            return None

        # Get strategic move ordering
        ordered_moves = GameRules.get_strategic_moves(board_state)

        best_move = None
        best_score = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for move in ordered_moves:
            # Make move on a copy
            board_copy = board_state.copy()
            board_row, board_col, cell_row, cell_col = move
            board_copy.make_move(board_row, board_col, cell_row, cell_col)

            # Evaluate move
            score = self._minimax(board_copy, self.max_depth - 1, False, alpha, beta)

            if score > best_score:
                best_score = score
                best_move = move

            # Update alpha
            if self.use_alpha_beta:
                alpha = max(alpha, best_score)

        self._record_metrics(start_time, self.nodes_explored)
        self.last_nodes_explored = self.nodes_explored
        algorithm_logger.info(
            f"Minimax selected move {best_move} with score {best_score}, "
            f"explored {self.nodes_explored} nodes in {self.last_move_time:.3f}s"
        )

        return best_move

    def _minimax(
        self, board_state, depth: int, is_maximizing: bool, alpha: float, beta: float
    ) -> float:
        """
        Minimax recursive function with alpha-beta pruning.

        Args:
            board_state: Current board state
            depth: Remaining search depth
            is_maximizing: True if maximizing player's turn
            alpha: Alpha value for pruning
            beta: Beta value for pruning

        Returns:
            Evaluation score of the position
        """
        self.nodes_explored += 1

        # Terminal state check
        if board_state.is_terminal():
            return self._evaluate_terminal(board_state)

        # Depth limit reached
        if depth == 0:
            return GameRules.evaluate_position(board_state, self.player)

        valid_moves = board_state.get_valid_moves()
        if not valid_moves:
            return 0

        if is_maximizing:
            max_eval = float("-inf")
            for move in valid_moves:
                board_copy = board_state.copy()
                board_row, board_col, cell_row, cell_col = move
                board_copy.make_move(board_row, board_col, cell_row, cell_col)

                eval_score = self._minimax(board_copy, depth - 1, False, alpha, beta)
                max_eval = max(max_eval, eval_score)

                if self.use_alpha_beta:
                    alpha = max(alpha, eval_score)
                    if beta <= alpha:
                        break  # Beta cutoff

            return max_eval
        else:
            min_eval = float("inf")
            for move in valid_moves:
                board_copy = board_state.copy()
                board_row, board_col, cell_row, cell_col = move
                board_copy.make_move(board_row, board_col, cell_row, cell_col)

                eval_score = self._minimax(board_copy, depth - 1, True, alpha, beta)
                min_eval = min(min_eval, eval_score)

                if self.use_alpha_beta:
                    beta = min(beta, eval_score)
                    if beta <= alpha:
                        break  # Alpha cutoff

            return min_eval

    def _evaluate_terminal(self, board_state) -> float:
        """Evaluate terminal board states."""
        winner = board_state.game_winner
        if winner == self.player:
            return 1000
        elif winner == 3 - self.player:
            return -1000
        else:
            return 0  # Draw
