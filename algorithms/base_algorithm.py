"""Base class for all game-playing algorithms."""

from abc import ABC, abstractmethod
import time
from typing import Tuple, Optional


class BaseAlgorithm(ABC):
    """Abstract base class for game-playing algorithms."""

    def __init__(self, player: int):
        """
        Initialize the algorithm.

        Args:
            player: The player number (1 or 2) that this algorithm is playing as
        """
        self.player = player
        self.opponent = 3 - player
        self.last_move_time = 0.0
        self.last_nodes_explored = 0

    @abstractmethod
    def get_algorithm_name(self) -> str:
        """Return the name of the algorithm."""
        pass

    @abstractmethod
    def select_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """
        Select the best move for the current board state.

        Args:
            board_state: Current state of the game board

        Returns:
            A tuple (board_row, board_col, cell_row, cell_col) representing the move,
            or None if no valid move is available
        """
        pass

    def _record_metrics(self, start_time: float, nodes_explored: int):
        """Record performance metrics for the last move."""
        self.last_move_time = time.time() - start_time
        self.last_nodes_explored = nodes_explored
