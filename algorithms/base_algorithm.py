"""Base class for AI algorithms."""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import time

class BaseAlgorithm(ABC):
    """Abstract base class for game-playing algorithms."""
    
    def __init__(self, player: int, config: dict = None):
        self.player = player
        self.opponent = 3 - player
        self.config = config or {}
        self.last_move_time = 0
        self.last_nodes_explored = 0
    
    @abstractmethod
    def get_best_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """
        Get the best move for the current board state.
        Returns: (board_row, board_col, cell_row, cell_col) or None
        """
        pass
    
    def _record_metrics(self, start_time: float, nodes: int):
        """Record performance metrics for the last move."""
        self.last_move_time = time.time() - start_time
        self.last_nodes_explored = nodes
    
    @abstractmethod
    def get_algorithm_name(self) -> str:
        """Return the name of the algorithm."""
        pass
    
    def reset(self):
        """Reset algorithm state if needed."""
        self.last_move_time = 0
        self.last_nodes_explored = 0
