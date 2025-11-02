"""Game state management for Super Tic Tac Toe."""

from typing import Optional, Tuple, List
from .board import SuperBoard
from utils.logger import game_logger

class GameState:
    """Manages the game state and provides high-level game operations."""
    
    def __init__(self):
        self.board = SuperBoard()
        self.algorithm_name = 'minimax'
        self.ai_player = 2  # AI plays as O
        self.human_player = 1  # Human plays as X
        self.move_times = []
        self.nodes_explored = []
    
    def reset(self):
        """Reset the game to initial state."""
        self.board = SuperBoard()
        self.move_times = []
        self.nodes_explored = []
        game_logger.info("Game reset")
    
    def make_human_move(self, board_row: int, board_col: int,
                        cell_row: int, cell_col: int) -> bool:
        """Process a human player's move."""
        if self.board.current_player != self.human_player:
            game_logger.warning("Not human player's turn")
            return False
        
        success = self.board.make_move(board_row, board_col, cell_row, cell_col)
        if success:
            game_logger.info(f"Human move: ({board_row},{board_col},{cell_row},{cell_col})")
        else:
            game_logger.warning(f"Invalid human move: ({board_row},{board_col},{cell_row},{cell_col})")
        return success
    
    def make_ai_move(self, algorithm) -> Optional[Tuple[int, int, int, int]]:
        """Process an AI player's move using the specified algorithm."""
        if self.board.current_player != self.ai_player:
            game_logger.warning("Not AI player's turn")
            return None
        
        if self.board.is_terminal():
            game_logger.info("Game is terminal, no AI move needed")
            return None
        
        # Get move from algorithm
        move = algorithm.get_best_move(self.board)
        if move is None:
            game_logger.error("Algorithm returned no move")
            return None
        
        board_row, board_col, cell_row, cell_col = move
        success = self.board.make_move(board_row, board_col, cell_row, cell_col)
        
        if success:
            game_logger.info(f"AI move: {move}")
            # Record metrics
            if hasattr(algorithm, 'last_move_time'):
                self.move_times.append(algorithm.last_move_time)
            if hasattr(algorithm, 'last_nodes_explored'):
                self.nodes_explored.append(algorithm.last_nodes_explored)
        else:
            game_logger.error(f"Invalid AI move: {move}")
        
        return move if success else None
    
    def get_game_status(self) -> dict:
        """Get current game status."""
        return {
            'isTerminal': self.board.is_terminal(),
            'winner': self.board.game_winner,
            'currentPlayer': self.board.current_player,
            'moveCount': len(self.board.move_history),
            'averageMoveTime': sum(self.move_times) / len(self.move_times) if self.move_times else 0,
            'totalNodesExplored': sum(self.nodes_explored)
        }
    
    def get_board_state(self) -> dict:
        """Get current board state."""
        return self.board.to_dict()
