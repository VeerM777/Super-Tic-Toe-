"""Board representation and manipulation for Super Tic Tac Toe."""

import numpy as np
from typing import List, Tuple, Optional

class LocalBoard:
    """Represents a single 3x3 tic-tac-toe board."""
    
    def __init__(self):
        self.cells = np.zeros((3, 3), dtype=int)  # 0: empty, 1: X, 2: O
        self.winner = 0  # 0: ongoing, 1: X won, 2: O won, 3: draw
    
    def make_move(self, row: int, col: int, player: int) -> bool:
        """Make a move on the local board."""
        if self.cells[row][col] == 0 and self.winner == 0:
            self.cells[row][col] = player
            self._check_winner()
            return True
        return False
    
    def _check_winner(self):
        """Check if there's a winner on this local board."""
        # Check rows
        for row in range(3):
            if self.cells[row][0] != 0 and \
               self.cells[row][0] == self.cells[row][1] == self.cells[row][2]:
                self.winner = self.cells[row][0]
                return
        
        # Check columns
        for col in range(3):
            if self.cells[0][col] != 0 and \
               self.cells[0][col] == self.cells[1][col] == self.cells[2][col]:
                self.winner = self.cells[0][col]
                return
        
        # Check diagonals
        if self.cells[0][0] != 0 and \
           self.cells[0][0] == self.cells[1][1] == self.cells[2][2]:
            self.winner = self.cells[0][0]
            return
        
        if self.cells[0][2] != 0 and \
           self.cells[0][2] == self.cells[1][1] == self.cells[2][0]:
            self.winner = self.cells[0][2]
            return
        
        # Check for draw
        if np.all(self.cells != 0):
            self.winner = 3
    
    def is_full(self) -> bool:
        """Check if the local board is full."""
        return np.all(self.cells != 0) or self.winner != 0
    
    def get_valid_moves(self) -> List[Tuple[int, int]]:
        """Get all valid moves on this local board."""
        if self.winner != 0:
            return []
        moves = []
        for row in range(3):
            for col in range(3):
                if self.cells[row][col] == 0:
                    moves.append((row, col))
        return moves
    
    def copy(self):
        """Create a deep copy of this local board."""
        new_board = LocalBoard()
        new_board.cells = self.cells.copy()
        new_board.winner = self.winner
        return new_board
    
    def to_array(self) -> np.ndarray:
        """Convert board to numpy array."""
        return self.cells.copy()


class SuperBoard:
    """Represents the full Super Tic Tac Toe game board."""
    
    def __init__(self):
        self.local_boards = [[LocalBoard() for _ in range(3)] for _ in range(3)]
        self.meta_board = np.zeros((3, 3), dtype=int)
        self.active_board = None  # None means any board can be played
        self.current_player = 1  # 1: X, 2: O
        self.game_winner = 0
        self.move_history = []
    
    def make_move(self, board_row: int, board_col: int, 
                   cell_row: int, cell_col: int) -> bool:
        """Make a move on the super board."""
        # Check if move is valid
        if not self._is_valid_move(board_row, board_col, cell_row, cell_col):
            return False
        
        # Make the move
        local_board = self.local_boards[board_row][board_col]
        local_board.make_move(cell_row, cell_col, self.current_player)
        
        # Update meta board if local board has a winner
        if local_board.winner in [1, 2]:
            self.meta_board[board_row][board_col] = local_board.winner
            self._check_game_winner()
        elif local_board.winner == 3:
            self.meta_board[board_row][board_col] = 3
        
        # Record move
        self.move_history.append((board_row, board_col, cell_row, cell_col, self.current_player))
        
        # Update active board
        if self.local_boards[cell_row][cell_col].is_full():
            self.active_board = None
        else:
            self.active_board = (cell_row, cell_col)
        
        # Switch player
        self.current_player = 3 - self.current_player
        
        return True
    
    def _is_valid_move(self, board_row: int, board_col: int,
                       cell_row: int, cell_col: int) -> bool:
        """Check if a move is valid."""
        if self.game_winner != 0:
            return False
        
        # Check if active board constraint is satisfied
        if self.active_board is not None:
            if (board_row, board_col) != self.active_board:
                return False
        
        # Check if local board is playable
        local_board = self.local_boards[board_row][board_col]
        if local_board.winner != 0:
            return False
        
        # Check if cell is empty
        if local_board.cells[cell_row][cell_col] != 0:
            return False
        
        return True
    
    def get_valid_moves(self) -> List[Tuple[int, int, int, int]]:
        """Get all valid moves on the current board state."""
        valid_moves = []
        
        if self.active_board is not None:
            board_row, board_col = self.active_board
            local_board = self.local_boards[board_row][board_col]
            for cell_row, cell_col in local_board.get_valid_moves():
                valid_moves.append((board_row, board_col, cell_row, cell_col))
        else:
            for board_row in range(3):
                for board_col in range(3):
                    local_board = self.local_boards[board_row][board_col]
                    if local_board.winner == 0:
                        for cell_row, cell_col in local_board.get_valid_moves():
                            valid_moves.append((board_row, board_col, cell_row, cell_col))
        
        return valid_moves
    
    def _check_game_winner(self):
        """Check if there's a winner of the entire game."""
        # Check rows
        for row in range(3):
            if self.meta_board[row][0] != 0 and self.meta_board[row][0] in [1, 2] and \
               self.meta_board[row][0] == self.meta_board[row][1] == self.meta_board[row][2]:
                self.game_winner = self.meta_board[row][0]
                return
        
        # Check columns
        for col in range(3):
            if self.meta_board[0][col] != 0 and self.meta_board[0][col] in [1, 2] and \
               self.meta_board[0][col] == self.meta_board[1][col] == self.meta_board[2][col]:
                self.game_winner = self.meta_board[0][col]
                return
        
        # Check diagonals
        if self.meta_board[0][0] != 0 and self.meta_board[0][0] in [1, 2] and \
           self.meta_board[0][0] == self.meta_board[1][1] == self.meta_board[2][2]:
            self.game_winner = self.meta_board[0][0]
            return
        
        if self.meta_board[0][2] != 0 and self.meta_board[0][2] in [1, 2] and \
           self.meta_board[0][2] == self.meta_board[1][1] == self.meta_board[2][0]:
            self.game_winner = self.meta_board[0][2]
            return
        
        # Check for draw
        if np.all(self.meta_board != 0):
            self.game_winner = 3
    
    def is_terminal(self) -> bool:
        """Check if the game is over."""
        return self.game_winner != 0
    
    def copy(self):
        """Create a deep copy of the super board."""
        new_board = SuperBoard()
        new_board.local_boards = [[self.local_boards[i][j].copy() 
                                   for j in range(3)] for i in range(3)]
        new_board.meta_board = self.meta_board.copy()
        new_board.active_board = self.active_board
        new_board.current_player = self.current_player
        new_board.game_winner = self.game_winner
        new_board.move_history = self.move_history.copy()
        return new_board
    
    def to_array(self) -> np.ndarray:
        """Convert entire board state to a 9x9 numpy array."""
        full_board = np.zeros((9, 9), dtype=int)
        for board_row in range(3):
            for board_col in range(3):
                local_array = self.local_boards[board_row][board_col].to_array()
                start_row = board_row * 3
                start_col = board_col * 3
                full_board[start_row:start_row+3, start_col:start_col+3] = local_array
        return full_board
    
    def to_dict(self):
        """Convert board state to dictionary for API responses."""
        return {
            'localBoards': [
                [self.local_boards[i][j].cells.tolist() for j in range(3)]
                for i in range(3)
            ],
            'metaBoard': self.meta_board.tolist(),
            'activeBoard': self.active_board,
            'currentPlayer': self.current_player,
            'gameWinner': self.game_winner,
            'validMoves': self.get_valid_moves()
        }
