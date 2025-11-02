"""Game rules and validation for Super Tic Tac Toe."""

from typing import Tuple, List
import numpy as np

class GameRules:
    """Encapsulates the rules of Super Tic Tac Toe."""
    
    @staticmethod
    def check_local_win(board: np.ndarray) -> int:
        """
        Check if there's a winner on a 3x3 board.
        Returns: 0 (ongoing), 1 (X wins), 2 (O wins), 3 (draw)
        """
        # Check rows
        for row in range(3):
            if board[row][0] != 0 and \
               board[row][0] == board[row][1] == board[row][2]:
                return board[row][0]
        
        # Check columns
        for col in range(3):
            if board[0][col] != 0 and \
               board[0][col] == board[1][col] == board[2][col]:
                return board[0][col]
        
        # Check diagonals
        if board[0][0] != 0 and \
           board[0][0] == board[1][1] == board[2][2]:
            return board[0][0]
        
        if board[0][2] != 0 and \
           board[0][2] == board[1][1] == board[2][0]:
            return board[0][2]
        
        # Check for draw
        if np.all(board != 0):
            return 3
        
        return 0
    
    @staticmethod
    def evaluate_position(board_state, player: int) -> float:
        """
        Evaluate a board position for a given player.
        Returns a score indicating how favorable the position is.
        """
        # This is used for heuristic evaluation in algorithms
        score = 0.0
        opponent = 3 - player
        
        # Evaluate meta board
        meta_board = np.zeros((3, 3), dtype=int)
        for i in range(3):
            for j in range(3):
                local_board = board_state.local_boards[i][j]
                if local_board.winner in [1, 2]:
                    meta_board[i][j] = local_board.winner
        
        # Center control bonus
        if meta_board[1][1] == player:
            score += 3.0
        elif meta_board[1][1] == opponent:
            score -= 3.0
        
        # Corner control bonus
        corners = [(0,0), (0,2), (2,0), (2,2)]
        for corner in corners:
            if meta_board[corner] == player:
                score += 2.0
            elif meta_board[corner] == opponent:
                score -= 2.0
        
        # Count two-in-a-rows for meta board
        score += GameRules._count_threats(meta_board, player) * 1.5
        score -= GameRules._count_threats(meta_board, opponent) * 1.5
        
        # Evaluate local boards
        for i in range(3):
            for j in range(3):
                local_board = board_state.local_boards[i][j]
                if local_board.winner == 0:
                    score += GameRules._evaluate_local_board(local_board.cells, player) * 0.1
        
        return score
    
    @staticmethod
    def _count_threats(board: np.ndarray, player: int) -> int:
        """Count number of two-in-a-row opportunities for a player."""
        threats = 0
        opponent = 3 - player
        
        # Check rows
        for row in range(3):
            player_count = np.sum(board[row] == player)
            opponent_count = np.sum(board[row] == opponent)
            if player_count == 2 and opponent_count == 0:
                threats += 1
        
        # Check columns
        for col in range(3):
            player_count = np.sum(board[:, col] == player)
            opponent_count = np.sum(board[:, col] == opponent)
            if player_count == 2 and opponent_count == 0:
                threats += 1
        
        # Check diagonals
        diag1 = [board[i][i] for i in range(3)]
        if diag1.count(player) == 2 and opponent not in diag1:
            threats += 1
        
        diag2 = [board[i][2-i] for i in range(3)]
        if diag2.count(player) == 2 and opponent not in diag2:
            threats += 1
        
        return threats
    
    @staticmethod
    def _evaluate_local_board(board: np.ndarray, player: int) -> float:
        """Evaluate a single local board."""
        score = 0.0
        opponent = 3 - player
        
        # Center control
        if board[1][1] == player:
            score += 0.3
        elif board[1][1] == opponent:
            score -= 0.3
        
        # Corner control
        corners = [(0,0), (0,2), (2,0), (2,2)]
        for corner in corners:
            if board[corner] == player:
                score += 0.2
            elif board[corner] == opponent:
                score -= 0.2
        
        return score
    
    @staticmethod
    def get_strategic_moves(board_state) -> List[Tuple[int, int, int, int]]:
        """
        Get strategically important moves (for move ordering in minimax).
        """
        valid_moves = board_state.get_valid_moves()
        strategic_moves = []
        
        # Prioritize center moves
        for move in valid_moves:
            board_row, board_col, cell_row, cell_col = move
            if cell_row == 1 and cell_col == 1:
                strategic_moves.append(move)
        
        # Then corner moves
        for move in valid_moves:
            if move in strategic_moves:
                continue
            board_row, board_col, cell_row, cell_col = move
            if (cell_row, cell_col) in [(0,0), (0,2), (2,0), (2,2)]:
                strategic_moves.append(move)
        
        # Then rest
        for move in valid_moves:
            if move not in strategic_moves:
                strategic_moves.append(move)
        
        return strategic_moves
