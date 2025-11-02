"""Tests for game logic and board state."""

import pytest
import numpy as np
from game.board import LocalBoard, SuperBoard
from game.rules import GameRules
from game.game_state import GameState

class TestLocalBoard:
    """Tests for LocalBoard class."""
    
    @pytest.fixture
    def empty_board(self):
        """Create an empty local board."""
        return LocalBoard()
    
    @pytest.fixture
    def board_with_moves(self):
        """Create a local board with some moves."""
        board = LocalBoard()
        board.make_move(0, 0, 1)  # X in top-left
        board.make_move(1, 1, 2)  # O in center
        board.make_move(0, 1, 1)  # X in top-middle
        return board
    
    def test_empty_board_initialization(self, empty_board):
        """Test that a new board is empty."""
        assert np.all(empty_board.cells == 0)
        assert empty_board.winner == 0
    
    def test_make_valid_move(self, empty_board):
        """Test making a valid move."""
        success = empty_board.make_move(0, 0, 1)
        assert success
        assert empty_board.cells[0][0] == 1
    
    def test_make_invalid_move_occupied_cell(self, board_with_moves):
        """Test making a move on an occupied cell."""
        success = board_with_moves.make_move(0, 0, 2)
        assert not success
        assert board_with_moves.cells[0][0] == 1  # Unchanged
    
    def test_detect_row_win(self):
        """Test detection of row win."""
        board = LocalBoard()
        board.make_move(0, 0, 1)
        board.make_move(0, 1, 1)
        board.make_move(0, 2, 1)
        assert board.winner == 1
    
    def test_detect_column_win(self):
        """Test detection of column win."""
        board = LocalBoard()
        board.make_move(0, 0, 2)
        board.make_move(1, 0, 2)
        board.make_move(2, 0, 2)
        assert board.winner == 2
    
    def test_detect_diagonal_win(self):
        """Test detection of diagonal win."""
        board = LocalBoard()
        board.make_move(0, 0, 1)
        board.make_move(1, 1, 1)
        board.make_move(2, 2, 1)
        assert board.winner == 1
    
    def test_detect_anti_diagonal_win(self):
        """Test detection of anti-diagonal win."""
        board = LocalBoard()
        board.make_move(0, 2, 2)
        board.make_move(1, 1, 2)
        board.make_move(2, 0, 2)
        assert board.winner == 2
    
    def test_detect_draw(self):
        """Test detection of draw."""
        board = LocalBoard()
        # Fill board to create draw
        board.make_move(0, 0, 1)
        board.make_move(0, 1, 2)
        board.make_move(0, 2, 1)
        board.make_move(1, 0, 2)
        board.make_move(1, 1, 1)
        board.make_move(1, 2, 2)
        board.make_move(2, 0, 2)
        board.make_move(2, 1, 1)
        board.make_move(2, 2, 2)
        assert board.winner == 3
    
    def test_get_valid_moves(self, board_with_moves):
        """Test getting valid moves."""
        valid_moves = board_with_moves.get_valid_moves()
        assert (0, 0) not in valid_moves  # Occupied
        assert (1, 1) not in valid_moves  # Occupied
        assert (0, 2) in valid_moves  # Empty
        assert len(valid_moves) == 7  # 9 cells - 2 occupied
    
    def test_is_full(self):
        """Test board full detection."""
        board = LocalBoard()
        assert not board.is_full()
        
        # Fill board
        for i in range(3):
            for j in range(3):
                board.cells[i][j] = 1
        assert board.is_full()
    
    def test_board_copy(self, board_with_moves):
        """Test board copying."""
        copy = board_with_moves.copy()
        assert np.array_equal(copy.cells, board_with_moves.cells)
        assert copy.winner == board_with_moves.winner
        
        # Ensure deep copy
        copy.make_move(2, 2, 1)
        assert not np.array_equal(copy.cells, board_with_moves.cells)


class TestSuperBoard:
    """Tests for SuperBoard class."""
    
    @pytest.fixture
    def empty_super_board(self):
        """Create an empty super board."""
        return SuperBoard()
    
    @pytest.fixture
    def board_with_moves(self):
        """Create a super board with some moves."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)  # X in center board, center cell
        board.make_move(1, 1, 0, 0)  # O in center board, top-left
        return board
    
    def test_super_board_initialization(self, empty_super_board):
        """Test super board initialization."""
        assert empty_super_board.current_player == 1
        assert empty_super_board.game_winner == 0
        assert empty_super_board.active_board is None
        assert len(empty_super_board.move_history) == 0
    
    def test_make_first_move(self, empty_super_board):
        """Test making the first move."""
        success = empty_super_board.make_move(1, 1, 1, 1)
        assert success
        assert empty_super_board.local_boards[1][1].cells[1][1] == 1
        assert empty_super_board.current_player == 2
        assert empty_super_board.active_board == (1, 1)
    
    def test_active_board_constraint(self, board_with_moves):
        """Test that moves must be made in the active board."""
        # Active board should be (0, 0) after last move
        assert board_with_moves.active_board == (0, 0)
        
        # Try to make move in wrong board
        success = board_with_moves.make_move(1, 1, 2, 2)
        assert not success
        
        # Make move in correct board
        success = board_with_moves.make_move(0, 0, 1, 1)
        assert success
    
    def test_active_board_full_allows_any_board(self):
        """Test that any board can be played when active board is full."""
        board = SuperBoard()
        board.make_move(1, 1, 0, 0)  # Active board becomes (0, 0)
        
        # Fill the (0, 0) board
        local_board = board.local_boards[0][0]
        local_board.cells = np.array([[1, 2, 1], [2, 1, 2], [1, 2, 1]])
        local_board.winner = 3  # Draw
        
        # Now any board should be playable
        assert board.active_board is None
        success = board.make_move(2, 2, 1, 1)
        assert success
    
    def test_get_valid_moves_first_move(self, empty_super_board):
        """Test getting valid moves at start."""
        valid_moves = empty_super_board.get_valid_moves()
        assert len(valid_moves) == 81  # All 9x9 cells
    
    def test_get_valid_moves_with_active_board(self, board_with_moves):
        """Test getting valid moves with active board constraint."""
        valid_moves = board_with_moves.get_valid_moves()
        # Should only have moves in active board (0, 0)
        for move in valid_moves:
            assert move[0] == 0 and move[1] == 0
        assert len(valid_moves) == 9  # All cells in (0,0) board
    
    def test_detect_game_winner_row(self):
        """Test detection of game winner by row."""
        board = SuperBoard()
        # Win top row of meta board
        for col in range(3):
            for i in range(3):
                board.local_boards[0][col].cells[i][0] = 1
            board.local_boards[0][col].winner = 1
            board.meta_board[0][col] = 1
        
        board._check_game_winner()
        assert board.game_winner == 1
    
    def test_detect_game_winner_diagonal(self):
        """Test detection of game winner by diagonal."""
        board = SuperBoard()
        # Win main diagonal of meta board
        for i in range(3):
            board.local_boards[i][i].winner = 2
            board.meta_board[i][i] = 2
        
        board._check_game_winner()
        assert board.game_winner == 2
    
    def test_super_board_copy(self, board_with_moves):
        """Test super board copying."""
        copy = board_with_moves.copy()
        
        assert copy.current_player == board_with_moves.current_player
        assert copy.game_winner == board_with_moves.game_winner
        assert copy.active_board == board_with_moves.active_board
        assert np.array_equal(copy.meta_board, board_with_moves.meta_board)
        
        # Test deep copy
        copy.make_move(0, 0, 0, 0)
        assert len(copy.move_history) != len(board_with_moves.move_history)
    
    def test_to_dict_serialization(self, board_with_moves):
        """Test board state serialization to dict."""
        state_dict = board_with_moves.to_dict()
        
        assert 'localBoards' in state_dict
        assert 'metaBoard' in state_dict
        assert 'activeBoard' in state_dict
        assert 'currentPlayer' in state_dict
        assert 'gameWinner' in state_dict
        assert 'validMoves' in state_dict


class TestGameRules:
    """Tests for GameRules class."""
    
    def test_check_local_win_row(self):
        """Test checking for row win."""
        board = np.array([[1, 1, 1], [0, 2, 0], [0, 0, 2]])
        assert GameRules.check_local_win(board) == 1
    
    def test_check_local_win_column(self):
        """Test checking for column win."""
        board = np.array([[2, 1, 0], [2, 1, 0], [2, 0, 1]])
        assert GameRules.check_local_win(board) == 2
    
    def test_check_local_win_diagonal(self):
        """Test checking for diagonal win."""
        board = np.array([[1, 2, 0], [0, 1, 2], [2, 0, 1]])
        assert GameRules.check_local_win(board) == 1
    
    def test_check_local_win_draw(self):
        """Test checking for draw."""
        board = np.array([[1, 2, 1], [2, 1, 2], [2, 1, 2]])
        assert GameRules.check_local_win(board) == 3
    
    def test_evaluate_position(self):
        """Test position evaluation."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)  # Center of center board
        
        score = GameRules.evaluate_position(board, player=1)
        assert score > 0  # Should favor player 1


class TestGameState:
    """Tests for GameState class."""
    
    @pytest.fixture
    def game_state(self):
        """Create a game state."""
        return GameState()
    
    def test_game_state_initialization(self, game_state):
        """Test game state initialization."""
        assert game_state.ai_player == 2
        assert game_state.human_player == 1
        assert len(game_state.move_times) == 0
    
    def test_reset_game(self, game_state):
        """Test resetting game."""
        game_state.board.make_move(0, 0, 0, 0)
        game_state.move_times.append(0.5)
        
        game_state.reset()
        assert game_state.board.current_player == 1
        assert len(game_state.move_times) == 0
    
    def test_make_human_move_valid(self, game_state):
        """Test making a valid human move."""
        success = game_state.make_human_move(0, 0, 0, 0)
        assert success
        assert game_state.board.current_player == 2
    
    def test_make_human_move_wrong_player(self, game_state):
        """Test making a move when it's not human's turn."""
        game_state.board.current_player = 2
        success = game_state.make_human_move(0, 0, 0, 0)
        assert not success
    
    def test_get_game_status(self, game_state):
        """Test getting game status."""
        status = game_state.get_game_status()
        
        assert 'isTerminal' in status
        assert 'winner' in status
        assert 'currentPlayer' in status
        assert 'moveCount' in status
