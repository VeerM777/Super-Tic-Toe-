"""Tests for AI algorithms."""

import pytest
from game.board import SuperBoard
from algorithms.minimax import MinimaxAlgorithm
from algorithms.mcts import MCTSAlgorithm
from algorithms.neural_mcts import NeuralMCTSAlgorithm

class TestMinimaxAlgorithm:
    """Tests for Minimax algorithm."""
    
    @pytest.fixture
    def minimax_algo(self):
        """Create minimax algorithm instance."""
        return MinimaxAlgorithm(player=2, config={'max_depth': 3, 'use_pruning': True})
    
    @pytest.fixture
    def simple_board(self):
        """Create a simple board state."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)  # X move
        return board
    
    def test_algorithm_initialization(self, minimax_algo):
        """Test algorithm initialization."""
        assert minimax_algo.player == 2
        assert minimax_algo.opponent == 1
        assert minimax_algo.max_depth == 3
        assert minimax_algo.use_pruning is True
    
    def test_get_algorithm_name(self, minimax_algo):
        """Test getting algorithm name."""
        name = minimax_algo.get_algorithm_name()
        assert "Minimax" in name
        assert "Alpha-Beta" in name
    
    def test_get_best_move_returns_valid_move(self, minimax_algo, simple_board):
        """Test that algorithm returns a valid move."""
        move = minimax_algo.get_best_move(simple_board)
        
        assert move is not None
        assert len(move) == 4
        assert all(0 <= x < 3 for x in move)
        
        # Verify move is in valid moves list
        valid_moves = simple_board.get_valid_moves()
        assert move in valid_moves
    
    def test_records_metrics(self, minimax_algo, simple_board):
        """Test that algorithm records performance metrics."""
        minimax_algo.get_best_move(simple_board)
        
        assert minimax_algo.last_move_time > 0
        assert minimax_algo.last_nodes_explored > 0
    
    def test_detects_winning_move(self):
        """Test that algorithm detects winning moves."""
        board = SuperBoard()
        algo = MinimaxAlgorithm(player=1, config={'max_depth': 3})
        
        # Set up near-win situation in center local board
        board.local_boards[1][1].make_move(0, 0, 1)
        board.local_boards[1][1].make_move(0, 1, 1)
        board.current_player = 1
        board.active_board = (1, 1)
        
        move = algo.get_best_move(board)
        
        # Should complete the row
        assert move == (1, 1, 0, 2)
    
    def test_blocks_opponent_winning_move(self):
        """Test that algorithm blocks opponent's winning moves."""
        board = SuperBoard()
        algo = MinimaxAlgorithm(player=2, config={'max_depth': 4})
        
        # Set up opponent near-win
        board.local_boards[0][0].make_move(0, 0, 1)
        board.local_boards[0][0].make_move(0, 1, 1)
        board.current_player = 2
        board.active_board = (0, 0)
        
        move = algo.get_best_move(board)
        
        # Should block at (0, 0, 0, 2)
        assert move == (0, 0, 0, 2)
    
    def test_alpha_beta_pruning_effect(self, simple_board):
        """Test that pruning reduces nodes explored."""
        algo_with_pruning = MinimaxAlgorithm(
            player=2, 
            config={'max_depth': 3, 'use_pruning': True}
        )
        algo_without_pruning = MinimaxAlgorithm(
            player=2, 
            config={'max_depth': 3, 'use_pruning': False}
        )
        
        board_copy_1 = simple_board.copy()
        board_copy_2 = simple_board.copy()
        
        algo_with_pruning.get_best_move(board_copy_1)
        algo_without_pruning.get_best_move(board_copy_2)
        
        # Pruning should explore fewer nodes
        assert algo_with_pruning.nodes_explored <= algo_without_pruning.nodes_explored


class TestMCTSAlgorithm:
    """Tests for MCTS algorithm."""
    
    @pytest.fixture
    def mcts_algo(self):
        """Create MCTS algorithm instance."""
        return MCTSAlgorithm(
            player=2, 
            config={'iterations': 100, 'exploration_constant': 1.414}
        )
    
    @pytest.fixture
    def simple_board(self):
        """Create a simple board state."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)
        return board
    
    def test_algorithm_initialization(self, mcts_algo):
        """Test algorithm initialization."""
        assert mcts_algo.player == 2
        assert mcts_algo.iterations == 100
        assert mcts_algo.exploration_constant == 1.414
    
    def test_get_algorithm_name(self, mcts_algo):
        """Test getting algorithm name."""
        name = mcts_algo.get_algorithm_name()
        assert "Monte Carlo" in name or "MCTS" in name
    
    def test_get_best_move_returns_valid_move(self, mcts_algo, simple_board):
        """Test that MCTS returns a valid move."""
        move = mcts_algo.get_best_move(simple_board)
        
        assert move is not None
        assert len(move) == 4
        
        valid_moves = simple_board.get_valid_moves()
        assert move in valid_moves
    
    def test_runs_specified_iterations(self, simple_board):
        """Test that MCTS runs the specified number of iterations."""
        algo = MCTSAlgorithm(player=2, config={'iterations': 50})
        algo.get_best_move(simple_board)
        
        # Simulations should be approximately equal to iterations
        assert 40 <= algo.simulations_count <= 60
    
    def test_handles_single_valid_move(self):
        """Test MCTS with only one valid move."""
        board = SuperBoard()
        algo = MCTSAlgorithm(player=1, config={'iterations': 10})
        
        # Create scenario with one valid move
        board.make_move(0, 0, 1, 1)
        board.active_board = (1, 1)
        
        # Fill all but one cell in (1,1) board
        for i in range(3):
            for j in range(3):
                if i != 2 or j != 2:
                    board.local_boards[1][1].cells[i][j] = 1 if (i+j) % 2 == 0 else 2
        
        board.local_boards[1][1].cells[2][2] = 0
        board.current_player = 1
        
        move = algo.get_best_move(board)
        assert move == (1, 1, 2, 2)
    
    def test_records_metrics(self, mcts_algo, simple_board):
        """Test that MCTS records metrics."""
        mcts_algo.get_best_move(simple_board)
        
        assert mcts_algo.last_move_time > 0
        assert mcts_algo.simulations_count > 0


class TestNeuralMCTSAlgorithm:
    """Tests for Neural MCTS algorithm."""
    
    @pytest.fixture
    def neural_mcts_algo(self):
        """Create Neural MCTS algorithm instance."""
        return NeuralMCTSAlgorithm(
            player=2,
            config={'iterations': 50, 'use_network': False}  # Disable network for testing
        )
    
    @pytest.fixture
    def simple_board(self):
        """Create a simple board state."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)
        return board
    
    def test_algorithm_initialization(self, neural_mcts_algo):
        """Test algorithm initialization."""
        assert neural_mcts_algo.player == 2
        assert neural_mcts_algo.iterations == 50
    
    def test_get_algorithm_name(self, neural_mcts_algo):
        """Test getting algorithm name."""
        name = neural_mcts_algo.get_algorithm_name()
        assert "Neural" in name or "MCTS" in name
    
    def test_get_best_move_returns_valid_move(self, neural_mcts_algo, simple_board):
        """Test that Neural MCTS returns a valid move."""
        move = neural_mcts_algo.get_best_move(simple_board)
        
        assert move is not None
        assert len(move) == 4
        
        valid_moves = simple_board.get_valid_moves()
        assert move in valid_moves
    
    def test_network_initialization(self):
        """Test that network can be initialized."""
        algo = NeuralMCTSAlgorithm(player=1, config={'use_network': True})
        assert algo.network is not None
    
    def test_records_metrics(self, neural_mcts_algo, simple_board):
        """Test that algorithm records metrics."""
        neural_mcts_algo.get_best_move(simple_board)
        
        assert neural_mcts_algo.last_move_time > 0
        assert neural_mcts_algo.simulations_count > 0


class TestAlgorithmComparison:
    """Compare different algorithms."""
    
    @pytest.fixture
    def test_board(self):
        """Create a test board."""
        board = SuperBoard()
        board.make_move(1, 1, 1, 1)
        board.make_move(1, 1, 0, 0)
        board.make_move(0, 0, 1, 1)
        return board
    
    def test_all_algorithms_return_valid_moves(self, test_board):
        """Test that all algorithms return valid moves."""
        algorithms = [
            MinimaxAlgorithm(player=1, config={'max_depth': 2}),
            MCTSAlgorithm(player=1, config={'iterations': 50}),
            NeuralMCTSAlgorithm(player=1, config={'iterations': 50, 'use_network': False})
        ]
        
        valid_moves = test_board.get_valid_moves()
        
        for algo in algorithms:
            move = algo.get_best_move(test_board.copy())
            assert move is not None
            assert move in valid_moves
    
    def test_algorithms_handle_terminal_state(self):
        """Test that algorithms handle terminal states."""
        board = SuperBoard()
        # Create terminal state (game over)
        for i in range(3):
            for j in range(3):
                board.local_boards[0][i].cells[j][0] = 1
            board.local_boards[0][i].winner = 1
            board.meta_board[0][i] = 1
        board.game_winner = 1
        
        algorithms = [
            MinimaxAlgorithm(player=2, config={'max_depth': 2}),
            MCTSAlgorithm(player=2, config={'iterations': 10})
        ]
        
        for algo in algorithms:
            # Should handle gracefully (return None or handle terminal state)
            result = algo.get_best_move(board)
            # Terminal state handling varies by implementation
