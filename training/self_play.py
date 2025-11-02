"""Self-play training for neural network."""

import numpy as np
from typing import List, Tuple
from game.board import SuperBoard
from algorithms.neural_mcts import NeuralMCTSAlgorithm
from models.neural_network import SuperTTTNetwork
from utils.logger import algorithm_logger
from utils.config import Config


class SelfPlayGame:
    """Manages a single self-play game for training data generation."""

    def __init__(self, network: SuperTTTNetwork, iterations: int = 400):
        self.network = network
        self.iterations = iterations
        self.training_examples = []

    def play_game(self) -> List[Tuple]:
        """
        Play a complete game using neural MCTS and collect training data.
        Returns:
            List of tuples: (board_state, player, mcts_policy, game_outcome)
        """
        board = SuperBoard()
        self.training_examples = []
        move_count = 0
        max_moves = 81

        while not board.is_terminal() and move_count < max_moves:
            # Get MCTS improved policy
            mcts_policy = self._get_mcts_policy(board)

            # Store training example
            self.training_examples.append(
                (board.copy(), board.current_player, mcts_policy, None)
            )

            # Select move from policy
            move = self._select_move_from_policy(board, mcts_policy)

            if move is None:
                algorithm_logger.warning("No valid move found, ending game")
                break

            # Make the move
            board_row, board_col, cell_row, cell_col = move
            board.make_move(board_row, board_col, cell_row, cell_col)
            move_count += 1

        # Assign game outcomes to all training examples
        self._assign_outcomes(board.game_winner)
        return self.training_examples

    def _get_mcts_policy(self, board: SuperBoard) -> np.ndarray:
        """Run MCTS to get improved move probabilities."""
        # Check if game is already over
        if board.is_terminal():
            algorithm_logger.warning("Game is terminal, returning zero policy")
            return np.zeros(81)

        valid_moves = board.get_valid_moves()
        if not valid_moves:
            algorithm_logger.warning("No valid moves available")
            return np.zeros(81)

        mcts = NeuralMCTSAlgorithm(
            player=board.current_player,
            config={
                "iterations": self.iterations,
                "exploration_constant": Config.MCTS_EXPLORATION_CONSTANT,
                "use_network": True,
                "network": self.network,
            },
        )

        from algorithms.neural_mcts import NeuralMCTSNode

        root = NeuralMCTSNode(board.copy())

        # Get network predictions
        policy, _ = self.network.predict(board)

        # Add Dirichlet noise for exploration
        if valid_moves:
            alpha = 0.3
            epsilon = 0.25
            noise = np.random.dirichlet([alpha] * len(valid_moves))

            for i, move in enumerate(valid_moves):
                board_row, board_col, cell_row, cell_col = move
                move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
                prior = (1 - epsilon) * policy[move_idx] + epsilon * noise[i]
                board_copy = board.copy()
                board_copy.make_move(board_row, board_col, cell_row, cell_col)
                child_node = NeuralMCTSNode(
                    board_copy, parent=root, move=move, prior=prior
                )
                root.children.append(child_node)
            root.untried_moves = []

        # Run MCTS iterations
        for iteration in range(self.iterations):
            node = mcts._select_neural(root)

            # Skip if selection failed
            if node is None:
                continue

            # Only expand if not terminal
            if not node.is_terminal():
                node = mcts._expand_neural(node)

            # Skip if expansion failed
            if node is None:
                continue

            result = mcts._simulate_neural(node)
            mcts._backpropagate_neural(node, result)

        # Build policy vector from visit counts
        policy_vector = np.zeros(81)
        total_visits = sum(child.visits for child in root.children)

        if total_visits == 0:
            # Fallback: uniform distribution over valid moves
            algorithm_logger.warning("No MCTS visits recorded, using uniform policy")
            for move in valid_moves:
                board_row, board_col, cell_row, cell_col = move
                move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
                policy_vector[move_idx] = 1.0 / len(valid_moves)
        else:
            for child in root.children:
                if child.move:
                    board_row, board_col, cell_row, cell_col = child.move
                    move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
                    policy_vector[move_idx] = child.visits / total_visits

        return policy_vector

    def _select_move_from_policy(self, board: SuperBoard, policy: np.ndarray) -> Tuple:
        """Select a move based on MCTS policy."""
        valid_moves = board.get_valid_moves()
        if not valid_moves:
            return None

        # Get probabilities for valid moves
        move_probs = []
        for move in valid_moves:
            board_row, board_col, cell_row, cell_col = move
            move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
            move_probs.append(policy[move_idx])

        # Normalize probabilities
        total_prob = sum(move_probs)
        if total_prob > 0:
            move_probs = [p / total_prob for p in move_probs]
        else:
            # Uniform if all probabilities are zero
            move_probs = [1.0 / len(valid_moves)] * len(valid_moves)

        # Sample move based on probabilities
        selected_move = np.random.choice(len(valid_moves), p=move_probs)
        return valid_moves[selected_move]

    def _assign_outcomes(self, game_result: int):
        """Assign final game outcomes to all training examples."""
        for i in range(len(self.training_examples)):
            board_state, player, policy, _ = self.training_examples[i]

            # Outcome from perspective of the player who made the move
            if game_result == 3:  # Draw
                outcome = 0.0
            elif game_result == player:  # Win
                outcome = 1.0
            else:  # Loss
                outcome = -1.0

            self.training_examples[i] = (board_state, player, policy, outcome)


class SelfPlayManager:
    """Manages multiple self-play games."""

    def __init__(self, network: SuperTTTNetwork):
        self.network = network
        self.training_examples = []

    def generate_training_data(
        self, num_games: int = 100, mcts_iterations: int = 400
    ) -> List[Tuple]:
        """Generate training data through self-play."""
        algorithm_logger.info(
            f"Starting self-play: {num_games} games, {mcts_iterations} MCTS iterations per move"
        )

        self.training_examples = []

        for game_num in range(num_games):
            if (game_num + 1) % 10 == 0:
                algorithm_logger.info(
                    f"Completed {game_num + 1}/{num_games} self-play games"
                )

            game = SelfPlayGame(self.network, iterations=mcts_iterations)
            examples = game.play_game()
            self.training_examples.extend(examples)

        algorithm_logger.info(
            f"Self-play complete: Generated {len(self.training_examples)} training examples"
        )
        return self.training_examples

    def save_training_data(self, filename: str = "training_data.pt"):
        """Save training data to file."""
        import torch
        import os

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        torch.save(self.training_examples, filename)
        algorithm_logger.info(f"Training data saved to {filename}")

    def load_training_data(self, filename: str = "training_data.pt"):
        """Load training data from file."""
        import torch

        self.training_examples = torch.load(filename)
        algorithm_logger.info(
            f"Loaded {len(self.training_examples)} training examples from {filename}"
        )
        return self.training_examples
