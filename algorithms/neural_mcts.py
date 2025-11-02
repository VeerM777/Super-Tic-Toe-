"""Neural MCTS implementation with value network guidance."""

import math
import time
import numpy as np
from typing import Tuple, Optional
from .base_algorithm import BaseAlgorithm
from models.neural_network import SuperTTTNetwork
from utils.logger import algorithm_logger


class NeuralMCTSNode:
    """Node in the Neural MCTS search tree."""

    def __init__(self, board_state, parent=None, move=None, prior: float = 0.0):
        self.board_state = board_state
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.prior = prior
        self.untried_moves = (
            board_state.get_valid_moves() if not board_state.is_terminal() else []
        )
        self.player = board_state.current_player

    def is_terminal(self) -> bool:
        """Check if this node represents a terminal state."""
        return self.board_state.is_terminal()

    def best_child_neural(self, exploration_constant: float):
        """Select best child using PUCT formula."""
        if not self.children:
            return None

        choices_weights = []
        for child in self.children:
            if child.visits == 0:
                q_value = 0
            else:
                q_value = child.value_sum / child.visits

            # PUCT formula
            u_value = (
                exploration_constant
                * child.prior
                * math.sqrt(self.visits)
                / (1 + child.visits)
            )
            puct_value = q_value + u_value
            choices_weights.append((child, puct_value))

        if not choices_weights:
            return None

        return max(choices_weights, key=lambda x: x[1])[0]


class NeuralMCTSAlgorithm(BaseAlgorithm):
    """Neural MCTS with value network guidance."""

    def __init__(self, player: int, config: dict = None):
        super().__init__(player, config)
        self.iterations = config.get("iterations", 800) if config else 800
        self.exploration_constant = (
            config.get("exploration_constant", 1.0) if config else 1.0
        )
        self.use_network = config.get("use_network", True) if config else True
        self.simulations_count = 0

        if self.use_network:
            self.network = config.get("network") if config else None
            if self.network is None:
                self.network = SuperTTTNetwork()
        else:
            self.network = None

    def get_algorithm_name(self) -> str:
        return "Neural MCTS (AlphaZero-style)"

    def get_best_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """Find the best move using Neural MCTS."""
        start_time = time.time()
        self.simulations_count = 0

        valid_moves = board_state.get_valid_moves()
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            return valid_moves[0]

        # Create root node
        root = NeuralMCTSNode(board_state.copy())

        # Initialize root children with network priors
        if self.network:
            policy, _ = self.network.predict(board_state)
            for move in valid_moves:
                board_row, board_col, cell_row, cell_col = move
                move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
                prior = policy[move_idx]
                board_copy = board_state.copy()
                board_copy.make_move(board_row, board_col, cell_row, cell_col)
                child_node = NeuralMCTSNode(
                    board_copy, parent=root, move=move, prior=prior
                )
                root.children.append(child_node)
            root.untried_moves = []

        # Run MCTS iterations
        successful_iterations = 0
        for _ in range(self.iterations):
            node = self._select_neural(root)

            # Break if we can't select a valid node
            if node is None:
                break

            # Skip terminal nodes
            if node.is_terminal():
                # Backpropagate terminal result
                if node.board_state.game_winner == self.player:
                    result = 1.0
                elif node.board_state.game_winner == self.opponent:
                    result = -1.0
                else:
                    result = 0.0
                self._backpropagate_neural(node, result)
                successful_iterations += 1
                continue

            # Expand if not fully expanded
            if node.untried_moves:
                node = self._expand_neural(node)
                if node is None:
                    continue

            # Simulate
            result = self._simulate_neural(node)
            self._backpropagate_neural(node, result)
            successful_iterations += 1

        # If no successful iterations, return random move
        if successful_iterations == 0 or not root.children:
            algorithm_logger.warning(
                "No successful MCTS iterations, returning random move"
            )
            import random

            return random.choice(valid_moves)

        # Select best move based on visit count
        best_child = max(root.children, key=lambda c: c.visits)

        self._record_metrics(start_time, self.simulations_count)
        return best_child.move

    def _select_neural(self, node: NeuralMCTSNode) -> Optional[NeuralMCTSNode]:
        """Selection phase using neural network guidance."""
        max_depth = 100  # Prevent infinite loops
        depth = 0

        while not node.is_terminal() and depth < max_depth:
            if node.untried_moves:
                # Node has unexpanded moves
                return node

            if not node.children:
                # No children and no untried moves - shouldn't happen
                return node

            # Select best child
            child = node.best_child_neural(self.exploration_constant)
            if child is None:
                # No valid child found
                return node

            node = child
            depth += 1

        return node

    def _expand_neural(self, node: NeuralMCTSNode) -> Optional[NeuralMCTSNode]:
        """Expand a node by trying an untried move."""
        if not node.untried_moves:
            return node

        move = node.untried_moves.pop()
        board_copy = node.board_state.copy()
        board_row, board_col, cell_row, cell_col = move
        board_copy.make_move(board_row, board_col, cell_row, cell_col)

        # Get prior from network
        if self.network:
            policy, _ = self.network.predict(node.board_state)
            move_idx = board_row * 27 + board_col * 9 + cell_row * 3 + cell_col
            prior = policy[move_idx]
        else:
            prior = 1.0 / max(len(node.untried_moves) + 1, 1)

        child_node = NeuralMCTSNode(board_copy, parent=node, move=move, prior=prior)
        node.children.append(child_node)
        return child_node

    def _simulate_neural(self, node: NeuralMCTSNode) -> float:
        """Simulation using neural network value estimate."""
        self.simulations_count += 1

        # Use network value estimate
        if self.network:
            _, value = self.network.predict(node.board_state)
            # Convert to perspective of current player
            if node.board_state.current_player != self.player:
                value = -value
            return value
        else:
            # Fallback to random rollout
            board_copy = node.board_state.copy()
            while not board_copy.is_terminal():
                valid_moves = board_copy.get_valid_moves()
                if not valid_moves:
                    break
                import random

                move = random.choice(valid_moves)
                board_row, board_col, cell_row, cell_col = move
                board_copy.make_move(board_row, board_col, cell_row, cell_col)

            if board_copy.game_winner == self.player:
                return 1.0
            elif board_copy.game_winner == self.opponent:
                return -1.0
            else:
                return 0.0

    def _backpropagate_neural(self, node: NeuralMCTSNode, result: float):
        """Backpropagate result up the tree."""
        while node is not None:
            node.visits += 1
            # Flip result for opponent's perspective
            if node.player != self.player:
                node.value_sum += -result
            else:
                node.value_sum += result
            node = node.parent
