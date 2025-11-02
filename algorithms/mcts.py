"""Monte Carlo Tree Search implementation."""

import math
import time
import random
from typing import Tuple, Optional, List
from .base_algorithm import BaseAlgorithm
from utils.logger import algorithm_logger


class MCTSNode:
    """Node in the MCTS search tree."""

    def __init__(self, board_state, parent=None, move=None):
        self.board_state = board_state
        self.parent = parent
        self.move = move  # Move that led to this state
        self.children = []
        self.visits = 0
        self.wins = 0
        self.untried_moves = board_state.get_valid_moves()
        self.player = board_state.current_player

    def is_fully_expanded(self) -> bool:
        """Check if all child nodes have been expanded."""
        return len(self.untried_moves) == 0

    def is_terminal(self) -> bool:
        """Check if this node represents a terminal state."""
        return self.board_state.is_terminal()

    def best_child(self, exploration_constant: float):
        """Select best child using UCT formula."""
        if not self.children:
            return None

        choices_weights = []
        for child in self.children:
            if child.visits == 0:
                uct_value = float("inf")
            else:
                # UCT formula
                exploit = child.wins / child.visits
                explore = exploration_constant * math.sqrt(
                    math.log(self.visits) / child.visits
                )
                uct_value = exploit + explore
            choices_weights.append((child, uct_value))

        return max(choices_weights, key=lambda x: x[1])[0]

    def expand(self):
        """Expand tree by adding a child node."""
        if not self.untried_moves:
            return None

        move = self.untried_moves.pop()
        board_copy = self.board_state.copy()
        board_row, board_col, cell_row, cell_col = move
        board_copy.make_move(board_row, board_col, cell_row, cell_col)

        child_node = MCTSNode(board_copy, parent=self, move=move)
        self.children.append(child_node)
        return child_node

    def update(self, result: float):
        """Update node statistics after simulation."""
        self.visits += 1
        self.wins += result


class MCTSAlgorithm(BaseAlgorithm):
    """Optimized Monte Carlo Tree Search implementation."""

    def __init__(self, player: int, config: dict = None):
        super().__init__(player)

        # Use config or defaults
        if config is None:
            config = {}

        self.iterations = config.get("iterations", 200)
        self.exploration_constant = config.get("exploration_constant", 1.414)
        self.time_limit = config.get("time_limit", 5.0)
        self.early_termination = config.get("early_termination", True)
        self.convergence_threshold = 0.95

    def get_algorithm_name(self) -> str:
        """Return the algorithm name."""
        return "Monte Carlo Tree Search"

    def select_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """Find the best move using MCTS."""
        return self.get_best_move(board_state)

    def get_best_move(self, board_state) -> Optional[Tuple[int, int, int, int]]:
        """Find the best move using MCTS."""
        start_time = time.time()
        self.simulations_count = 0

        valid_moves = board_state.get_valid_moves()
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            return valid_moves[0]

        # Create root node
        root = MCTSNode(board_state.copy())

        # Run MCTS iterations
        max_iterations = self._adaptive_iterations(board_state)

        for i in range(max_iterations):
            if time.time() - start_time > self.time_limit:
                break

            node = self._select(root)
            if not node.is_terminal():
                node = self._expand(node)
            result = self._simulate(node)
            self._backpropagate(node, result)

        # Select best move based on visit count
        if not root.children:
            return valid_moves[0]

        best_child = max(root.children, key=lambda c: c.visits)

        self._record_metrics(start_time, self.simulations_count)
        self.last_nodes_explored = self.simulations_count

        algorithm_logger.info(
            f"MCTS selected move {best_child.move} with {best_child.visits} visits, "
            f"ran {self.simulations_count} simulations in {self.last_move_time:.3f}s"
        )

        return best_child.move

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Selection phase: traverse tree using UCT."""
        while not node.is_terminal():
            if not node.is_fully_expanded():
                return node
            else:
                best_child = node.best_child(self.exploration_constant)
                if best_child is None:
                    # No children, return current node
                    return node
                node = best_child
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Expansion phase: add a child node."""
        if node.untried_moves and not node.is_terminal():
            expanded = node.expand()
            return expanded if expanded is not None else node
        return node

    def _simulate(self, node: MCTSNode) -> float:
        """
        Simulation phase: play out a random game.
        Returns result from the perspective of the AI player.
        """
        self.simulations_count += 1
        board_copy = node.board_state.copy()

        # Play randomly until terminal state
        while not board_copy.is_terminal():
            valid_moves = board_copy.get_valid_moves()
            if not valid_moves:
                break

            # Use simple heuristic for slightly better random play
            move = self._select_simulation_move(board_copy, valid_moves)
            board_row, board_col, cell_row, cell_col = move
            board_copy.make_move(board_row, board_col, cell_row, cell_col)

        # Return result from AI player's perspective
        winner = board_copy.game_winner
        if winner == self.player:
            return 1.0
        elif winner == self.opponent:
            return 0.0
        else:
            return 0.5  # Draw

    def _select_simulation_move(self, board_state, valid_moves: List) -> Tuple:
        """Select move during simulation with simple heuristics."""
        # Prefer center and corner moves with some probability
        strategic_moves = []
        for move in valid_moves:
            board_row, board_col, cell_row, cell_col = move
            if cell_row == 1 and cell_col == 1:  # Center
                strategic_moves.append(move)
            elif (cell_row, cell_col) in [(0, 0), (0, 2), (2, 0), (2, 2)]:  # Corners
                strategic_moves.append(move)

        # 70% chance to pick strategic move if available
        if strategic_moves and random.random() < 0.7:
            return random.choice(strategic_moves)

        return random.choice(valid_moves)

    def _backpropagate(self, node: MCTSNode, result: float):
        """Backpropagation phase: update statistics up the tree."""
        while node is not None:
            # Flip result for opponent's nodes
            if node.player == self.player:
                node.update(result)
            else:
                node.update(1.0 - result)
            node = node.parent

    def _adaptive_iterations(self, board_state) -> int:
        """Adjust iterations based on game complexity."""
        valid_moves = board_state.get_valid_moves()
        num_moves = len(valid_moves)

        if num_moves > 50:
            return min(self.iterations, 150)
        elif num_moves > 20:
            return self.iterations
        else:
            return min(self.iterations + 50, 300)

    def _simulate_fast(self, board, player: int) -> float:
        """Fast simulation with early termination."""
        current_board = board.copy()
        current_player = player
        depth = 0
        max_depth = 15  # Limit simulation depth

        while not current_board.is_terminal() and depth < max_depth:
            moves = current_board.get_valid_moves()
            if not moves:
                break

            # Use heuristic-guided random selection
            move = self._guided_random_move(current_board, moves, current_player)
            board_row, board_col, cell_row, cell_col = move
            current_board.make_move(board_row, board_col, cell_row, cell_col)
            current_player = 3 - current_player
            depth += 1

        # Evaluate final position
        if current_board.is_terminal():
            winner = current_board.game_winner
            if winner == self.player:
                return 1.0
            elif winner == 3 - self.player:
                return 0.0
            return 0.5
        else:
            # Heuristic evaluation for incomplete game
            return self._heuristic_evaluation(current_board, self.player)

    def _guided_random_move(self, board, moves: List, player: int) -> tuple:
        """Select move with slight bias towards promising positions."""
        # 80% random, 20% heuristic-guided
        if len(moves) == 1 or random.random() < 0.8:
            return random.choice(moves)

        # Simple heuristic: prefer center positions
        center_moves = [m for m in moves if m[2] == 1 and m[3] == 1]
        if center_moves:
            return random.choice(center_moves)

        return random.choice(moves)

    def _heuristic_evaluation(self, board, player: int) -> float:
        """Fast heuristic evaluation for incomplete games."""
        # Count controlled boards
        player_boards = 0
        opponent_boards = 0

        for i in range(3):
            for j in range(3):
                local_winner = board.get_local_winner(i, j)
                if local_winner == player:
                    player_boards += 1
                elif local_winner == 3 - player:
                    opponent_boards += 1

        # Normalize to [0, 1]
        if player_boards + opponent_boards == 0:
            return 0.5

        return (player_boards + 0.5) / (player_boards + opponent_boards + 1)

    def _is_converged(self, root, best_child) -> bool:
        """Check if search has converged."""
        if best_child.visits == 0:
            return False

        # Check if best move has clear majority of visits
        visit_ratio = best_child.visits / root.visits
        return visit_ratio > self.convergence_threshold
