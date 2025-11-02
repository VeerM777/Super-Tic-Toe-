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
        choices_weights = []
        for child in self.children:
            if child.visits == 0:
                uct_value = float('inf')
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
    """Monte Carlo Tree Search implementation for Super Tic Tac Toe."""
    
    def __init__(self, player: int, config: dict = None):
        super().__init__(player, config)
        self.iterations = config.get('iterations', 1000) if config else 1000
        self.exploration_constant = config.get('exploration_constant', 1.414) if config else 1.414
        self.simulations_count = 0
    
    def get_algorithm_name(self) -> str:
        return "Monte Carlo Tree Search"
    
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
        for _ in range(self.iterations):
            node = self._select(root)
            if not node.is_terminal():
                node = self._expand(node)
            result = self._simulate(node)
            self._backpropagate(node, result)
        
        # Select best move based on visit count
        best_child = max(root.children, key=lambda c: c.visits)
        
        self._record_metrics(start_time, self.simulations_count)
        algorithm_logger.info(
            f"MCTS selected move {best_child.move} with {best_child.visits} visits "
            f"and {best_child.wins/best_child.visits:.3f} win rate, "
            f"ran {self.iterations} iterations in {self.last_move_time:.3f}s"
        )
        
        return best_child.move
    
    def _select(self, node: MCTSNode) -> MCTSNode:
        """Selection phase: traverse tree using UCT."""
        while not node.is_terminal():
            if not node.is_fully_expanded():
                return node
            else:
                node = node.best_child(self.exploration_constant)
        return node
    
    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Expansion phase: add a child node."""
        if node.untried_moves:
            return node.expand()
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
        if board_copy.game_winner == self.player:
            return 1.0
        elif board_copy.game_winner == self.opponent:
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
            elif (cell_row, cell_col) in [(0,0), (0,2), (2,0), (2,2)]:  # Corners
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
