"""Neural Network enhanced Monte Carlo Tree Search algorithm."""

import os
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple
from algorithms.base_algorithm import BaseAlgorithm
from utils.config import Config
from utils.logger import game_logger, algorithm_logger  # ADD algorithm_logger here


class NeuralMCTSNode:
    """Node in the Neural MCTS tree."""

    def __init__(
        self,
        board,  # Use generic type instead of Board
        player: int,
        parent=None,
        move: tuple = None,
        prior: float = 0.0,
    ):
        self.board = board
        self.player = player
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children = []
        self.visits = 0
        self.value_sum = 0.0

    def is_leaf(self) -> bool:
        """Check if node is a leaf."""
        return len(self.children) == 0

    def get_value(self) -> float:
        """Get average value."""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def get_ucb_score(self, exploration_constant: float, parent_visits: int) -> float:
        """Calculate UCB score with neural network prior."""
        if self.visits == 0:
            # Heavily weight unexplored nodes with good priors
            return float("inf") if self.prior > 0 else 0

        # Standard UCB formula with prior
        # FIX: Use value_sum / visits instead of value / visits
        exploitation = self.value_sum / self.visits
        exploration = (
            exploration_constant
            * self.prior
            * math.sqrt(math.log(parent_visits) / self.visits)
        )

        return exploitation + exploration


class NeuralMCTSAlgorithm(BaseAlgorithm):
    """Optimized Neural MCTS with caching and batching."""

    def __init__(self, player: int, config: dict = None):
        super().__init__(player)

        # Use config or defaults
        if config is None:
            config = {}

        self.iterations = config.get("iterations", 100)
        self.exploration_constant = config.get("exploration_constant", 1.414)
        self.model_path = config.get("model_path", "models/best_model_iter_11.pth")
        self.use_cache = config.get("use_cache", True)
        self.batch_size = config.get("batch_size", 32)

        # Load model
        self.device = Config.get_device()
        self.model = self._load_model()
        self.model.eval()

        # Prediction cache
        self.eval_cache = {} if self.use_cache else None
        self.cache_hits = 0
        self.cache_misses = 0

    def get_algorithm_name(self) -> str:
        """Return the algorithm name."""
        return "Neural Network + MCTS"

    def _load_model(self):
        """Load neural network model with error handling."""
        # Try multiple possible class names
        model_classes = [
            ("models.neural_network", "SuperTTTNetwork"),  # ✅ CORRECT NAME
            ("models.neural_network", "NeuralNetwork"),
            ("models.neural_network", "SuperTTTNet"),
            ("models.neural_network", "PolicyValueNet"),
            ("models.neural_network", "TTTNet"),
        ]

        model = None
        last_error = None

        for module_name, class_name in model_classes:
            try:
                module = __import__(module_name, fromlist=[class_name])
                model_class = getattr(module, class_name)
                model = model_class()
                game_logger.info(f"Successfully loaded model class: {class_name}")
                break
            except (ImportError, AttributeError) as e:
                last_error = e
                continue

        if model is None:
            error_msg = (
                f"Could not find neural network model class. Last error: {last_error}"
            )
            game_logger.error(error_msg)
            raise ImportError(error_msg)

        # Load weights if available
        if self.model_path and os.path.exists(self.model_path):
            try:
                checkpoint = torch.load(
                    self.model_path, map_location=self.device, weights_only=True
                )
                model.load_state_dict(checkpoint)
                game_logger.info(f"Loaded model weights from {self.model_path}")
            except Exception as e:
                game_logger.warning(
                    f"Could not load model weights: {e}. Using untrained model."
                )
        else:
            game_logger.warning(
                f"Model file not found at {self.model_path}. Using untrained network."
            )

        return model.to(self.device)

    @torch.no_grad()
    def _evaluate_position(self, board) -> tuple:
        """Fast neural network evaluation with caching."""
        if self.use_cache:
            # Fix: Use proper board state representation for hashing
            try:
                # Try different possible board state attributes
                if hasattr(board, "to_string"):
                    board_hash = hash(board.to_string())
                elif hasattr(board, "get_state"):
                    board_hash = hash(str(board.get_state()))
                else:
                    # Fallback: hash the entire board object representation
                    board_hash = hash(str(board.__dict__))

                if board_hash in self.eval_cache:
                    self.cache_hits += 1
                    return self.eval_cache[board_hash]
                self.cache_misses += 1
            except:
                # If hashing fails, disable cache for this call
                board_hash = None

        state_tensor = self._board_to_tensor(board).to(self.device)
        policy, value = self.model(state_tensor)

        policy = torch.softmax(policy, dim=1).cpu().numpy()[0]
        value = value.cpu().item()

        result = (policy, value)

        if self.use_cache and board_hash is not None:
            self.eval_cache[board_hash] = result
            if len(self.eval_cache) > 10000:
                items_to_remove = len(self.eval_cache) // 5
                for key in list(self.eval_cache.keys())[:items_to_remove]:
                    del self.eval_cache[key]

        return result

    def _board_to_tensor(self, board) -> torch.Tensor:
        """Convert board to tensor for neural network input."""
        # Create 3-channel representation: [current player, opponent, empty]
        state = np.zeros(
            (3, 3, 3, 3, 3), dtype=np.float32
        )  # 5D: channels × meta_row × meta_col × cell_row × cell_col

        # Access board cells - adapt to SuperBoard's actual structure
        for meta_row in range(3):
            for meta_col in range(3):
                for cell_row in range(3):
                    for cell_col in range(3):
                        # Try multiple ways to access the cell value
                        cell_value = 0

                        try:
                            # Method 1: Try get_cell method
                            if hasattr(board, "get_cell"):
                                cell_value = board.get_cell(
                                    meta_row, meta_col, cell_row, cell_col
                                )
                            # Method 2: Try get_local_board
                            elif hasattr(board, "get_local_board"):
                                local_board = board.get_local_board(meta_row, meta_col)
                                if isinstance(local_board, (list, np.ndarray)):
                                    cell_value = local_board[cell_row][cell_col]
                                elif hasattr(local_board, "get_cell"):
                                    cell_value = local_board.get_cell(
                                        cell_row, cell_col
                                    )
                            # Method 3: Direct boards attribute access
                            elif hasattr(board, "boards"):
                                cell_value = board.boards[meta_row][meta_col][cell_row][
                                    cell_col
                                ]
                            # Method 4: Direct indexing
                            else:
                                cell_value = board[meta_row][meta_col][cell_row][
                                    cell_col
                                ]
                        except Exception:
                            # If all methods fail, leave as 0 (empty)
                            pass

                        # Encode using 3 channels
                        if cell_value == self.player:
                            # Channel 0: Current player's pieces
                            state[0][meta_row][meta_col][cell_row][cell_col] = 1.0
                        elif cell_value == 3 - self.player:
                            # Channel 1: Opponent's pieces
                            state[1][meta_row][meta_col][cell_row][cell_col] = 1.0
                        else:
                            # Channel 2: Empty cells
                            state[2][meta_row][meta_col][cell_row][cell_col] = 1.0

        # Flatten to (1, 243) - batch_size=1, features=3*81
        state_flat = state.flatten()
        return torch.FloatTensor(state_flat).unsqueeze(0)

    def select_move(self, board) -> tuple:
        """Select best move using Neural MCTS."""
        start_time = time.time()

        valid_moves = board.get_valid_moves()
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            self._record_metrics(start_time, 1)
            self.last_nodes_explored = 1
            return valid_moves[0]

        # Create root node
        root = NeuralMCTSNode(board.copy(), self.player)

        # Get neural network guidance
        policy, value = self._evaluate_position(root.board)

        # Expand root with policy priors
        self._expand(root, policy)

        # Run MCTS iterations
        iterations = self._adaptive_iterations(board)

        for _ in range(iterations):
            # FIX: Change _select_node to _select
            node = self._select(root)

            if not node.board.is_terminal():
                # Get policy and value for new node
                policy, value = self._evaluate_position(node.board)
                self._expand(node, policy)
            else:
                value = self._get_terminal_reward(node)

            self._backpropagate(node, value)

        # Select best child based on visit count
        if not root.children:
            game_logger.warning("Neural MCTS: No children expanded")
            self._record_metrics(start_time, iterations)
            self.last_nodes_explored = iterations
            return valid_moves[0]

        best_child = max(root.children, key=lambda c: c.visits)

        self._record_metrics(start_time, iterations)
        self.last_nodes_explored = iterations

        # ADD LOGGING HERE
        algorithm_logger.info(
            f"Neural MCTS selected move {best_child.move} with {best_child.visits} visits, "
            f"ran {iterations} iterations in {self.last_move_time:.3f}s"
        )

        return best_child.move

    def _adaptive_iterations(self, board) -> int:
        """Reduce iterations for simple positions."""
        valid_moves = board.get_valid_moves()
        num_moves = len(valid_moves)

        if num_moves > 50:
            return max(50, self.iterations // 2)
        elif num_moves > 20:
            return self.iterations
        else:
            return min(self.iterations + 30, 150)

    def _select(self, node: NeuralMCTSNode) -> NeuralMCTSNode:
        """Select most promising node using UCB with neural network priors."""
        while not node.is_leaf() and not node.board.is_terminal():
            if not node.children:
                return node

            # Use UCB score that incorporates neural network prior
            best_child = max(
                node.children,
                key=lambda c: c.get_ucb_score(self.exploration_constant, node.visits),
            )
            node = best_child

        return node

    def _expand(self, node: NeuralMCTSNode, policy: np.ndarray):
        """Expand node with valid moves and policy priors."""
        valid_moves = node.board.get_valid_moves()

        if not valid_moves:
            return

        for move in valid_moves:
            new_board = node.board.copy()
            board_row, board_col, cell_row, cell_col = move
            new_board.make_move(board_row, board_col, cell_row, cell_col)

            move_index = self._move_to_index(move)
            prior = (
                policy[move_index]
                if move_index < len(policy)
                else 1.0 / len(valid_moves)
            )

            child = NeuralMCTSNode(
                new_board, 3 - node.player, parent=node, move=move, prior=prior
            )
            node.children.append(child)

    def _move_to_index(self, move: tuple) -> int:
        """Convert move tuple to flat index for policy vector."""
        board_row, board_col, cell_row, cell_col = move
        # Calculate index: (board_row * 27) + (board_col * 9) + (cell_row * 3) + cell_col
        return (board_row * 27) + (board_col * 9) + (cell_row * 3) + cell_col

    def _get_terminal_reward(self, node: NeuralMCTSNode) -> float:
        """Get reward for terminal node."""
        winner = node.board.game_winner
        if winner == self.player:
            return 1.0
        elif winner == 3 - self.player:
            return 0.0
        return 0.5

    def _backpropagate(self, node: NeuralMCTSNode, reward: float):
        """Backpropagate reward up the tree."""
        while node is not None:
            node.visits += 1
            if node.player != self.player:
                reward = 1 - reward
            node.value_sum += reward
            node = node.parent
