"""Neural network training loop."""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
from models.neural_network import SuperTTTNetwork
from training.self_play import SelfPlayManager
from evaluation.evaluator import AlgorithmEvaluator
from algorithms.neural_mcts import NeuralMCTSAlgorithm
from utils.logger import algorithm_logger
from utils.config import Config


class SuperTTTDataset(Dataset):
    """Dataset for Super Tic Tac Toe training examples."""

    def __init__(self, training_examples: List[Tuple]):
        self.examples = training_examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        board_state, player, policy, outcome = self.examples[idx]
        network = SuperTTTNetwork()

        # Get input tensor and move to CPU for DataLoader
        input_tensor = network.board_to_input(board_state).squeeze(0).cpu()
        policy_tensor = torch.FloatTensor(policy)
        value_tensor = torch.FloatTensor([outcome])

        return input_tensor, policy_tensor, value_tensor


class NetworkTrainer:
    """Trains the neural network using self-play data."""

    def __init__(self, network: SuperTTTNetwork = None):
        self.network = network if network else SuperTTTNetwork()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network.to(self.device)

        # Enable GPU optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            algorithm_logger.info(f"[GPU] Using GPU: {torch.cuda.get_device_name(0)}")
            algorithm_logger.info(f"   CUDA Version: {torch.version.cuda}")

        self.optimizer = optim.Adam(
            self.network.parameters(), lr=Config.NN_LEARNING_RATE
        )
        self.value_loss_fn = nn.MSELoss()
        self.training_history = {"policy_loss": [], "value_loss": [], "total_loss": []}

    def train_on_examples(
        self, training_examples: List[Tuple], batch_size: int = 64, epochs: int = 10
    ):
        """Train network on examples with optimized batch size for GPU."""
        dataset = SuperTTTDataset(training_examples)

        # Optimize DataLoader for GPU - disable pin_memory since tensors start on GPU
        num_workers = 0  # Set to 0 to avoid multiprocessing issues on Windows
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,  # Disable since we manually handle GPU transfer
        )

        algorithm_logger.info(
            f"Training on {len(training_examples)} examples for {epochs} epochs (batch_size={batch_size})"
        )
        self.network.train()

        for epoch in range(epochs):
            total_policy_loss = 0
            total_value_loss = 0
            total_loss = 0
            batch_count = 0

            for batch_inputs, batch_policies, batch_values in dataloader:
                # Move to GPU
                batch_inputs = batch_inputs.to(self.device, non_blocking=True)
                batch_policies = batch_policies.to(self.device, non_blocking=True)
                batch_values = batch_values.to(self.device, non_blocking=True)

                # Forward pass
                policy_output, value_output = self.network(batch_inputs)

                # Calculate losses
                policy_loss = (
                    -(batch_policies * torch.log(policy_output + 1e-8))
                    .sum(dim=1)
                    .mean()
                )
                value_loss = self.value_loss_fn(
                    value_output.squeeze(), batch_values.squeeze()
                )
                loss = policy_loss + value_loss

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_loss += loss.item()
                batch_count += 1

            avg_policy_loss = total_policy_loss / batch_count
            avg_value_loss = total_value_loss / batch_count
            avg_total_loss = total_loss / batch_count

            self.training_history["policy_loss"].append(avg_policy_loss)
            self.training_history["value_loss"].append(avg_value_loss)
            self.training_history["total_loss"].append(avg_total_loss)

            if (epoch + 1) % 2 == 0:
                algorithm_logger.info(
                    f"  Epoch {epoch+1}/{epochs}: Loss={avg_total_loss:.4f} "
                    f"(Policy={avg_policy_loss:.4f}, Value={avg_value_loss:.4f})"
                )

    def save_model(self, filepath: str = "models/trained_model.pth"):
        """Save model with timestamp and metadata."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.network.save_model(filepath)
        algorithm_logger.info(f"✓ Model saved to {filepath}")

    def load_model(self, filepath: str = "models/trained_model.pth"):
        """Load model from checkpoint."""
        self.network.load_model(filepath)
        algorithm_logger.info(f"[OK] Model loaded from {filepath}")


class TrainingPipeline:
    """Complete training pipeline: self-play + train + evaluate."""

    def __init__(self, resume_from_iteration: int = 0):
        """
        Initialize training pipeline.

        Args:
            resume_from_iteration: If > 0, resume from that iteration
        """
        self.network = SuperTTTNetwork()
        self.trainer = NetworkTrainer(self.network)
        self.best_network = None
        self.iteration = resume_from_iteration

        # Try to resume from checkpoint
        if resume_from_iteration > 0:
            self._resume_from_checkpoint(resume_from_iteration)

    def _resume_from_checkpoint(self, iteration: int):
        """Resume training from a previous checkpoint."""
        checkpoint_path = f"models/checkpoint_iter_{iteration}.pth"
        best_model_path = f"models/best_model_iter_{iteration}.pth"

        # Load the checkpoint
        if os.path.exists(checkpoint_path):
            try:
                self.trainer.load_model(checkpoint_path)
                algorithm_logger.info(
                    f"[RESUME] Resumed training from iteration {iteration}"
                )
            except Exception as e:
                algorithm_logger.warning(f"Failed to load checkpoint: {e}")

        # Load best network
        if os.path.exists(best_model_path):
            try:
                self.best_network = SuperTTTNetwork()
                self.best_network.load_model(best_model_path)
                algorithm_logger.info(
                    f"[OK] Loaded best network from iteration {iteration}"
                )
            except Exception as e:
                algorithm_logger.warning(f"Failed to load best network: {e}")

    def run_training_iteration(
        self,
        num_self_play_games: int = 100,
        mcts_iterations: int = 400,
        training_epochs: int = 10,
        evaluation_games: int = 40,
    ):
        """Run one complete training iteration."""
        self.iteration += 1
        algorithm_logger.info(f"\n{'='*60}")
        algorithm_logger.info(f"Training Iteration {self.iteration}")
        algorithm_logger.info(f"{'='*60}\n")

        # 1. Generate self-play data (or load if exists)
        training_data_file = f"training_data/iteration_{self.iteration}.pt"

        if os.path.exists(training_data_file):
            algorithm_logger.info(
                f"Step 1: Loading existing self-play data from {training_data_file}"
            )
            self_play_manager = SelfPlayManager(self.network)
            training_data = self_play_manager.load_training_data(training_data_file)
        else:
            algorithm_logger.info("Step 1: Self-play data generation")
            self_play_manager = SelfPlayManager(self.network)
            training_data = self_play_manager.generate_training_data(
                num_games=num_self_play_games, mcts_iterations=mcts_iterations
            )
            self_play_manager.save_training_data(training_data_file)

        # 2. Train network
        algorithm_logger.info("\nStep 2: Network training")
        self.trainer.train_on_examples(
            training_data, batch_size=Config.NN_BATCH_SIZE, epochs=training_epochs
        )

        # 3. Evaluate new network
        algorithm_logger.info("\nStep 3: Network evaluation")
        if self.best_network is None:
            # First iteration
            self.best_network = SuperTTTNetwork()
            self.best_network.load_state_dict(self.network.state_dict())
            algorithm_logger.info("✓ First iteration: current network set as best")
            self.trainer.save_model(f"models/best_model_iter_{self.iteration}.pth")
        else:
            # Evaluate new vs best
            win_rate = self._evaluate_networks(evaluation_games)
            algorithm_logger.info(f"📊 New network win rate vs best: {win_rate:.2%}")

            if win_rate >= Config.MODEL_UPDATE_THRESHOLD:
                algorithm_logger.info(
                    "[BETTER] New network is BETTER! Updating best network."
                )
                self.best_network.load_state_dict(self.network.state_dict())
                self.trainer.save_model(f"models/best_model_iter_{self.iteration}.pth")
            else:
                algorithm_logger.info(
                    "[WORSE] New network is WORSE. Reverting to best network."
                )
                # Reset current network to best
                self.network.load_state_dict(self.best_network.state_dict())
                self.trainer.network = self.network
                algorithm_logger.info(
                    "[REVERT] Network reverted to previous best for next iteration"
                )

        # Always save checkpoint
        self.trainer.save_model(f"models/checkpoint_iter_{self.iteration}.pth")
        algorithm_logger.info(f"\n[OK] Iteration {self.iteration} complete\n")

    def _evaluate_networks(self, num_games: int = 40) -> float:
        """Evaluate new network against best network."""
        from game.board import SuperBoard

        wins = 0
        draws = 0

        algorithm_logger.info(f"Playing {num_games} evaluation games...")

        for game_num in range(num_games):
            board = SuperBoard()

            # Alternate starting player
            if game_num % 2 == 0:
                new_player, best_player = 1, 2
            else:
                new_player, best_player = 2, 1

            new_mcts = NeuralMCTSAlgorithm(
                new_player,
                {"iterations": 100, "network": self.network, "use_network": True},
            )
            best_mcts = NeuralMCTSAlgorithm(
                best_player,
                {"iterations": 100, "network": self.best_network, "use_network": True},
            )

            move_count = 0
            max_moves = 81

            while not board.is_terminal() and move_count < max_moves:
                if board.current_player == new_player:
                    move = new_mcts.get_best_move(board)
                else:
                    move = best_mcts.get_best_move(board)

                if move is None:
                    break

                board_row, board_col, cell_row, cell_col = move
                board.make_move(board_row, board_col, cell_row, cell_col)
                move_count += 1

            winner = board.game_winner
            if winner == new_player:
                wins += 1
            elif winner == 3:
                draws += 1

        win_rate = (wins + 0.5 * draws) / num_games
        algorithm_logger.info(
            f"Evaluation results: {wins} wins, {draws} draws, {num_games - wins - draws} losses"
        )
        return win_rate

    def train_from_scratch(self, num_iterations: int = 10):
        """Train from scratch with keyboard interrupt handling."""
        algorithm_logger.info(f"\n{'#'*60}")
        algorithm_logger.info(f"Starting training: {num_iterations} iterations")
        algorithm_logger.info(f"Starting from iteration: {self.iteration}")
        algorithm_logger.info(f"{'#'*60}\n")

        os.makedirs("training_data", exist_ok=True)
        os.makedirs("models", exist_ok=True)

        try:
            start_iteration = self.iteration + 1
            for i in range(start_iteration, start_iteration + num_iterations):
                iteration_start = time.time()

                self.run_training_iteration(
                    num_self_play_games=Config.SELF_PLAY_GAMES,
                    mcts_iterations=Config.MCTS_ITERATIONS,
                    training_epochs=Config.NN_EPOCHS,
                    evaluation_games=20,
                )

                iteration_time = time.time() - iteration_start
                algorithm_logger.info(
                    f"[TIME] Iteration {self.iteration} took {iteration_time/60:.1f} minutes"
                )

        except KeyboardInterrupt:
            algorithm_logger.info("\n\n[INTERRUPT] Training interrupted by user!")
            algorithm_logger.info(f"Saving emergency checkpoint...")
            self.trainer.save_model(f"models/interrupted_iter_{self.iteration}.pth")
            algorithm_logger.info(
                "[OK] Emergency checkpoint saved. You can resume later."
            )
            return

        algorithm_logger.info(f"\n{'#'*60}")
        algorithm_logger.info(f"[COMPLETE] Training complete!")
        algorithm_logger.info(f"{'#'*60}\n")
        self.trainer.save_model("models/final_model.pth")
