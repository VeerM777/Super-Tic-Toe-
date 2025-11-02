"""Configuration settings for the Super Tic Tac Toe application."""

import os
import torch


class Config:
    """Application configuration."""

    # Server settings
    HOST = "localhost"
    PORT = 5000
    DEBUG = True

    # Logging
    LOG_FILE = "logs/superttt.log"
    METRICS_LOG_PATH = "logs/metrics"

    # MCTS settings
    MCTS_ITERATIONS = 400  # Reduced from 400 for faster training
    MCTS_EXPLORATION_CONSTANT = 1.414

    # Neural Network settings
    NN_LEARNING_RATE = 0.001
    NN_BATCH_SIZE = 128  # Increased from 64 for better GPU utilization
    NN_EPOCHS = 100  # Reduced from 100 - 10 is more than enough
    NN_HIDDEN_SIZE = 256
    NN_NUM_RESIDUAL_BLOCKS = 5

    # Training settings
    SELF_PLAY_GAMES = 50  # Reduced from 100 for faster iterations
    MODEL_UPDATE_THRESHOLD = 0.55  # New network must win 55% to replace best

    # Neural MCTS settings
    NEURAL_MCTS_ITERATIONS = 200  # Reduced for faster gameplay
    DIRICHLET_ALPHA = 0.3
    DIRICHLET_EPSILON = 0.25

    # Evaluation settings
    EVAL_GAMES_PER_MATCHUP = 20
    EVAL_TIMEOUT = 30  # seconds per move

    @staticmethod
    def get_device():
        """Get the appropriate device for PyTorch."""
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def log_config():
        """Log current configuration."""
        print("\n" + "=" * 60)
        print("CONFIGURATION")
        print("=" * 60)
        print(f"Training Config:")
        print(f"  - Self-play games: {Config.SELF_PLAY_GAMES}")
        print(f"  - MCTS iterations: {Config.MCTS_ITERATIONS}")
        print(f"  - Training epochs: {Config.NN_EPOCHS}")
        print(f"  - Batch size: {Config.NN_BATCH_SIZE}")
        print(f"\nGPU Status:")
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"  ✓ CUDA version: {torch.version.cuda}")
            print(
                f"  ✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            print(f"  ✗ CUDA not available, using CPU")
        print("=" * 60 + "\n")
