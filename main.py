"""Main entry point for the Super Tic Tac Toe backend."""

import os
import argparse
from utils.logger import algorithm_logger, setup_logger
from utils.config import Config


def main():
    """Start the Flask server."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Super Tic Tac Toe API Server")
    parser.add_argument("--host", default=Config.HOST, help="Host to bind to")
    parser.add_argument("--port", type=int, default=Config.PORT, help="Port to bind to")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument(
        "--train", action="store_true", help="Run training instead of server"
    )
    parser.add_argument(
        "--train-iterations", type=int, default=10, help="Number of training iterations"
    )
    parser.add_argument(
        "--resume-from",
        type=int,
        default=0,
        help="Resume training from iteration number (e.g., --resume-from 3)",
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Run algorithm evaluation"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Run performance benchmarks"
    )

    args = parser.parse_args()

    # Create necessary directories
    os.makedirs(Config.METRICS_LOG_PATH, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("training_data", exist_ok=True)

    if args.train:
        # Set environment variable for OpenMP
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        from training.trainer import TrainingPipeline

        Config.log_config()  # Show configuration

        algorithm_logger.info(f"Starting training mode...")
        if args.resume_from > 0:
            algorithm_logger.info(
                f"[RESUME] Resuming from iteration {args.resume_from}"
            )

        pipeline = TrainingPipeline(resume_from_iteration=args.resume_from)
        pipeline.train_from_scratch(num_iterations=args.train_iterations)

    elif args.evaluate:
        from evaluation.evaluator import AlgorithmEvaluator

        algorithm_logger.info("Running algorithm evaluation...")
        evaluator = AlgorithmEvaluator()
        evaluator.evaluate_all()

    elif args.benchmark:
        from evaluation.benchmarks import run_benchmarks

        algorithm_logger.info("Running performance benchmarks...")
        run_benchmarks()

    else:
        # Start Flask server
        setup_logger()
        from api.routes import app

        algorithm_logger.info(f"Starting server on {args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
