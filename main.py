"""Main entry point with performance testing."""

import os
import argparse
from utils.logger import algorithm_logger, setup_logger
from utils.config import Config
from evaluation.metrics import PerformanceTracker
from evaluation.evaluator import AlgorithmEvaluator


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
    parser.add_argument(
        "--compare", action="store_true", help="Run algorithm comparison"
    )
    parser.add_argument(
        "--games", type=int, default=20, help="Number of games for comparison"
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
        algorithm_logger.info("Running algorithm evaluation...")
        evaluator = AlgorithmEvaluator()
        evaluator.evaluate_all()

    elif args.benchmark:
        from evaluation.benchmarks import run_benchmarks

        algorithm_logger.info("Running performance benchmarks...")
        run_benchmarks()

    elif args.compare:
        print("\n🎮 Running Algorithm Comparison\n")
        print("=" * 60)

        # Run comparison with more games for statistical significance
        evaluator = AlgorithmEvaluator()
        algorithms = ["minimax", "mcts", "neural_mcts"]

        # Run 20 games minimum for meaningful statistics
        num_games = max(args.games, 20)
        if args.games < 20:
            print(
                f"⚠️  Running {num_games} games (minimum for statistical significance)"
            )

        results = evaluator.compare_algorithms(algorithms, games_per_matchup=num_games)

        # Save detailed report with MetricsComparison
        from evaluation.metrics import MetricsComparison

        comparison = MetricsComparison()
        # Get the metrics from evaluator
        for algo_name in algorithms:
            if hasattr(evaluator, "results") and algo_name in evaluator.results:
                comparison.add_algorithm(algo_name, evaluator.results[algo_name])

        report_file = comparison.save_report()
        print(f"\n📊 Report saved to: {report_file}\n")

        # Print summary
        print("=" * 60)
        print("PERFORMANCE SUMMARY")
        print("=" * 60 + "\n")

        for algo, metrics in results.items():
            if algo == "speedup":
                continue

            print(f"{algo.upper()}:")
            print(f"  Avg Time: {metrics.get('avg_time', 0):.1f}ms")
            print(f"  Nodes: {metrics.get('avg_nodes', 0)}")
            print(f"  Win Rate: {metrics.get('win_rate', 0):.1%}")
            print()

        # Print speedup comparison if available
        if "speedup" in results and results["speedup"]:
            print("SPEEDUP COMPARISONS:")
            for comparison_name, value in results["speedup"].items():
                if value > 0:
                    print(f"  {comparison_name}: {value:.2f}x")
            print()

    else:
        # Start Flask server
        setup_logger()
        from api.routes import app

        algorithm_logger.info(f"Starting server on {args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
