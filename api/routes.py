"""API routes for the Super Tic Tac Toe game."""

from flask import Flask, request, jsonify
from flask_cors import CORS
from game.game_state import GameState
from algorithms.minimax import MinimaxAlgorithm
from algorithms.mcts import MCTSAlgorithm
from algorithms.neural_mcts import NeuralMCTSAlgorithm
from utils.config import Config
from utils.logger import game_logger
import traceback

app = Flask(__name__)
CORS(app)

# Global game state
game_state = None
current_algorithm = None

def get_algorithm(algorithm_name: str, player: int):
    """Factory function to create algorithm instances."""
    config = Config.get_algorithm_config(algorithm_name)
    
    if algorithm_name == 'minimax':
        return MinimaxAlgorithm(player, config)
    elif algorithm_name == 'mcts':
        return MCTSAlgorithm(player, config)
    elif algorithm_name == 'neural_mcts':
        return NeuralMCTSAlgorithm(player, config)
    else:
        return MinimaxAlgorithm(player, config)

@app.route('/api/new-game', methods=['POST'])
def new_game():
    """Start a new game."""
    global game_state, current_algorithm
    
    try:
        data = request.json
        algorithm_name = data.get('algorithm', 'minimax')
        
        game_state = GameState()
        current_algorithm = get_algorithm(algorithm_name, player=2)
        
        game_logger.info(f"New game started with algorithm: {algorithm_name}")
        
        return jsonify({
            'success': True,
            'boardState': game_state.get_board_state(),
            'gameStatus': game_state.get_game_status(),
            'algorithm': algorithm_name
        })
    except Exception as e:
        game_logger.error(f"Error in new_game: {str(e)}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/make-move', methods=['POST'])
def make_move():
    """Process a human move and get AI response."""
    global game_state, current_algorithm
    
    try:
        if game_state is None:
            return jsonify({'success': False, 'error': 'No active game'}), 400
        
        data = request.json
        board_row = data['boardRow']
        board_col = data['boardCol']
        cell_row = data['cellRow']
        cell_col = data['cellCol']
        
        # Make human move
        success = game_state.make_human_move(board_row, board_col, cell_row, cell_col)
        if not success:
            return jsonify({
                'success': False,
                'error': 'Invalid move',
                'boardState': game_state.get_board_state()
            }), 400
        
        response_data = {
            'success': True,
            'boardState': game_state.get_board_state(),
            'gameStatus': game_state.get_game_status()
        }
        
        # Check if game is over
        if game_state.board.is_terminal():
            return jsonify(response_data)
        
        # Make AI move
        ai_move = game_state.make_ai_move(current_algorithm)
        if ai_move:
            response_data['aiMove'] = {
                'boardRow': ai_move[0],
                'boardCol': ai_move[1],
                'cellRow': ai_move[2],
                'cellCol': ai_move[3]
            }
            response_data['moveTime'] = current_algorithm.last_move_time
            response_data['nodesExplored'] = current_algorithm.last_nodes_explored
        
        response_data['boardState'] = game_state.get_board_state()
        response_data['gameStatus'] = game_state.get_game_status()
        
        return jsonify(response_data)
    
    except Exception as e:
        game_logger.error(f"Error in make_move: {str(e)}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/get-ai-move', methods=['POST'])
def get_ai_move():
    """Get AI move for current board state (for AI vs AI mode)."""
    global game_state, current_algorithm
    
    try:
        if game_state is None:
            return jsonify({'success': False, 'error': 'No active game'}), 400
        
        if game_state.board.is_terminal():
            return jsonify({
                'success': False,
                'error': 'Game is over',
                'gameStatus': game_state.get_game_status()
            })
        
        # Get AI move
        ai_move = game_state.make_ai_move(current_algorithm)
        
        if ai_move is None:
            return jsonify({'success': False, 'error': 'No valid moves'}), 400
        
        return jsonify({
            'success': True,
            'aiMove': {
                'boardRow': ai_move[0],
                'boardCol': ai_move[1],
                'cellRow': ai_move[2],
                'cellCol': ai_move[3]
            },
            'boardState': game_state.get_board_state(),
            'gameStatus': game_state.get_game_status(),
            'moveTime': current_algorithm.last_move_time,
            'nodesExplored': current_algorithm.last_nodes_explored
        })
    
    except Exception as e:
        game_logger.error(f"Error in get_ai_move: {str(e)}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/board-state', methods=['GET'])
def get_board_state():
    """Get current board state."""
    global game_state
    
    try:
        if game_state is None:
            return jsonify({'success': False, 'error': 'No active game'}), 400
        
        return jsonify({
            'success': True,
            'boardState': game_state.get_board_state(),
            'gameStatus': game_state.get_game_status()
        })
    except Exception as e:
        game_logger.error(f"Error in get_board_state: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/algorithms', methods=['GET'])
def get_algorithms():
    """Get list of available algorithms."""
    return jsonify({
        'success': True,
        'algorithms': [
            {
                'id': 'minimax',
                'name': 'Minimax with Alpha-Beta Pruning',
                'description': 'Traditional game tree search with pruning optimization'
            },
            {
                'id': 'mcts',
                'name': 'Monte Carlo Tree Search',
                'description': 'Statistical sampling-based search algorithm'
            },
            {
                'id': 'neural_mcts',
                'name': 'Neural Network + MCTS',
                'description': 'Hybrid approach combining neural networks with MCTS'
            }
        ]
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'message': 'API is running'})

if __name__ == '__main__':
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
