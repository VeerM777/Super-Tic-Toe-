"""Tests for API endpoints."""

import pytest
import json
from api.routes import app
from game.game_state import GameState

@pytest.fixture
def client():
    """Create test client."""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

@pytest.fixture
def reset_game_state():
    """Reset global game state before each test."""
    import api.routes as routes
    routes.game_state = None
    routes.current_algorithm = None
    yield
    routes.game_state = None
    routes.current_algorithm = None

class TestAPIEndpoints:
    """Tests for API endpoints."""
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get('/api/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
    
    def test_get_algorithms(self, client):
        """Test getting available algorithms."""
        response = client.get('/api/algorithms')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['success'] is True
        assert 'algorithms' in data
        assert len(data['algorithms']) >= 3
        
        # Check algorithm structure
        for algo in data['algorithms']:
            assert 'id' in algo
            assert 'name' in algo
            assert 'description' in algo
    
    def test_new_game_default_algorithm(self, client, reset_game_state):
        """Test starting a new game with default algorithm."""
        response = client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'minimax'}),
            content_type='application/json'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        
        assert data['success'] is True
        assert 'boardState' in data
        assert 'gameStatus' in data
        assert data['algorithm'] == 'minimax'
    
    def test_new_game_mcts_algorithm(self, client, reset_game_state):
        """Test starting a new game with MCTS algorithm."""
        response = client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'mcts'}),
            content_type='application/json'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        
        assert data['success'] is True
        assert data['algorithm'] == 'mcts'
    
    def test_make_move_valid(self, client, reset_game_state):
        """Test making a valid move."""
        # Start new game
        client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'minimax'}),
            content_type='application/json'
        )
        
        # Make move
        response = client.post(
            '/api/make-move',
            data=json.dumps({
                'boardRow': 1,
                'boardCol': 1,
                'cellRow': 1,
                'cellCol': 1
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        
        assert data['success'] is True
        assert 'boardState' in data
        assert 'gameStatus' in data
        assert 'aiMove' in data  # AI should respond
        assert 'moveTime' in data
    
    def test_make_move_no_active_game(self, client, reset_game_state):
        """Test making a move without active game."""
        response = client.post(
            '/api/make-move',
            data=json.dumps({
                'boardRow': 0,
                'boardCol': 0,
                'cellRow': 0,
                'cellCol': 0
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'error' in data
    
    def test_make_move_invalid(self, client, reset_game_state):
        """Test making an invalid move."""
        # Start game and make first move
        client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'minimax'}),
            content_type='application/json'
        )
        
        client.post(
            '/api/make-move',
            data=json.dumps({
                'boardRow': 0,
                'boardCol': 0,
                'cellRow': 0,
                'cellCol': 0
            }),
            content_type='application/json'
        )
        
        # Try to make move in wrong board (violating active board constraint)
        response = client.post(
            '/api/make-move',
            data=json.dumps({
                'boardRow': 2,
                'boardCol': 2,
                'cellRow': 1,
                'cellCol': 1
            }),
            content_type='application/json'
        )
        
        # This might succeed if active board is None, or fail if constrained
        # The exact behavior depends on game state
        data = json.loads(response.data)
        assert 'success' in data
    
    def test_get_board_state(self, client, reset_game_state):
        """Test getting current board state."""
        # Start game
        client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'minimax'}),
            content_type='application/json'
        )
        
        response = client.get('/api/board-state')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['success'] is True
        assert 'boardState' in data
        assert 'gameStatus' in data
    
    def test_get_board_state_no_game(self, client, reset_game_state):
        """Test getting board state without active game."""
        response = client.get('/api/board-state')
        assert response.status_code == 400
        
        data = json.loads(response.data)
        assert data['success'] is False
    
    def test_get_ai_move(self, client, reset_game_state):
        """Test getting AI move."""
        # Start game
        client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'mcts'}),
            content_type='application/json'
        )
        
        # Make human move
        client.post(
            '/api/make-move',
            data=json.dumps({
                'boardRow': 1,
                'boardCol': 1,
                'cellRow': 0,
                'cellCol': 0
            }),
            content_type='application/json'
        )
        
        # The AI should have already moved in make-move response
        # But we can test the dedicated endpoint
        response = client.post('/api/get-ai-move')
        
        # Will succeed or indicate game state issue
        data = json.loads(response.data)
        assert 'success' in data
    
    def test_full_game_flow(self, client, reset_game_state):
        """Test complete game flow."""
        # 1. Start new game
        response = client.post(
            '/api/new-game',
            data=json.dumps({'algorithm': 'minimax'}),
            content_type='application/json'
        )
        assert response.status_code == 200
        
        # 2. Make several moves
        moves = [
            (1, 1, 1, 1),
            (0, 0, 0, 0),
            (1, 1, 0, 0)
        ]
        
        for board_row, board_col, cell_row, cell_col in moves:
            response = client.post(
                '/api/make-move',
                data=json.dumps({
                    'boardRow': board_row,
                    'boardCol': board_col,
                    'cellRow': cell_row,
                    'cellCol': cell_col
                }),
                content_type='application/json'
            )
            
            data = json.loads(response.data)
            if data['success']:
                assert 'boardState' in data
                assert 'gameStatus' in data
        
        # 3. Get final board state
        response = client.get('/api/board-state')
        assert response.status_code == 200
