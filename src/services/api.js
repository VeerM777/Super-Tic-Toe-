import axios from "axios";

const API_URL = "http://localhost:5000/api";

/**
 * Start a new game with the specified algorithm
 * @param {string} algorithm - Algorithm name: 'minimax', 'mcts', or 'neural_mcts'
 */
export async function startNewGame(algorithm = "minimax") {
  try {
    const response = await axios.post(`${API_URL}/new-game`, {
      algorithm,
    });
    return response.data;
  } catch (error) {
    console.error("Error starting new game:", error);
    throw error;
  }
}

/**
 * Make a move on the board
 * @param {number} boardRow - Row of the local board (0-2)
 * @param {number} boardCol - Column of the local board (0-2)
 * @param {number} cellRow - Row of the cell within the local board (0-2)
 * @param {number} cellCol - Column of the cell within the local board (0-2)
 */
export async function makeMove(boardRow, boardCol, cellRow, cellCol) {
  try {
    const response = await axios.post(`${API_URL}/make-move`, {
      boardRow,
      boardCol,
      cellRow,
      cellCol,
    });
    return response.data;
  } catch (error) {
    console.error("Error making move:", error);
    throw error;
  }
}

/**
 * Get the current board state
 */
export async function getBoardState() {
  try {
    const response = await axios.get(`${API_URL}/board-state`);
    return response.data;
  } catch (error) {
    console.error("Error getting board state:", error);
    throw error;
  }
}

/**
 * Get list of available algorithms
 */
export async function getAvailableAlgorithms() {
  try {
    const response = await axios.get(`${API_URL}/algorithms`);
    return response.data;
  } catch (error) {
    console.error("Error getting algorithms:", error);
    throw error;
  }
}

/**
 * Get AI move for AI vs AI mode
 */
export async function getAIMove() {
  try {
    const response = await axios.post(`${API_URL}/get-ai-move`);
    return response.data;
  } catch (error) {
    console.error("Error getting AI move:", error);
    throw error;
  }
}

/**
 * Health check
 */
export async function healthCheck() {
  try {
    const response = await axios.get(`${API_URL}/health`);
    return response.data;
  } catch (error) {
    console.error("Error checking health:", error);
    throw error;
  }
}
