import axios from 'axios';

const API_URL = 'http://localhost:5000/api';

export async function startNewGame(algorithm) {
  try {
    const response = await axios.post(`${API_URL}/new-game`, { algorithm });
    return response;
  } catch (error) {
    console.error('Error starting new game:', error);
    throw error;
  }
}

export async function makeMove(boardRow, boardCol, cellRow, cellCol) {
  try {
    const response = await axios.post(`${API_URL}/make-move`, {
      boardRow,
      boardCol,
      cellRow,
      cellCol
    });
    return response;
  } catch (error) {
    console.error('Error making move:', error);
    throw error;
  }
}

export async function getBoardState() {
  try {
    const response = await axios.get(`${API_URL}/board-state`);
    return response;
  } catch (error) {
    console.error('Error getting board state:', error);
    throw error;
  }
}

export async function getAvailableAlgorithms() {
  try {
    const response = await axios.get(`${API_URL}/algorithms`);
    return response;
  } catch (error) {
    console.error('Error getting algorithms:', error);
    throw error;
  }
}
