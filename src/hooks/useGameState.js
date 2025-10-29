import { useState } from 'react';
import { startNewGame, makeMove } from '../services/api';

export function useGameState() {
  const [boardState, setBoardState] = useState(null);
  const [gameStatus, setGameStatus] = useState(null);
  const [aiMove, setAiMove] = useState(null);
  const [algorithm, setAlgorithm] = useState('minimax');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const newGame = async (algo) => {
    setLoading(true);
    setAlgorithm(algo);
    try {
      const response = await startNewGame(algo);
      setBoardState(response.data.boardState);
      setGameStatus(response.data.gameStatus);
      setAiMove(null);
      setError(null);
    } catch (err) {
      setError(err.response ? err.response.data.error : err.message);
    }
    setLoading(false);
  };

  const playMove = async (move) => {
    setLoading(true);
    try {
      const response = await makeMove(...move);
      if (response.data.success) {
        setBoardState(response.data.boardState);
        setGameStatus(response.data.gameStatus);
        setAiMove(response.data.aiMove || null);
      } else {
        setError(response.data.error);
      }
    } catch (err) {
      setError(err.response ? err.response.data.error : err.message);
    }
    setLoading(false);
  };

  return {
    boardState, gameStatus, aiMove, algorithm, loading, error,
    newGame, playMove
  };
}
