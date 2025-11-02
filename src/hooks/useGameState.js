import { useState } from "react";
import { startNewGame, makeMove, getBoardState } from "../services/api";

export function useGameState() {
  const [boardState, setBoardState] = useState(null);
  const [gameStatus, setGameStatus] = useState(null);
  const [aiMove, setAiMove] = useState(null);
  const [algorithm, setAlgorithm] = useState("minimax");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [moveTime, setMoveTime] = useState(null);
  const [nodesExplored, setNodesExplored] = useState(null);

  /**
   * Start a new game with the specified algorithm
   */
  async function newGame(selectedAlgorithm) {
    setLoading(true);
    setError(null);
    setAiMove(null);
    setMoveTime(null);
    setNodesExplored(null);

    try {
      const response = await startNewGame(selectedAlgorithm);

      if (response.success) {
        setBoardState(response.boardState);
        setGameStatus(response.gameStatus);
        setAlgorithm(response.algorithm);
      } else {
        setError(response.error || "Failed to start new game");
      }
    } catch (err) {
      setError(
        err.response?.data?.error || err.message || "Failed to start new game"
      );
      console.error("Error starting new game:", err);
    } finally {
      setLoading(false);
    }
  }

  /**
   * Make a player move
   */
  async function playMove(boardRow, boardCol, cellRow, cellCol) {
    setLoading(true);
    setError(null);
    setAiMove(null);

    try {
      const response = await makeMove(boardRow, boardCol, cellRow, cellCol);

      if (response.success) {
        setBoardState(response.boardState);
        setGameStatus(response.gameStatus);

        // Store AI move info if present
        if (response.aiMove) {
          setAiMove(response.aiMove);
        }

        // Store performance metrics
        if (response.moveTime !== undefined) {
          setMoveTime(response.moveTime);
        }
        if (response.nodesExplored !== undefined) {
          setNodesExplored(response.nodesExplored);
        }
      } else {
        setError(response.error || "Invalid move");
      }
    } catch (err) {
      setError(
        err.response?.data?.error || err.message || "Failed to make move"
      );
      console.error("Error making move:", err);
    } finally {
      setLoading(false);
    }
  }

  /**
   * Refresh board state
   */
  async function refreshBoardState() {
    try {
      const response = await getBoardState();

      if (response.success) {
        setBoardState(response.boardState);
        setGameStatus(response.gameStatus);
      }
    } catch (err) {
      console.error("Error refreshing board state:", err);
    }
  }

  return {
    boardState,
    gameStatus,
    aiMove,
    algorithm,
    loading,
    error,
    moveTime,
    nodesExplored,
    newGame,
    playMove,
    refreshBoardState,
  };
}
