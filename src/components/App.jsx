import React from "react";
import Board from "./Board";
import Controls from "./Controls";
import GameInfo from "./GameInfo";
import { useGameState } from "../hooks/useGameState";

function App() {
  const {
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
  } = useGameState();

  React.useEffect(() => {
    // Start initial game on mount
    newGame("minimax");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="app">
      <h1>Super Tic Tac Toe AI</h1>

      <Controls algorithm={algorithm} newGame={newGame} disabled={loading} />

      {error && (
        <div className="error">
          <strong>Error:</strong> {error}
        </div>
      )}

      {loading && <div className="loading">Processing move...</div>}

      <GameInfo
        gameStatus={gameStatus}
        aiMove={aiMove}
        moveTime={moveTime}
        nodesExplored={nodesExplored}
      />

      {boardState && (
        <Board
          boardState={boardState}
          playMove={playMove}
          disabled={loading || gameStatus?.isTerminal}
        />
      )}
    </div>
  );
}

export default App;
