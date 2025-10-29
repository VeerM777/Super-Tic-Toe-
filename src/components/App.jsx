import React from 'react';
import Board from './Board';
import Controls from './Controls';
import GameInfo from './GameInfo';
import { useGameState } from '../hooks/useGameState';

function App() {
  const {
    boardState, gameStatus, aiMove, algorithm, loading, error,
    newGame, playMove
  } = useGameState();

  React.useEffect(() => {
    newGame(algorithm);
    // eslint-disable-next-line
  }, []);

  return (
    <div className="app">
      <h1>Super Tic Tac Toe AI</h1>
      <Controls
        algorithm={algorithm}
        newGame={newGame}
        disabled={loading}
      />
      {error && <div className="error">{error}</div>}
      <GameInfo gameStatus={gameStatus} aiMove={aiMove}/>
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
