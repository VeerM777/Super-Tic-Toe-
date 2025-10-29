import React from 'react';

function GameInfo({ gameStatus, aiMove }) {
  if (!gameStatus) return null;
  const { isTerminal, winner, currentPlayer, averageMoveTime, totalNodesExplored } = gameStatus;

  let statusMsg = isTerminal
    ? winner === 1
      ? 'X won!'
      : winner === 2
        ? 'O won!'
        : 'Draw!'
    : `Player ${currentPlayer === 1 ? 'X' : 'O'} to move.`;

  return (
    <div className="game-info">
      <div className="status">{statusMsg}</div>
      {aiMove && (
        <div>
          AI selected move: Board ({aiMove.boardRow}, {aiMove.boardCol}), Cell ({aiMove.cellRow}, {aiMove.cellCol})
        </div>
      )}
      <div>
        Avg Move Time:&nbsp;
        {averageMoveTime ? averageMoveTime.toFixed(3) + 's' : '--'}
        &nbsp;|&nbsp;Nodes Explored:&nbsp;
        {totalNodesExplored || 0}
      </div>
    </div>
  );
}

export default GameInfo;
