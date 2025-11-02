import React from "react";
import {
  getPlayerSymbol,
  getWinnerMessage,
  formatTime,
  formatNumber,
} from "../utils/gameLogic";

function GameInfo({ gameStatus, aiMove, moveTime, nodesExplored }) {
  if (!gameStatus) return null;

  return (
    <div className="game-info">
      <div className="status">
        {gameStatus.isTerminal ? (
          <h2 className="game-over">{getWinnerMessage(gameStatus.winner)}</h2>
        ) : (
          <h2>Current Player: {getPlayerSymbol(gameStatus.currentPlayer)}</h2>
        )}
      </div>

      {aiMove && (
        <div className="ai-move-info">
          <p>
            <strong>Last AI Move:</strong> Board ({aiMove.boardRow},{" "}
            {aiMove.boardCol}), Cell ({aiMove.cellRow}, {aiMove.cellCol})
          </p>
        </div>
      )}

      {(moveTime !== null || nodesExplored !== null) && (
        <div className="performance-metrics">
          {moveTime !== null && (
            <p>
              <strong>Move Time:</strong> {formatTime(moveTime)}
            </p>
          )}
          {nodesExplored !== null && (
            <p>
              <strong>Nodes Explored:</strong> {formatNumber(nodesExplored)}
            </p>
          )}
        </div>
      )}

      {gameStatus.nextBoards &&
        gameStatus.nextBoards.length > 0 &&
        !gameStatus.isTerminal && (
          <div className="valid-boards">
            <p>
              <strong>Valid Boards:</strong>{" "}
              {gameStatus.nextBoards.map((b) => `(${b[0]},${b[1]})`).join(", ")}
            </p>
          </div>
        )}
    </div>
  );
}

export default GameInfo;
