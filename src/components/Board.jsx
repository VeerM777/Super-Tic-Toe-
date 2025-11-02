import React from "react";
import LocalBoard from "./LocalBoard";
import "./Board.css";

function Board({ boardState, playMove, disabled }) {
  const { localBoards, activeBoard, currentPlayer, validMoves } = boardState;

  function handleMove(boardRow, boardCol, cellRow, cellCol) {
    if (disabled) return;
    // Pass individual parameters instead of array
    playMove(boardRow, boardCol, cellRow, cellCol);
  }

  return (
    <div className="meta-board">
      {localBoards.map((row, i) => (
        <div className="meta-row" key={i}>
          {row.map((local, j) => (
            <LocalBoard
              key={`${i}-${j}`}
              boardRow={i}
              boardCol={j}
              cells={local}
              active={
                activeBoard
                  ? activeBoard[0] === i && activeBoard[1] === j
                  : true
              }
              currentPlayer={currentPlayer}
              validMoves={validMoves.filter((m) => m[0] === i && m[1] === j)}
              onMove={handleMove}
              disabled={disabled}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

export default Board;
