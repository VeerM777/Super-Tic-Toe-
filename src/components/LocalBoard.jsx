import React from 'react';
import Cell from './Cell';
import './LocalBoard.css';

function LocalBoard({ boardRow, boardCol, cells, active, validMoves, onMove, disabled }) {
  function isValidMove(cellRow, cellCol) {
    return active && validMoves.some(m => m[2] === cellRow && m[3] === cellCol);
  }

  return (
    <div className={`local-board${active ? ' active' : ' inactive'}`}>
      {cells.map((row, i) => (
        <div className="row" key={i}>
          {row.map((value, j) => (
            <Cell
              key={j}
              value={value}
              canPlay={isValidMove(i, j)}
              onClick={() => isValidMove(i, j) && onMove(boardRow, boardCol, i, j)}
              disabled={disabled}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

export default LocalBoard;
