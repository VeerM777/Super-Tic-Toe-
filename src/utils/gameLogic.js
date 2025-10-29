/**
 * Utility functions for game logic on the frontend
 */

export function getPlayerSymbol(player) {
  if (player === 1) return 'X';
  if (player === 2) return 'O';
  return '';
}

export function getWinnerMessage(winner) {
  if (winner === 1) return 'Player X Wins! 🎉';
  if (winner === 2) return 'Player O Wins! 🎉';
  if (winner === 3) return "It's a Draw! 🤝";
  return '';
}

export function isValidMove(validMoves, boardRow, boardCol, cellRow, cellCol) {
  return validMoves.some(
    move =>
      move[0] === boardRow &&
      move[1] === boardCol &&
      move[2] === cellRow &&
      move[3] === cellCol
  );
}

export function formatTime(seconds) {
  if (seconds < 1) {
    return `${(seconds * 1000).toFixed(0)}ms`;
  }
  return `${seconds.toFixed(3)}s`;
}

export function formatNumber(num) {
  return num.toLocaleString();
}
