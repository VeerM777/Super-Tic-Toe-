import React from 'react';

function Cell({ value, canPlay, onClick, disabled }) {
  let display = '';
  if (value === 1) display = 'X';
  if (value === 2) display = 'O';
  if (value === 0 && canPlay && !disabled) display = '+';

  return (
    <button
      className={`cell${canPlay ? ' can-play' : ''}`}
      onClick={canPlay ? onClick : undefined}
      disabled={!!value || disabled}
      style={{ cursor: canPlay && !disabled ? 'pointer' : 'default' }}
    >
      {display}
    </button>
  );
}

export default Cell;
