import React from 'react';

function Controls({ algorithm, newGame, disabled }) {
  const [algo, setAlgo] = React.useState(algorithm);

  function handleChange(e) {
    setAlgo(e.target.value);
    newGame(e.target.value);
  }

  return (
    <div className="controls">
      <label>Algorithm:&nbsp;</label>
      <select value={algo} onChange={handleChange} disabled={disabled}>
        <option value="minimax">Minimax</option>
        <option value="mcts">MCTS</option>
        <option value="neural_mcts">Neural MCTS</option>
      </select>
      <button onClick={() => newGame(algo)} disabled={disabled}>
        New Game
      </button>
    </div>
  );
}

export default Controls;
