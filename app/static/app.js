/**
 * Chessigma-Inspired Human Move Predictor Controller
 */

let game = new Chess();
let board = null;
let currentRating = 1500;
let currentPredictions = [];

$(document).ready(function () {
  initChessboard();
  initTelemetry();
  bindEventHandlers();
  fetchMovePredictions();
});

// Initialize interactive chessboard
function initChessboard() {
  const config = {
    draggable: true,
    position: 'start',
    onDragStart: handleDragStart,
    onDrop: handleDrop,
    onSnapEnd: handleSnapEnd,
    pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png',
  };
  board = Chessboard('board', config);
  $(window).resize(board.resize);
}

function handleDragStart(source, piece) {
  if (game.game_over()) return false;

  // Only allow dragging pieces for the active side
  if (
    (game.turn() === 'w' && piece.search(/^b/) !== -1) ||
    (game.turn() === 'b' && piece.search(/^w/) !== -1)
  ) {
    return false;
  }
}

function handleDrop(source, target) {
  const move = game.move({
    from: source,
    to: target,
    promotion: 'q',
  });

  if (move === null) return 'snapback';

  syncInterface();
  fetchMovePredictions();
}

function handleSnapEnd() {
  board.position(game.fen());
}

// Synchronize all UI indicators
function syncInterface() {
  const isWhite = game.turn() === 'w';
  const turnLabel = isWhite ? 'White to Move' : 'Black to Move';

  $('#turn-badge')
    .removeClass('turn-white turn-black')
    .addClass(isWhite ? 'turn-white' : 'turn-black');
  $('#turn-label').text(turnLabel);

  // Check state alerts
  let alertText = '';
  if (game.in_checkmate()) {
    alertText = `Checkmate! ${isWhite ? 'Black' : 'White'} wins.`;
  } else if (game.in_draw()) {
    alertText = 'Game Drawn';
  } else if (game.in_check()) {
    alertText = '⚠️ Check!';
  }
  $('#board-alert').text(alertText);

  // FEN bar
  $('#fen-input').val(game.fen());

  // Game notation log
  renderNotationTerminal();
}

// Render clean notation log in pairs
function renderNotationTerminal() {
  const history = game.history();
  if (history.length === 0) {
    $('#history-terminal').html('<span style="color: var(--text-muted);">Moves will appear here as played...</span>');
    return;
  }

  let html = '';
  for (let i = 0; i < history.length; i += 2) {
    const moveNum = Math.floor(i / 2) + 1;
    const whiteMove = history[i];
    const blackMove = history[i + 1] || '';
    html += `
      <span style="display: inline-block; margin-right: 0.85rem;">
        <span class="history-turn-number">${moveNum}.</span>
        <span class="history-san-move">${whiteMove}</span>
        ${blackMove ? `<span style="color: var(--text-dim);">${blackMove}</span>` : ''}
      </span>
    `;
  }
  $('#history-terminal').html(html);

  const container = document.getElementById('history-terminal');
  container.scrollTop = container.scrollHeight;
}

// Fetch live human predictions from FastAPI
async function fetchMovePredictions() {
  if (game.game_over()) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Game Over — No legal moves</div>'
    );
    return;
  }

  const startTime = performance.now();
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fen: game.fen(),
        rating: currentRating,
        top_k: 5,
      }),
    });

    if (!response.ok) {
      throw new Error(`Inference endpoint returned HTTP ${response.status}`);
    }

    const data = await response.json();
    const duration = Math.round(performance.now() - startTime);
    $('#inference-latency').text(`${duration}ms latency`);

    currentPredictions = data.moves;
    renderPredictionsCards(data.moves);
  } catch (err) {
    console.error('Inference error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-amber); padding: 1.5rem;">Inference engine reconnecting...</div>'
    );
  }
}

// Render interactive move prediction cards
function renderPredictionsCards(moves) {
  if (!moves || moves.length === 0) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No legal moves available</div>'
    );
    return;
  }

  let html = '';
  moves.forEach((m) => {
    const isPrimary = m.rank === 1 ? 'primary-choice' : '';
    const barWidth = Math.max(4, Math.round(m.probability * 100));

    html += `
      <div class="prediction-item ${isPrimary}" data-uci="${m.uci}" title="Click to play ${m.san}">
        <div class="prediction-fill-layer" style="width: ${barWidth}%;"></div>
        <div class="prediction-content">
          <span class="rank-ordinal">#${m.rank}</span>
          <span class="move-glyph">${m.san}</span>
          <span class="uci-technical-tag">${m.uci}</span>
        </div>
        <div class="probability-pill">${m.pct}</div>
      </div>
    `;
  });

  $('#predictions-stack').html(html);

  // Click card to execute move
  $('.prediction-item').on('click', function () {
    const uci = $(this).data('uci');
    executeUciMove(uci);
  });
}

// Execute move by UCI string
function executeUciMove(uci) {
  const from = uci.substring(0, 2);
  const to = uci.substring(2, 4);
  const promo = uci.length > 4 ? uci.substring(4, 5) : 'q';

  const move = game.move({
    from: from,
    to: to,
    promotion: promo,
  });

  if (move !== null) {
    board.position(game.fen());
    syncInterface();
    fetchMovePredictions();
  }
}

// Determine rating tier label
function getRatingTierLabel(rating) {
  if (rating < 1300) return 'Novice Tier';
  if (rating <= 1450) return 'Club Improver';
  if (rating <= 1650) return 'Intermediate Club (Target)';
  if (rating <= 1850) return 'Advanced Club';
  return 'Tournament Master';
}

// Bind interactive UI buttons and sliders
function bindEventHandlers() {
  $('#btn-flip').on('click', () => board.flip());

  $('#btn-undo').on('click', () => {
    game.undo();
    board.position(game.fen());
    syncInterface();
    fetchMovePredictions();
  });

  $('#btn-reset').on('click', () => {
    game.reset();
    board.position('start');
    syncInterface();
    fetchMovePredictions();
  });

  $('#btn-play-top').on('click', () => {
    if (currentPredictions && currentPredictions.length > 0) {
      executeUciMove(currentPredictions[0].uci);
    }
  });

  $('#elo-slider').on('input', function () {
    currentRating = parseInt($(this).val(), 10);
    $('#elo-display').text(currentRating);
    $('#persona-tag').text(`${getRatingTierLabel(currentRating)} (${currentRating})`);
  });

  $('#elo-slider').on('change', () => fetchMovePredictions());

  $('#btn-load-fen').on('click', () => {
    const fen = $('#fen-input').val().trim();
    if (game.load(fen)) {
      board.position(game.fen());
      syncInterface();
      fetchMovePredictions();
    } else {
      alert('Invalid FEN position string!');
    }
  });

  $('#btn-copy-fen').on('click', function () {
    navigator.clipboard.writeText(game.fen()).then(() => {
      const btn = $(this);
      const original = btn.text();
      btn.text('✓ Copied!');
      setTimeout(() => btn.text(original), 1400);
    });
  });

  $('#btn-clear-history').on('click', () => {
    game.reset();
    board.position('start');
    syncInterface();
    fetchMovePredictions();
  });
}

// Query backend health and device
async function initTelemetry() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data.status === 'healthy') {
      const dev = data.device.toUpperCase();
      $('#telemetry-label').text(`Neural Engine Active (${dev})`);
    } else {
      $('#telemetry-label').text('Engine Degraded');
    }
  } catch {
    $('#telemetry-label').text('Connecting...');
  }
}
