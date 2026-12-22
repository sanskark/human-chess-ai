/**
 * Chessigma-Inspired Human Move Predictor Controller
 * Supports both Human Move Likelihood and Stage 8 Practical Move Ranking
 */

let game = new Chess();
let board = null;
let currentRating = 1500;
let currentMode = 'human'; // 'human' or 'practical'
let currentPredictions = [];

$(document).ready(function () {
  initChessboard();
  initTelemetry();
  bindEventHandlers();
  fetchPredictions();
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
  $(window).on('resize orientationchange', function () {
    clearTimeout(window.__resizeTimer);
    window.__resizeTimer = setTimeout(() => {
      if (board) board.resize();
    }, 120);
  });
  setTimeout(() => board.resize(), 100);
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
  fetchPredictions();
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

// Main fetch dispatcher
function fetchPredictions() {
  if (currentMode === 'practical') {
    fetchPracticalRankings();
  } else {
    fetchHumanMovePredictions();
  }
}

// Mode 1: Fetch live human likelihood predictions
async function fetchHumanMovePredictions() {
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

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    const duration = Math.round(performance.now() - startTime);
    $('#inference-latency').text(`${duration}ms neural latency`);

    currentPredictions = data.moves;
    renderHumanPredictionsCards(data.moves);
  } catch (err) {
    console.error('Human prediction error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-amber); padding: 1.5rem;">Connecting to model...</div>'
    );
  }
}

// Mode 2: Fetch Stage 8 Practical Move Rankings (Stockfish + Human)
async function fetchPracticalRankings() {
  if (game.game_over()) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Game Over</div>'
    );
    return;
  }

  $('#predictions-stack').html(
    '<div style="text-align: center; color: var(--accent-cyan); padding: 1.5rem;">Analyzing opponent psychology with Stockfish...</div>'
  );

  const startTime = performance.now();
  try {
    const response = await fetch('/api/practical', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fen: game.fen(),
        rating: currentRating,
        top_candidates: 3,
        replies: 3,
        depth: 6,
      }),
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    const duration = Math.round(performance.now() - startTime);
    $('#inference-latency').text(`${duration}ms (Stockfish + Human)`);

    currentPredictions = data.results.map(r => ({
      rank: r.rank,
      uci: r.move_uci,
      san: r.move_san,
      probability: r.human_probability,
      pct: r.human_pct,
    }));

    renderPracticalCards(data.results);
  } catch (err) {
    console.error('Practical ranking error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-rose); padding: 1.5rem;">Stockfish practical analysis unavailable. Make sure Stockfish is configured.</div>'
    );
  }
}

// Render Mode 1: Human Likely Move Cards
function renderHumanPredictionsCards(moves) {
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
  bindCardClick();
}

// Render Mode 2: Stage 8 Practical Move Cards
function renderPracticalCards(results) {
  if (!results || results.length === 0) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No legal moves</div>'
    );
    return;
  }

  let html = '';
  results.forEach((r) => {
    const isPrimary = r.rank === 1 ? 'primary-choice' : '';
    const evalStr = (r.expected_eval_cp / 100).toFixed(2);
    const evalSign = r.expected_eval_cp > 0 ? `+${evalStr}` : evalStr;
    const winRate = r.expected_win_pct.toFixed(0);

    let replyHtml = '';
    if (r.opponent_replies && r.opponent_replies.length > 0) {
      const topRep = r.opponent_replies[0];
      replyHtml = `
        <div class="reply-preview-subtext">
          Opponent: <b style="color: #ffffff;">${topRep.san}</b> (${topRep.pct}) → eval: ${topRep.eval_str}
        </div>
      `;
    }

    html += `
      <div class="prediction-item ${isPrimary}" data-uci="${r.move_uci}" title="Click to play ${r.move_san}">
        <div class="prediction-fill-layer" style="width: ${winRate}%;"></div>
        <div style="position: relative; z-index: 2; width: 100%;">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <div class="prediction-content">
              <span class="rank-ordinal">#${r.rank}</span>
              <span class="move-glyph">${r.move_san}</span>
              <span class="uci-technical-tag">${r.human_pct} human</span>
            </div>
            <div style="display: flex; gap: 0.5rem; align-items: center;">
              <span style="font-size: 0.8rem; font-family: var(--font-mono); color: var(--accent-emerald);">Win ${winRate}%</span>
              <div class="probability-pill">${evalSign}</div>
            </div>
          </div>
          ${replyHtml}
        </div>
      </div>
    `;
  });

  $('#predictions-stack').html(html);
  bindCardClick();
}

function bindCardClick() {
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
    fetchPredictions();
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
    fetchPredictions();
  });

  $('#btn-reset').on('click', () => {
    game.reset();
    board.position('start');
    syncInterface();
    fetchPredictions();
  });

  $('#btn-play-top').on('click', () => {
    if (currentPredictions && currentPredictions.length > 0) {
      executeUciMove(currentPredictions[0].uci);
    }
  });

  // Mode Toggle Handlers
  $('#btn-mode-human').on('click', function () {
    currentMode = 'human';
    $('.mode-pill').removeClass('active');
    $(this).addClass('active');
    fetchPredictions();
  });

  $('#btn-mode-practical').on('click', function () {
    currentMode = 'practical';
    $('.mode-pill').removeClass('active');
    $(this).addClass('active');
    fetchPredictions();
  });

  $('#elo-slider').on('input', function () {
    currentRating = parseInt($(this).val(), 10);
    $('#elo-display').text(currentRating);
    $('#persona-tag').text(`${getRatingTierLabel(currentRating)} (${currentRating})`);
  });

  $('#elo-slider').on('change', () => fetchPredictions());

  $('#btn-load-fen').on('click', () => {
    const fen = $('#fen-input').val().trim();
    if (game.load(fen)) {
      board.position(game.fen());
      syncInterface();
      fetchPredictions();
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
    fetchPredictions();
  });
}

// Query backend health and device
async function initTelemetry() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data.status === 'healthy') {
      const dev = data.device.toUpperCase();
      const sf = data.stockfish_loaded ? ' + Stockfish' : '';
      $('#telemetry-label').text(`Neural Engine Active (${dev}${sf})`);
    } else {
      $('#telemetry-label').text('Engine Degraded');
    }
  } catch {
    $('#telemetry-label').text('Connecting...');
  }
}
