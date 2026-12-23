/**
 * HumanChess AI — Advanced Interactive Client
 * Features:
 * 1. Visual SVG Move Arrows & Live Square Highlights
 * 2. Play vs. Human AI Sparring Mode (with organic probability sampling)
 * 3. Zero-dependency Synthetic Web Audio API Sound Effects
 * 4. Dual Mode: Human Likelihood vs Stage 8 Practical Ranker
 */

// State variables
let game = new Chess();
let board = null;
let currentRating = 1500;
let currentMode = 'human';       // 'human', 'practical', or 'compare'
let gameMode = 'analysis';       // 'analysis', 'play-white', 'play-black'
let soundEnabled = true;
let currentPredictions = [];
let audioCtx = null;
let selectedSquare = null;
let legalDests = [];

$(document).ready(function () {
  initChessboard();
  initTelemetry();
  bindEventHandlers();
  fetchPredictions();
});

// ==========================================
// 1. Synthetic Web Audio Engine (Zero Assets)
// ==========================================
function getAudioContext() {
  if (!audioCtx) {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (AudioContext) {
      audioCtx = new AudioContext();
    }
  }
  if (audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume();
  }
  return audioCtx;
}

function playSound(type) {
  if (!soundEnabled) return;
  const ctx = getAudioContext();
  if (!ctx) return;

  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.connect(gain);
  gain.connect(ctx.destination);

  if (type === 'move') {
    // Gentle woody thud
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(180, now);
    osc.frequency.exponentialRampToValueAtTime(80, now + 0.08);
    gain.gain.setValueAtTime(0.3, now);
    gain.gain.exponentialRampToValueAtTime(0.01, now + 0.08);
    osc.start(now);
    osc.stop(now + 0.08);
  } else if (type === 'capture') {
    // Sharp snap
    osc.type = 'sine';
    osc.frequency.setValueAtTime(320, now);
    osc.frequency.exponentialRampToValueAtTime(110, now + 0.1);
    gain.gain.setValueAtTime(0.4, now);
    gain.gain.exponentialRampToValueAtTime(0.01, now + 0.1);
    osc.start(now);
    osc.stop(now + 0.1);
  } else if (type === 'check') {
    // Resonant alert ping
    osc.type = 'sine';
    osc.frequency.setValueAtTime(540, now);
    osc.frequency.setValueAtTime(440, now + 0.08);
    gain.gain.setValueAtTime(0.4, now);
    gain.gain.exponentialRampToValueAtTime(0.01, now + 0.25);
    osc.start(now);
    osc.stop(now + 0.25);
  } else if (type === 'victory') {
    // Ascending victory chime
    osc.type = 'sine';
    osc.frequency.setValueAtTime(350, now);
    osc.frequency.exponentialRampToValueAtTime(600, now + 0.25);
    gain.gain.setValueAtTime(0.3, now);
    gain.gain.exponentialRampToValueAtTime(0.01, now + 0.35);
    osc.start(now);
    osc.stop(now + 0.35);
  }
}

// ==========================================
// 2. Visual SVG Move Arrows & Highlights
// ==========================================
function squareToCoordinates(sq) {
  if (!sq || sq.length < 2) return null;
  const fileChar = sq[0].toLowerCase();
  const rankNum = parseInt(sq[1], 10);
  const fileIdx = 'abcdefgh'.indexOf(fileChar);
  const rankIdx = rankNum - 1;

  if (fileIdx < 0 || rankIdx < 0) return null;

  const isBlackOrientation = board && board.orientation() === 'black';
  const col = isBlackOrientation ? 7 - fileIdx : fileIdx;
  const row = isBlackOrientation ? rankIdx : 7 - rankIdx;

  // Exact pixel coordinate in 800x800 SVG grid (each square is 100x100)
  return {
    x: col * 100 + 50,
    y: row * 100 + 50,
  };
}

function clearArrows() {
  $('#board-arrows-svg').empty();
}

function drawMoveArrow(fromSq, toSq, color = '#38bdf8') {
  clearArrows();
  const from = squareToCoordinates(fromSq);
  const to = squareToCoordinates(toSq);
  if (!from || !to) return;

  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.sqrt(dx * dx + dy * dy);
  if (dist < 10) return;

  const ux = dx / dist;
  const uy = dy / dist;
  const nx = -uy;
  const ny = ux;

  // Crisp arrow geometry (in 800x800 coordinate system)
  const ws = 11; // Shaft half-width (22px wide)
  const wh = 25; // Head half-width (50px wide)
  const lh = 36; // Head length
  const os = 20; // Origin start offset
  const ot = 18; // Target tip offset

  // Polygon vertices for smooth, contiguous arrow
  const p1x = from.x + os * ux - ws * nx;
  const p1y = from.y + os * uy - ws * ny;

  const p2x = to.x - (ot + lh) * ux - ws * nx;
  const p2y = to.y - (ot + lh) * uy - ws * ny;

  const p3x = to.x - (ot + lh) * ux - wh * nx;
  const p3y = to.y - (ot + lh) * uy - wh * ny;

  const p4x = to.x - ot * ux;
  const p4y = to.y - ot * uy;

  const p5x = to.x - (ot + lh) * ux + wh * nx;
  const p5y = to.y - (ot + lh) * uy + wh * ny;

  const p6x = to.x - (ot + lh) * ux + ws * nx;
  const p6y = to.y - (ot + lh) * uy + ws * ny;

  const p7x = from.x + os * ux + ws * nx;
  const p7y = from.y + os * uy + ws * ny;

  const pathData =
    `M ${p1x.toFixed(1)} ${p1y.toFixed(1)} ` +
    `L ${p2x.toFixed(1)} ${p2y.toFixed(1)} ` +
    `L ${p3x.toFixed(1)} ${p3y.toFixed(1)} ` +
    `L ${p4x.toFixed(1)} ${p4y.toFixed(1)} ` +
    `L ${p5x.toFixed(1)} ${p5y.toFixed(1)} ` +
    `L ${p6x.toFixed(1)} ${p6y.toFixed(1)} ` +
    `L ${p7x.toFixed(1)} ${p7y.toFixed(1)} ` +
    `A ${ws} ${ws} 0 0 1 ${p1x.toFixed(1)} ${p1y.toFixed(1)} Z`;

  const svg = document.getElementById('board-arrows-svg');
  if (!svg) return;

  // Origin square subtle disc
  const originDisc = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
  originDisc.setAttribute('cx', from.x);
  originDisc.setAttribute('cy', from.y);
  originDisc.setAttribute('r', '16');
  originDisc.setAttribute('fill', color);
  originDisc.setAttribute('opacity', '0.4');
  svg.appendChild(originDisc);

  // Arrow body path
  const arrowPath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  arrowPath.setAttribute('d', pathData);
  arrowPath.setAttribute('fill', color);
  arrowPath.setAttribute('opacity', '0.88');
  arrowPath.setAttribute('stroke', '#090d14');
  arrowPath.setAttribute('stroke-width', '2');
  arrowPath.setAttribute('stroke-linejoin', 'round');
  svg.appendChild(arrowPath);
}

function highlightSquares(fromSq, toSq) {
  $('.square-55d63').removeClass('highlight-target highlight-source');
  if (fromSq) $(`.square-${fromSq}`).addClass('highlight-source');
  if (toSq) $(`.square-${toSq}`).addClass('highlight-target');
}

function clearSquareHighlights() {
  $('.square-55d63').removeClass('highlight-target highlight-source');
}

// ==========================================
// 3. Chessboard Setup, Click-to-Move & Drag
// ==========================================
function clearSelection() {
  selectedSquare = null;
  legalDests = [];
  $('.square-55d63').removeClass('selected-square');
  $('.legal-dest-indicator').remove();
}

function selectSquare(sq) {
  clearSelection();
  selectedSquare = sq;
  $(`.square-${sq}`).addClass('selected-square');

  const moves = game.moves({ square: sq, verbose: true });
  legalDests = moves;

  moves.forEach((m) => {
    const isCapture = m.captured || game.get(m.to) !== null;
    const targetEl = $(`.square-${m.to}`);
    if (isCapture) {
      targetEl.append('<div class="legal-dest-indicator legal-dest-capture"></div>');
    } else {
      targetEl.append('<div class="legal-dest-indicator legal-dest-dot"></div>');
    }
  });
}

function handleSquareClick(sq) {
  if (!isHumanTurn() || game.game_over()) return;

  // Case A: A piece is already selected
  if (selectedSquare !== null) {
    // 1. Tapping the same square deselects
    if (sq === selectedSquare) {
      clearSelection();
      return;
    }

    // 2. Tapping a legal destination square executes the move
    const targetMove = legalDests.find((m) => m.to === sq);
    if (targetMove) {
      const from = selectedSquare;
      const promo = targetMove.promotion || 'q';
      clearSelection();
      executeMove(from + sq + (promo !== 'q' ? promo : ''));
      return;
    }

    // 3. Tapping another friendly piece switches selection
    const pieceOnSq = game.get(sq);
    if (pieceOnSq && pieceOnSq.color === game.turn()) {
      selectSquare(sq);
      return;
    }

    // 4. Tapping any invalid square deselects
    clearSelection();
    return;
  }

  // Case B: No piece selected yet — check if tapped square has active player's piece
  const pieceOnSq = game.get(sq);
  if (pieceOnSq && pieceOnSq.color === game.turn()) {
    selectSquare(sq);
  }
}

function initChessboard() {
  const config = {
    draggable: true,
    position: 'start',
    onDragStart: handleDragStart,
    onDrop: handleDrop,
    onSnapEnd: handleSnapEnd,
    snapbackSpeed: 0, // Zero animation delay: piece will not visually jump or move in place on click
    snapSpeed: 100,
    pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png',
  };
  board = Chessboard('board', config);

  // Click-to-Move: Listen on squares (captures empty squares and touch taps)
  $('#board').on('pointerdown click', '.square-55d63', function (e) {
    const sq = $(this).attr('data-square') || $(this).data('square');
    if (sq) {
      // If a piece is already selected, handle tap on target square
      if (selectedSquare) {
        handleSquareClick(sq);
      }
    }
  });

  $(window).on('resize orientationchange', function () {
    clearTimeout(window.__resizeTimer);
    window.__resizeTimer = setTimeout(() => {
      if (board) {
        board.resize();
        redrawPrimaryArrow();
      }
    }, 120);
  });
  setTimeout(() => board.resize(), 100);
}

function handleDragStart(source, piece) {
  if (game.game_over()) return false;

  // If a piece is already selected, and user clicks an opponent's piece to capture it
  if (selectedSquare && legalDests.some((m) => m.to === source)) {
    handleSquareClick(source);
    return false; // Execute capture immediately without dragging opponent piece
  }

  // In Sparring mode, only allow human player to move their side
  if (gameMode === 'play-white' && game.turn() !== 'w') return false;
  if (gameMode === 'play-black' && game.turn() !== 'b') return false;

  // Standard turn check
  if (
    (game.turn() === 'w' && piece.search(/^b/) !== -1) ||
    (game.turn() === 'b' && piece.search(/^w/) !== -1)
  ) {
    return false;
  }

  // Align dragged piece exactly over the square so piece doesn't jump on click
  setTimeout(() => {
    const $sq = $(`.square-${source}`);
    if ($sq.length) {
      const offset = $sq.offset();
      $('body > .piece-417db').offset(offset);
    }
  }, 0);
}

function handleDrop(source, target) {
  // If dropped on the same square (or clicked without dragging):
  // Treat as click-to-select!
  if (source === target || target === 'offboard') {
    handleSquareClick(source);
    return 'snapback';
  }

  // Otherwise, user dragged the piece to another square
  clearSelection();
  const isCapture = game.get(target) !== null;
  const move = game.move({
    from: source,
    to: target,
    promotion: 'q',
  });

  if (move === null) {
    // If drag was illegal, check if target square was clicked as part of click-to-move
    if (selectedSquare && handleSquareClick(target)) {
      return;
    }
    return 'snapback';
  }

  // Play appropriate sound
  if (game.in_check()) {
    playSound('check');
  } else if (isCapture) {
    playSound('capture');
  } else {
    playSound('move');
  }

  highlightSquares(source, target);
  syncInterface();

  // If in Sparring mode, trigger AI reply
  if (gameMode !== 'analysis' && !game.game_over()) {
    handleAiSparringTurn();
  } else {
    fetchPredictions();
  }
}

function handleSnapEnd() {
  board.position(game.fen());
}

// ==========================================
// 4. Play vs. Human AI Sparring Mode
// ==========================================
function isHumanTurn() {
  if (gameMode === 'analysis') return true;
  if (gameMode === 'play-white') return game.turn() === 'w';
  if (gameMode === 'play-black') return game.turn() === 'b';
  return true;
}

async function handleAiSparringTurn() {
  $('#telemetry-label').text('Human AI is thinking...');
  $('#predictions-stack').html(
    '<div style="text-align: center; color: var(--accent-cyan); padding: 1.5rem;">Opponent is selecting a move...</div>'
  );

  const delayMs = 400 + Math.random() * 400; // Human-like thinking pause
  await new Promise((r) => setTimeout(r, delayMs));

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

    if (!response.ok) throw new Error('AI prediction failed');
    const data = await response.json();
    const moves = data.moves;

    if (!moves || moves.length === 0) return;

    // Sample move: 75% choose #1, 20% choose #2, 5% choose #3 for realistic variety
    let chosen = moves[0];
    const rand = Math.random();
    if (moves.length >= 2 && rand > 0.75 && rand <= 0.95) {
      chosen = moves[1];
    } else if (moves.length >= 3 && rand > 0.95) {
      chosen = moves[2];
    }

    const from = chosen.uci.substring(0, 2);
    const to = chosen.uci.substring(2, 4);
    const promo = chosen.uci.length > 4 ? chosen.uci.substring(4, 5) : 'q';

    const isCapture = game.get(to) !== null;
    game.move({ from, to, promotion: promo });

    board.position(game.fen());

    if (game.in_check()) {
      playSound('check');
    } else if (isCapture) {
      playSound('capture');
    } else {
      playSound('move');
    }

    highlightSquares(from, to);
    syncInterface();
    fetchPredictions();
  } catch (err) {
    console.error('Sparring error:', err);
  } finally {
    initTelemetry();
  }
}

// ==========================================
// 5. Interface Synchronization & Game Over
// ==========================================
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
    showGameOverModal('Checkmate!', alertText, '🏆');
    playSound('victory');
  } else if (game.in_draw()) {
    alertText = 'Draw!';
    showGameOverModal('Game Drawn', 'Drawn by stalemate or repetition.', '🤝');
  } else if (game.in_check()) {
    alertText = '⚠️ Check!';
  }
  $('#board-alert').text(alertText);

  // Sync FEN & PGN inputs
  $('#share-fen-input').val(game.fen());
  $('#share-pgn-input').val(game.pgn());

  // Game notation log
  renderNotationTerminal();
}

function showGameOverModal(title, message, icon = '🏆') {
  $('#modal-title').text(title);
  $('#modal-message').text(message);
  $('#modal-icon').text(icon);
  $('#game-over-modal').removeClass('hidden');
}

function hideGameOverModal() {
  $('#game-over-modal').addClass('hidden');
}

// Render clean notation log in pairs (horizontal ribbon)
function renderNotationTerminal() {
  const history = game.history();
  if (history.length === 0) {
    $('#history-terminal').html('<span class="history-placeholder">Moves will appear here as played...</span>');
    return;
  }

  let html = '';
  for (let i = 0; i < history.length; i += 2) {
    const moveNum = Math.floor(i / 2) + 1;
    const whiteMove = history[i];
    const blackMove = history[i + 1] || '';
    html += `
      <span class="ribbon-pair">
        <span class="ribbon-num">${moveNum}.</span>
        <span class="ribbon-move">${whiteMove}</span>
        ${blackMove ? `<span class="ribbon-move ribbon-black">${blackMove}</span>` : ''}
      </span>
    `;
  }
  $('#history-terminal').html(html);

  const container = document.getElementById('history-terminal');
  if (container) {
    container.scrollLeft = container.scrollWidth;
  }
}

// ==========================================
// 6. Fetch Predictions & Renderings
// ==========================================
function fetchPredictions() {
  if (currentMode === 'compare') {
    fetchHeadToHeadComparison();
  } else if (currentMode === 'practical') {
    fetchPracticalRankings();
    updateLiveEval();
  } else {
    fetchHumanMovePredictions();
    updateLiveEval();
  }
}

let isEvalUpdating = false;
async function updateLiveEval() {
  if (isEvalUpdating || game.game_over()) return;
  isEvalUpdating = true;
  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fen: game.fen(),
        rating: currentRating,
        depth: 4,
      }),
    });
    if (!res.ok) return;
    const data = await res.json();
    const winPct = Math.max(5, Math.min(95, data.win_pct_white));
    $('#eval-bar-fill').css('height', `${winPct}%`);
    $('#eval-bar-text').text(data.engine_eval);
  } catch (e) {
    // Non-blocking background eval update
  } finally {
    isEvalUpdating = false;
  }
}

async function fetchHeadToHeadComparison() {
  if (game.game_over()) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Game Over</div>'
    );
    clearArrows();
    return;
  }

  $('#predictions-stack').html(
    '<div style="text-align: center; color: var(--accent-cyan); padding: 1.5rem;">Dual Move Analysis...</div>'
  );

  const startTime = performance.now();
  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fen: game.fen(),
        rating: currentRating,
        depth: 6,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const duration = Math.round(performance.now() - startTime);
    $('#inference-latency').text(`${duration}ms dual analysis`);

    const winPct = Math.max(5, Math.min(95, data.win_pct_white));
    $('#eval-bar-fill').css('height', `${winPct}%`);
    $('#eval-bar-text').text(data.engine_eval);

    renderHeadToHeadCard(data);
  } catch (err) {
    console.error('Compare error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-amber); padding: 1.5rem;">Evaluation failed</div>'
    );
  }
}

function renderHeadToHeadCard(data) {
  const human = data.human_top || { san: '—', pct: '0%' };
  const engine = data.engine_top || { san: '—' };
  const isAgree = data.agreement;

  const badgeHtml = isAgree
    ? '<div class="compare-badge-agreement">🟢 Consensus: Human & Principled Agree</div>'
    : '<div class="compare-badge-divergence">⚡ Human Tactical Divergence Detected</div>';

  const html = `
    <div class="compare-container">
      ${badgeHtml}
      <div class="compare-card-grid">
        <div class="compare-col">
          <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">🧠 Human Choice</div>
          <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff;">${human.san}</div>
          <div style="font-size: 0.75rem; color: var(--accent-cyan); font-family: var(--font-mono);">${human.pct || (human.probability ? (human.probability * 100).toFixed(1) + '%' : '')} probability</div>
        </div>
        <div class="compare-col">
          <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">♟️ Principled Choice</div>
          <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff;">${engine.san}</div>
          <div style="font-size: 0.75rem; color: var(--accent-emerald); font-family: var(--font-mono);">${data.engine_eval} evaluation</div>
        </div>
      </div>
      <div class="win-chance-meter-wrap">
        <div style="display: flex; justify-content: space-between; font-size: 0.75rem;">
          <span style="color: var(--text-dim);">White Win Chance:</span>
          <span style="font-family: var(--font-mono); font-weight: 700; color: #ffffff;">${data.win_pct_white}%</span>
        </div>
        <div style="width: 100%; height: 6px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 0.2rem;">
          <div style="width: ${data.win_pct_white}%; height: 100%; background: var(--accent-cyan); border-radius: 999px;"></div>
        </div>
      </div>
    </div>
  `;
  $('#predictions-stack').html(html);

  clearArrows();
  if (data.human_top && data.human_top.uci) {
    const from = data.human_top.uci.substring(0, 2);
    const to = data.human_top.uci.substring(2, 4);
    drawStudioArrow(from, to, '#38bdf8');
  }
}

async function fetchHumanMovePredictions() {
  if (game.game_over()) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Game Over</div>'
    );
    clearArrows();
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
    redrawPrimaryArrow();
  } catch (err) {
    console.error('Human prediction error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-amber); padding: 1.5rem;">Model connecting...</div>'
    );
  }
}

async function fetchPracticalRankings() {
  if (game.game_over()) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">Game Over</div>'
    );
    clearArrows();
    return;
  }

  $('#predictions-stack').html(
    '<div style="text-align: center; color: var(--accent-cyan); padding: 1.5rem;">Computing psychological expected outcome...</div>'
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

    currentPredictions = data.results.map((r) => ({
      rank: r.rank,
      uci: r.move_uci,
      san: r.move_san,
      probability: r.human_probability,
      pct: r.human_pct,
    }));

    renderPracticalCards(data.results);
    redrawPrimaryArrow();
  } catch (err) {
    console.error('Practical ranking error:', err);
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--accent-rose); padding: 1.5rem;">Stockfish analysis unavailable.</div>'
    );
  }
}

function redrawPrimaryArrow() {
  if (currentPredictions && currentPredictions.length > 0) {
    const topUci = currentPredictions[0].uci;
    const from = topUci.substring(0, 2);
    const to = topUci.substring(2, 4);
    const color = currentMode === 'practical' ? '#10b981' : '#00d2ff';
    drawMoveArrow(from, to, color);
  } else {
    clearArrows();
  }
}

function renderHumanPredictionsCards(moves) {
  if (!moves || moves.length === 0) {
    $('#predictions-stack').html(
      '<div style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No legal moves</div>'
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
  bindCardInteractions();
}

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
          Anticipated: <b style="color: #ffffff;">${topRep.san}</b> (${topRep.pct}) → eval: ${topRep.eval_str}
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
              <span style="font-size: 0.78rem; font-family: var(--font-mono); color: var(--accent-emerald);">Win ${winRate}%</span>
              <div class="probability-pill">${evalSign}</div>
            </div>
          </div>
          ${replyHtml}
        </div>
      </div>
    `;
  });

  $('#predictions-stack').html(html);
  bindCardInteractions();
}

function bindCardInteractions() {
  // Hover to preview move arrow & highlight square
  $('.prediction-item').on('mouseenter', function () {
    const uci = $(this).data('uci');
    const from = uci.substring(0, 2);
    const to = uci.substring(2, 4);
    drawMoveArrow(from, to, '#38bdf8');
    highlightSquares(from, to);
  });

  $('.prediction-item').on('mouseleave', function () {
    redrawPrimaryArrow();
    clearSquareHighlights();
  });

  // Click card to execute move
  $('.prediction-item').on('click', function () {
    const uci = $(this).data('uci');
    executeMove(uci);
  });
}

function executeMove(uci) {
  const from = uci.substring(0, 2);
  const to = uci.substring(2, 4);
  const promo = uci.length > 4 ? uci.substring(4, 5) : 'q';

  const isCapture = game.get(to) !== null;
  const move = game.move({ from, to, promotion: promo });

  if (move !== null) {
    board.position(game.fen());

    if (game.in_check()) {
      playSound('check');
    } else if (isCapture) {
      playSound('capture');
    } else {
      playSound('move');
    }

    highlightSquares(from, to);
    syncInterface();

    if (gameMode !== 'analysis' && !game.game_over()) {
      handleAiSparringTurn();
    } else {
      fetchPredictions();
    }
  }
}

// Rating tier helper
function getRatingTierLabel(rating) {
  if (rating < 1300) return 'Novice Tier';
  if (rating <= 1450) return 'Club Improver';
  if (rating <= 1650) return 'Intermediate Club (Target)';
  if (rating <= 1850) return 'Advanced Club';
  return 'Tournament Master';
}

function updateRating(elo) {
  currentRating = elo;
  $('#elo-display').text(elo);
  $('#rating-badge-label').text(`${elo} Elo`);
  $('#persona-tag').text(`${getRatingTierLabel(elo)} (${elo})`);
}

// ==========================================
// 7. Event Handlers
// ==========================================
function bindEventHandlers() {
  $('#btn-flip').on('click', () => {
    board.flip();
    clearSelection();
    redrawPrimaryArrow();
  });

  $('#btn-undo').on('click', () => {
    clearSelection();
    game.undo();
    if (gameMode !== 'analysis') game.undo(); // Undo user + AI move
    board.position(game.fen());
    clearSquareHighlights();
    syncInterface();
    fetchPredictions();
  });

  $('#btn-reset').on('click', () => {
    resetGame();
  });

  $('#btn-play-top').on('click', () => {
    if (currentPredictions && currentPredictions.length > 0) {
      executeMove(currentPredictions[0].uci);
    }
  });

  // Sound Toggle
  $('#btn-sound-toggle').on('click', function () {
    soundEnabled = !soundEnabled;
    $(this).text(soundEnabled ? '🔊' : '🔇');
    $(this).attr('title', soundEnabled ? 'Audio Enabled' : 'Audio Muted');
  });

  // Mode Toggle (Human Likelihood vs Practical Ranker)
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

  $('#btn-mode-compare').on('click', function () {
    currentMode = 'compare';
    $('.mode-pill').removeClass('active');
    $(this).addClass('active');
    fetchPredictions();
  });

  // Rating Modal Handlers
  $('#btn-rating-selector').on('click', () => {
    $('#rating-modal').removeClass('hidden');
  });

  $('#btn-close-rating, #btn-confirm-rating').on('click', () => {
    $('#rating-modal').addClass('hidden');
    fetchPredictions();
  });

  $('.preset-pill').on('click', function () {
    const elo = parseInt($(this).data('elo'), 10);
    $('.preset-pill').removeClass('active');
    $(this).addClass('active');
    updateRating(elo);
    $('#elo-slider').val(elo);
    fetchPredictions();
  });

  $('#elo-slider').on('input', function () {
    const elo = parseInt($(this).val(), 10);
    $('.preset-pill').removeClass('active');
    $(`.preset-pill[data-elo="${elo}"]`).addClass('active');
    updateRating(elo);
  });

  $('#elo-slider').on('change', () => fetchPredictions());

  // Share / FEN / PGN Modal Handlers
  $('#btn-open-share').on('click', () => {
    $('#share-fen-input').val(game.fen());
    $('#share-pgn-input').val(game.pgn() || '1. ...');
    $('#load-fen-input').val('');
    $('#share-fen-modal').removeClass('hidden');
  });

  $('#btn-close-share').on('click', () => {
    $('#share-fen-modal').addClass('hidden');
  });

  $('#btn-copy-fen').on('click', function () {
    navigator.clipboard.writeText(game.fen()).then(() => {
      const btn = $(this);
      const orig = btn.text();
      btn.text('✓ Copied!');
      setTimeout(() => btn.text(orig), 1400);
    });
  });

  $('#btn-copy-pgn').on('click', function () {
    const pgnText = game.pgn() || game.fen();
    navigator.clipboard.writeText(pgnText).then(() => {
      const btn = $(this);
      const orig = btn.text();
      btn.text('✓ Copied!');
      setTimeout(() => btn.text(orig), 1400);
    });
  });

  $('#btn-load-fen').on('click', () => {
    const fen = $('#load-fen-input').val().trim();
    if (game.load(fen)) {
      board.position(game.fen());
      clearSelection();
      clearSquareHighlights();
      $('#share-fen-modal').addClass('hidden');
      syncInterface();
      fetchPredictions();
    } else {
      alert('Invalid FEN position string!');
    }
  });

  // Opening Traps Modal Handlers
  $('#btn-open-traps').on('click', () => {
    loadOpeningTraps();
  });

  $('#btn-close-traps').on('click', () => {
    $('#traps-modal').addClass('hidden');
  });

  // Sparring Mode Bar Tabs
  $('.mode-tab').on('click', function () {
    const selectedMode = $(this).data('game-mode');
    gameMode = selectedMode;
    $('.mode-tab').removeClass('active');
    $(this).addClass('active');

    resetGame();

    if (gameMode === 'play-black') {
      board.orientation('black');
      // AI makes opening move as White
      handleAiSparringTurn();
    } else {
      board.orientation('white');
    }
  });

  // Clear move history
  $('#btn-clear-history').on('click', () => resetGame());

  // Game Over Modal Rematch
  $('#btn-modal-rematch').on('click', () => {
    hideGameOverModal();
    resetGame();
  });

  // Modal Backdrop Click Dismissal
  $('.modal-overlay').on('click', function (e) {
    if (e.target === this) {
      $(this).addClass('hidden');
    }
  });
}

function resetGame() {
  clearSelection();
  game.reset();
  board.position('start');
  clearSquareHighlights();
  clearArrows();
  hideGameOverModal();
  syncInterface();
  fetchPredictions();
}

// Telemetry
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

// ==========================================
// 8. Option 2: Psychological Game Reviewer
// ==========================================
let activeReview = null;
let currentReviewIndex = -1;

const DEMO_PGN = `[Event "Rated Blitz game"]
[Site "https://lichess.org/demo"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d3 d6 6. O-O O-O 7. h3 h6 8. Re1 a6 9. Nbd2 Ba7 10. Nf1 Be6 11. Bb3 Qd7 12. Ng3 Rad8 13. Nh4 d5 1-0`;

function bindReviewHandlers() {
  $('#btn-open-review').on('click', () => {
    $('#pgn-review-modal').removeClass('hidden');
  });

  $('#btn-close-review').on('click', () => {
    $('#pgn-review-modal').addClass('hidden');
  });

  $('#btn-load-sample-pgn').on('click', () => {
    $('#pgn-textarea').val(DEMO_PGN);
  });

  $('#btn-run-review').on('click', async () => {
    const pgn = $('#pgn-textarea').val().trim();
    if (!pgn) {
      alert('Please paste a PGN game or click Load Sample.');
      return;
    }

    $('#btn-run-review').text('Analyzing Game...').prop('disabled', true);
    try {
      const res = await fetch('/api/review', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pgn: pgn,
          rating: currentRating,
          depth: 4,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Review failed');
      }

      const reviewData = await res.json();
      $('#pgn-review-modal').addClass('hidden');
      launchReviewMode(reviewData);
    } catch (err) {
      alert(`Review error: ${err.message}`);
    } finally {
      $('#btn-run-review').text('Start Review').prop('disabled', false);
    }
  });

  $('#btn-exit-review').on('click', () => {
    exitReviewMode();
  });

  // Keyboard navigation for review (Left / Right Arrow)
  $(document).on('keydown', (e) => {
    if (!activeReview) return;
    if (e.key === 'ArrowRight' && currentReviewIndex < activeReview.moves.length - 1) {
      goToReviewStep(currentReviewIndex + 1);
    } else if (e.key === 'ArrowLeft' && currentReviewIndex > 0) {
      goToReviewStep(currentReviewIndex - 1);
    }
  });
}

function launchReviewMode(data) {
  activeReview = data;
  currentReviewIndex = -1;

  // Render summary card
  const s = data.summary;
  const summaryHtml = `
    <div style="font-weight: 700; color: #fff; margin-bottom: 0.35rem;">
      ${s.white_player} vs ${s.black_player} (${s.result})
    </div>
    <div class="review-stat-grid">
      <div class="review-stat-card">
        <div class="review-stat-val">${s.white_human_match_pct}</div>
        <div class="review-stat-lbl">White Human Match</div>
        <div style="font-size: 0.68rem; color: var(--text-dim); margin-top: 2px;">
          Avg loss: ${s.white_avg_cp_loss} cp | 🔴 ${s.white_blunders}
        </div>
      </div>
      <div class="review-stat-card">
        <div class="review-stat-val">${s.black_human_match_pct}</div>
        <div class="review-stat-lbl">Black Human Match</div>
        <div style="font-size: 0.68rem; color: var(--text-dim); margin-top: 2px;">
          Avg loss: ${s.black_avg_cp_loss} cp | 🔴 ${s.black_blunders}
        </div>
      </div>
    </div>
  `;
  $('#review-summary-content').html(summaryHtml);
  $('#review-summary-panel').removeClass('hidden');

  // Render notation chips with classification icons
  let notationHtml = '';
  data.moves.forEach((m, idx) => {
    const isWhite = m.turn === 'white';
    if (isWhite) {
      notationHtml += `<span style="color: var(--text-muted); font-size: 0.72rem; margin-left: 0.35rem;">${m.move_num}.</span>`;
    }
    notationHtml += `
      <span class="review-move-chip" data-step="${idx}" id="chip-${idx}">
        ${m.san} ${m.classification_icon}
      </span>
    `;
  });

  $('#history-header-title').text('Review Game Moves (Click to step)');
  $('#history-terminal').html(notationHtml);

  // Bind move chip clicks
  $('.review-move-chip').on('click', function () {
    const step = parseInt($(this).data('step'), 10);
    goToReviewStep(step);
  });

  // Step to the first move
  if (data.moves.length > 0) {
    goToReviewStep(0);
  }
}

function goToReviewStep(idx) {
  if (!activeReview || idx < 0 || idx >= activeReview.moves.length) return;
  currentReviewIndex = idx;
  const m = activeReview.moves[idx];

  $('.review-move-chip').removeClass('active-step');
  $(`#chip-${idx}`).addClass('active-step');

  // Load board state after this move
  game.load(m.fen_after);
  board.position(m.fen_after);

  // Highlight and draw arrow for the move played
  const from = m.uci.substring(0, 2);
  const to = m.uci.substring(2, 4);
  drawMoveArrow(from, to, '#38bdf8');
  highlightSquares(from, to);

  // Update turn & alerts
  syncInterface();

  // Show commentary in prediction stack
  const commentHtml = `
    <div style="background: rgba(0,0,0,0.3); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 1rem;">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
        <span style="font-weight: 800; font-size: 1.2rem; color: #fff;">
          ${m.move_num}${m.turn === 'white' ? '.' : '...'} ${m.san} ${m.classification_icon}
        </span>
        <span class="persona-tag" style="text-transform: uppercase;">${m.classification}</span>
      </div>
      <div style="font-size: 0.85rem; color: var(--text-dim); margin-bottom: 0.85rem; line-height: 1.5;">
        ${m.commentary}
      </div>
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; font-size: 0.78rem;">
        <div class="review-stat-card">
          <div style="color: var(--text-muted); font-size: 0.7rem;">Expected Human #1</div>
          <div style="font-weight: 700; color: var(--accent-cyan); font-size: 1rem;">${m.best_human_move}</div>
          <div style="color: var(--text-dim); font-size: 0.7rem;">Played by ${m.human_pct} of Elo 1500s</div>
        </div>
        <div class="review-stat-card">
          <div style="color: var(--text-muted); font-size: 0.7rem;">Stockfish Engine #1</div>
          <div style="font-weight: 700; color: var(--accent-emerald); font-size: 1rem;">${m.best_engine_move}</div>
          <div style="color: var(--text-dim); font-size: 0.7rem;">Centipawn Loss: ${m.eval_loss_cp} cp</div>
        </div>
      </div>
    </div>
  `;
  $('#predictions-stack').html(commentHtml);
}

function exitReviewMode() {
  activeReview = null;
  currentReviewIndex = -1;
  $('#review-summary-panel').addClass('hidden');
  $('#history-header-title').text('Game Notation');
  resetGame();
}

// Bind review handlers at launch
$(document).ready(function () {
  bindReviewHandlers();
});

// ==========================================
// 9. Option A: Opening Traps & Heatmap
// ==========================================
async function loadOpeningTraps() {
  $('#traps-modal').removeClass('hidden');
  $('#traps-list').html(
    `<div style="text-align: center; color: var(--accent-cyan); padding: 1.5rem;">Analyzing opening traps for Elo ${currentRating}...</div>`
  );

  try {
    const res = await fetch(`/api/openings/traps?rating=${currentRating}`);
    if (!res.ok) throw new Error('Failed to load traps');
    const traps = await res.json();
    renderOpeningTrapsList(traps);
  } catch (err) {
    $('#traps-list').html(
      '<div style="text-align: center; color: var(--accent-amber); padding: 1.5rem;">Could not load opening traps.</div>'
    );
  }
}

function renderOpeningTrapsList(traps) {
  let html = '';
  traps.forEach((t) => {
    const dangerClass = t.danger_level === 'CRITICAL' ? 'danger-pill-critical' : 'danger-pill-high';
    const blunderProb = (t.blunder_move.prob * 100).toFixed(1);

    html += `
      <div class="trap-card" data-fen="${t.fen}">
        <div class="trap-card-header">
          <div style="display: flex; align-items: center; gap: 0.45rem;">
            <span class="trap-title">${t.name}</span>
            <span class="trap-eco">${t.eco}</span>
          </div>
          <span class="${dangerClass}">${t.danger_level} RISK</span>
        </div>
        <div style="font-size: 0.78rem; color: var(--text-dim);">${t.opening_name} — ${t.description}</div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.2rem;">
          <div style="font-size: 0.75rem; color: var(--accent-rose);">
            Blunder: <b>${t.blunder_move.san}</b> (${blunderProb}% of humans play this)
          </div>
          <span style="font-size: 0.72rem; color: var(--accent-cyan);">Click to Load ➔</span>
        </div>
      </div>
    `;
  });
  $('#traps-list').html(html);

  $('.trap-card').on('click', function () {
    const fen = $(this).data('fen');
    game.load(fen);
    board.position(fen);
    $('#traps-modal').addClass('hidden');
    syncInterface();
    fetchPredictions();
  });
}


