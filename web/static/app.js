/* ═══════════════════════════════════════════════════════════════
   NHL Predictions — front-end app
   ═══════════════════════════════════════════════════════════════ */
const root = document.getElementById('pageRoot');
const CY = '#00B4D8', GREEN = '#10B981', YELLOW = '#F59E0B', RED = '#EF4444', BLUE = '#3B82F6';
let charts = [];

// ── utils ────────────────────────────────────────────────
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const pct0 = x => (x == null ? '—' : `${Math.round(x * 100)}%`);
const signed = (x, d = 1) => (x == null ? '—' : `${x >= 0 ? '+' : ''}${Number(x).toFixed(d)}`);
async function api(path) { const r = await fetch(path); if (!r.ok) throw new Error(`${path} → ${r.status}`); return r.json(); }
function destroyCharts() { charts.forEach(c => c.destroy()); charts = []; }
function spinner() { return '<div class="spinner"></div>'; }
function notice(msg, cls = 'info') { return `<div class="notice ${cls}">${esc(msg)}</div>`; }
function confClass(c) { return c >= 65 ? 'conf-high' : c >= 55 ? 'conf-med' : 'conf-low'; }
function chipClass(form) { return 'chip ' + form.toLowerCase().replace(/\s+/g, '-'); }

const CHART_DEFAULTS = {
  responsive: true, maintainAspectRatio: false,
  animation: { duration: 900, easing: 'easeOutQuart' },
  plugins: { legend: { labels: { color: '#F4F7FB', font: { family: 'Barlow' } } } },
  scales: {
    x: { ticks: { color: '#93A1B5' }, grid: { color: 'rgba(255,255,255,0.06)' } },
    y: { ticks: { color: '#93A1B5' }, grid: { color: 'rgba(255,255,255,0.06)' } },
  },
};
const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

if (window.Chart) {
  Chart.defaults.font.family = 'Barlow';
  Chart.defaults.color = '#93A1B5';
  Chart.defaults.elements.bar.borderRadius = 6;
  Chart.defaults.elements.bar.borderSkipped = false;
  Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(13,21,38,0.95)';
  Chart.defaults.plugins.tooltip.borderColor = 'rgba(255,255,255,0.12)';
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
}

// transient toast (bottom-right)
let _toastEl = null, _toastTimer = null;
function toast(msg) {
  if (!_toastEl) { _toastEl = el('div', 'toast'); document.body.appendChild(_toastEl); }
  _toastEl.textContent = msg;
  requestAnimationFrame(() => _toastEl.classList.add('show'));
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => _toastEl.classList.remove('show'), 2600);
}

// ── NHL team colours (vivid-on-dark) → [primary, secondary] ──
const TEAM_COLORS = {
  'Anaheim Ducks': ['#F47A38', '#B9975B'], 'Boston Bruins': ['#FCB514', '#111111'],
  'Buffalo Sabres': ['#2F6FE0', '#FCB514'], 'Calgary Flames': ['#F0453E', '#F1BE48'],
  'Carolina Hurricanes': ['#E1213A', '#7B99AC'], 'Chicago Blackhawks': ['#E51A38', '#FF671B'],
  'Colorado Avalanche': ['#A23A57', '#4C90C4'], 'Columbus Blue Jackets': ['#2E5FA3', '#E1213A'],
  'Dallas Stars': ['#1AA85A', '#8F8F8C'], 'Detroit Red Wings': ['#E23140', '#D8DBE0'],
  'Edmonton Oilers': ['#FF580A', '#2F6FE0'], 'Florida Panthers': ['#E03A3E', '#B9975B'],
  'Los Angeles Kings': ['#B0B7BC', '#E2E4E6'], 'Minnesota Wild': ['#1EA362', '#C8324A'],
  'Montreal Canadiens': ['#E11B38', '#2F6FE0'], 'Montréal Canadiens': ['#E11B38', '#2F6FE0'],
  'Nashville Predators': ['#FFB81C', '#2F6FE0'], 'New Jersey Devils': ['#E23140', '#111111'],
  'New York Islanders': ['#F26722', '#2F6FE0'], 'New York Rangers': ['#2A6FE0', '#E1213A'],
  'Ottawa Senators': ['#E1213A', '#C69214'], 'Philadelphia Flyers': ['#FA4616', '#111111'],
  'Pittsburgh Penguins': ['#FCB514', '#D8DBE0'], 'San Jose Sharks': ['#10C4C4', '#E57200'],
  'Seattle Kraken': ['#6BD3E0', '#99D9D9'], 'St. Louis Blues': ['#3A78E0', '#FCB514'],
  'St Louis Blues': ['#3A78E0', '#FCB514'], 'Tampa Bay Lightning': ['#3A78E0', '#D8DBE0'],
  'Toronto Maple Leafs': ['#2C7FE0', '#D8DBE0'], 'Vancouver Canucks': ['#2F7FE0', '#10A85A'],
  'Vegas Golden Knights': ['#D4AF57', '#8C9196'], 'Washington Capitals': ['#E1213A', '#2F6FE0'],
  'Winnipeg Jets': ['#2A6FE0', '#8C9196'], 'Utah Hockey Club': ['#6CACE4', '#8C9196'],
  'Utah Mammoth': ['#6CACE4', '#8C9196'], 'Arizona Coyotes': ['#8C2633', '#DDCBA4'],
};
const teamPair = n => TEAM_COLORS[n] || ['#22D3EE', '#3B82F6'];
const teamCol = n => teamPair(n)[0];
// Colours for two teams side by side: if both primaries are close (DET/NJD reds),
// the second team switches to its secondary colour so bars stay readable.
function matchColors(a, b) {
  const ca = teamCol(a), [pb, sb] = teamPair(b);
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const dist = (x, y) => Math.hypot(...rgb(x).map((v, i) => v - rgb(y)[i]));
  return [ca, dist(ca, pb) < 90 ? sb : pb];
}
const teamDot = n => `<span class="team-dot" style="color:${teamCol(n)}"></span>${esc(n)}`;

// ── count-up (animates the first number inside an element) ──
function animateCounts(scope) {
  scope.querySelectorAll('[data-count]:not([data-done])').forEach(el => {
    const raw = el.textContent;
    const m = raw.match(/-?\d[\d,]*\.?\d*/);
    if (!m) return;
    el.setAttribute('data-done', '1');
    if (REDUCED) return;
    const numStr = m[0].replace(/,/g, '');
    const target = parseFloat(numStr);
    const decimals = (numStr.split('.')[1] || '').length;
    const pre = raw.slice(0, m.index), post = raw.slice(m.index + m[0].length);
    const dur = 900, start = performance.now();
    const fmt = v => pre + (decimals ? v.toFixed(decimals) : Math.round(v).toLocaleString()) + post;
    el.textContent = fmt(0);
    (function tick(now) {
      const t = Math.min((now - start) / dur, 1), e = 1 - Math.pow(1 - t, 3);
      el.textContent = fmt(target * e);
      if (t < 1) requestAnimationFrame(tick); else el.textContent = raw;
    })(performance.now());
  });
}

// ── scroll-reveal (stagger) ──
const revealObs = new IntersectionObserver((entries) => {
  entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); revealObs.unobserve(e.target); } });
}, { threshold: 0.06 });

// ── post-render decoration: reveal + counters + prob bars ──
function postRender() {
  const items = [...root.querySelectorAll('.kpi, .card, .chart-box, .table-wrap, .accordion details')];
  items.forEach((n, i) => {
    if (!n.classList.contains('reveal')) {
      n.classList.add('reveal');
      n.style.transitionDelay = Math.min(i * 35, 280) + 'ms';
      revealObs.observe(n);
    }
  });
  animateCounts(root);
  if (!REDUCED) {
    requestAnimationFrame(() => {
      root.querySelectorAll('.prob-bar > span[data-w]').forEach(s => { s.style.width = s.getAttribute('data-w'); });
    });
  } else {
    root.querySelectorAll('.prob-bar > span[data-w]').forEach(s => { s.style.width = s.getAttribute('data-w'); });
  }
}

// ── sortable table ───────────────────────────────────────
// cols: [{key, label, num, render}]
function sortableTable(rows, cols, opts = {}) {
  const wrap = el('div', 'table-wrap' + (opts.tall ? ' tbl-tall' : ''));
  const table = el('table');
  const thead = el('thead');
  const trh = el('tr');
  let sortKey = opts.sortKey || null, sortDir = opts.sortDir || 'desc';
  cols.forEach(c => {
    const th = el('th', 'sortable' + (c.num ? ' num' : ''), esc(c.label));
    th.addEventListener('click', () => {
      if (sortKey === c.key) sortDir = sortDir === 'asc' ? 'desc' : 'asc';
      else { sortKey = c.key; sortDir = c.num ? 'desc' : 'asc'; }
      draw();
      [...trh.children].forEach(x => x.classList.remove('sort-asc', 'sort-desc'));
      th.classList.add(sortDir === 'asc' ? 'sort-asc' : 'sort-desc');
    });
    trh.appendChild(th);
  });
  thead.appendChild(trh); table.appendChild(thead);
  const tbody = el('tbody'); table.appendChild(tbody);
  function draw() {
    let data = rows.slice();
    if (sortKey) {
      const col = cols.find(c => c.key === sortKey);
      data.sort((a, b) => {
        let va = a[sortKey], vb = b[sortKey];
        if (col && col.num) { va = va == null ? -Infinity : +va; vb = vb == null ? -Infinity : +vb; return sortDir === 'asc' ? va - vb : vb - va; }
        va = (va == null ? '' : String(va)).toLowerCase(); vb = (vb == null ? '' : String(vb)).toLowerCase();
        return sortDir === 'asc' ? va.localeCompare(vb) : vb.localeCompare(va);
      });
    }
    tbody.innerHTML = '';
    data.forEach(r => {
      const tr = el('tr');
      cols.forEach(c => {
        const td = el('td', c.num ? 'num' : '');
        td.innerHTML = c.render ? c.render(r[c.key], r) : esc(r[c.key] == null ? '—' : r[c.key]);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }
  draw();
  wrap.appendChild(table);
  return wrap;
}

function kpi(label, value, delta, cls = '') {
  return `<div class="kpi ${cls}"><div class="kpi-label">${esc(label)}</div>
    <div class="kpi-value" data-count>${esc(value)}</div>${delta ? `<div class="kpi-delta">${esc(delta)}</div>` : ''}</div>`;
}
// Data health (latest audit_data.py run, from DataQualityLog)
function healthAge(h) {
  if (h < 1) return 'under 1h ago';
  if (h < 48) return `${Math.round(h)}h ago`;
  return `${Math.round(h / 24)} days ago`;
}
function healthTile(h) {
  if (!h || h.status === 'error') return kpi('Data Health', '—', 'Health check unavailable');
  if (h.status === 'never_run') return kpi('Data Health', 'Not run', 'Run audit_data.py --apply --log', 'warn');
  const when = `Checked ${healthAge(h.age_hours)}`;
  const fixed = h.fixed ? ` · ${h.fixed} auto-fixed` : '';
  if (h.status === 'stale') return kpi('Data Health', 'Stale', `Last check ${healthAge(h.age_hours)} — nightly audit not running`, 'warn');
  if (h.status === 'issues') return kpi('Data Health', `${h.remaining} issue${h.remaining === 1 ? '' : 's'}`, when + fixed, 'bad');
  return kpi('Data Health', 'Clean', when + fixed, 'good');
}
function healthIssues(h) {
  if (!h || !h.issues || !h.issues.length) return '';
  const rows = h.issues.map(i => `<div class="status-row"><span>${esc(i.label)}</span><code>${esc(i.remaining)}</code></div>`).join('');
  return `<div class="section-title">DATA ISSUES REMAINING</div>
    <div class="chart-box health-list">${rows}
    <div class="kpi-delta">From the audit at ${esc(h.run_at)}. See logs/data_audit_latest.txt; duplicates need a manual fix.</div></div>`;
}

function pageHead(title, sub) {
  return `<div class="page-head"><div class="page-title">${esc(title)}</div>${sub ? `<div class="page-sub">${esc(sub)}</div>` : ''}</div>`;
}

// ═══════════════════════════════════════════════════════════
// PAGE: TODAY'S GAMES
// ═══════════════════════════════════════════════════════════
async function pageToday() {
  root.innerHTML = pageHead("TODAY'S GAMES") + spinner();
  try {
    const [d, acc] = await Promise.all([api('/api/today'), api('/api/accuracy').catch(() => null)]);
    const dateStr = new Date(d.date + 'T00:00:00').toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });
    let html = pageHead("TODAY'S GAMES", dateStr);
    if (d.fallback) html += `<div class="fallback-note">No games scheduled for today — showing the most recent slate (${esc(d.date)}).</div>`;
    if (!d.games.length) { root.innerHTML = html + notice('No predictions available. Run train_and_predict.py to generate.'); return; }
    html += todaySummary(acc, d.games.length);
    html += slateList(d.games);
    d.games.forEach(g => { html += gameCard(g); });
    root.innerHTML = html;
    root.querySelectorAll('.slate-row').forEach(r => r.addEventListener('click', () => {
      const card = document.getElementById(r.dataset.target);
      if (card) { card.scrollIntoView({ behavior: REDUCED ? 'auto' : 'smooth', block: 'start' }); card.classList.add('flash'); setTimeout(() => card.classList.remove('flash'), 1200); }
    }));
  } catch (e) { root.innerHTML = pageHead("TODAY'S GAMES") + `<div class="error">${esc(e.message)}</div>`; }
}

// Plain-language confidence tiers (same cut-offs as the accuracy page)
function confTier(c) { return c >= 65 ? ['Strong pick', 'conf-high'] : c >= 55 ? ['Lean', 'conf-med'] : ['Toss-up', 'conf-low']; }
function inTen(c) { return Math.round(c / 10); }
function puckDrop(utc) {
  if (!utc) return 'TBD';
  return new Date(utc).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', timeZone: 'America/New_York' }) + ' ET';
}
const abbrOf = (g, team) => (team === g.home ? g.home_abbr : g.away_abbr) || team;

function todaySummary(acc, n) {
  const rec = acc && acc.completed ? `Model this season: <b>${acc.accuracy}%</b> correct (${acc.correct}–${acc.completed - acc.correct})` : '';
  return `<div class="today-summary"><span><b>${n}</b> game${n === 1 ? '' : 's'} on the slate</span>${rec ? `<span>${rec}</span>` : ''}</div>`;
}

function slateList(games) {
  const rows = games.map(g => {
    const [tier, cls] = confTier(g.confidence);
    const done = g.actual_winner ? (String(g.actual_winner) === g.winner ? '<span class="chip correct">✓</span>' : '<span class="chip wrong">✕</span>') : '';
    return `<button class="slate-row" data-target="g${g.game_id}">
      <span class="sl-time">${esc(puckDrop(g.start_utc))}</span>
      <span class="sl-match"><span class="team-dot" style="color:${teamCol(g.away)}"></span>${esc(g.away_abbr || g.away)} <span class="sl-at">@</span> <span class="team-dot" style="color:${teamCol(g.home)}"></span>${esc(g.home_abbr || g.home)}</span>
      <span class="sl-pick">${esc(abbrOf(g, g.winner))} <span class="sl-pct">${Math.round(g.confidence)}%</span></span>
      <span class="sl-conf"><span class="tier ${cls}">${Math.round(g.confidence)}% · ${tier}</span>${done}</span>
    </button>`;
  }).join('');
  return `<div class="slate"><div class="slate-head"><span>Puck drop</span><span>Matchup</span><span>Pick</span><span>Win chance</span></div>${rows}</div>`;
}

// "What's behind the pick" — the stored model diagnostics in plain language.
// xgf = goal-differential-per-game edge, gsax = Elo edge / 100, home_ice = (home W% at home − away W% on road) × 6
function gameEdges(g) {
  const edge = (icon, text, detail, team) => ({ icon, text, detail, team });
  const side = (v, even) => Math.abs(v) < even ? null : (v > 0 ? g.home : g.away);
  const out = [];
  out.push(edge('📈', 'Better goal differential this season', `${signed(Math.abs(g.xgf), 2)} goals per game`, side(g.xgf, 0.15)));
  out.push(edge('⚖️', 'Stronger overall team rating', `Elo edge ${Math.round(Math.abs(g.gsax) * 100)}`, side(g.gsax, 0.1)));
  if (g.home_b2b !== g.away_b2b) {
    const tired = g.home_b2b ? g.home : g.away;
    out.push(edge('🔋', `${tired} played last night`, 'second game of a back-to-back', tired === g.home ? g.away : g.home));
  }
  out.push(edge('🏠', 'Home and road records', `${g.home} at home vs ${g.away} on the road`, side(g.home_ice, 0.3)));
  return out;
}

function gameCard(g) {
  const [hp, ap] = matchColors(g.home, g.away);
  const [tier, tcls] = confTier(g.confidence);
  const homeP = g.winner === g.home ? g.confidence : 100 - g.confidence;
  const awayP = 100 - homeP;
  const sc = s => s.startsWith('W') ? 'streak-w' : s.startsWith('L') ? 'streak-l' : '';

  let result = '';
  if (g.actual_winner) {
    const correct = String(g.actual_winner) === g.winner;
    result = `<div class="result-banner ${correct ? 'correct' : 'wrong'}">
      ${correct ? '✅ Correct' : '❌ Missed'} · Final: ${esc(g.away)} ${g.actual_away} — ${g.actual_home} ${esc(g.home)}</div>`;
  }

  const team = (name, abbr, score, color, where, streak, isPick) => `
    <div class="score-team ${isPick ? 'winner' : ''}" style="--tcol:${color}">
      <div class="st-name">${esc(name)}${isPick ? ' <span class="st-check">✓</span>' : ''}</div>
      <div class="st-meta">${where} · <span class="${sc(streak)}">${esc(streak)}</span> streak</div>
      <div class="st-score">${score}</div>
    </div>`;

  const edges = gameEdges(g).map(e => `<div class="edge-row"><span class="edge-ico">${e.icon}</span>
      <span class="edge-txt">${esc(e.text)} <span class="edge-detail">· ${esc(e.detail)}</span></span>
      ${e.team ? `<span class="edge-tag" style="--tcol:${e.team === g.home ? hp : ap}">${esc(abbrOf(g, e.team))} edge</span>` : '<span class="edge-tag even">Even</span>'}</div>`).join('');

  const homePlayers = g.players.filter(p => p.is_home).slice(0, 6);
  const awayPlayers = g.players.filter(p => !p.is_home).slice(0, 6);
  const prow = p => `<div class="proj-player"><span class="proj-name">${esc(p.player)}<span class="pos-tag">${esc(p.pos)}</span></span>
    <span class="proj-probs"><span class="pg">G ${pct0(p.g)}</span><span class="pa">A ${pct0(p.a)}</span><span class="pp">P ${pct0(p.p)}</span></span></div>`;
  const projGrid = g.players.length ? `<details class="proj-toggle"><summary>Show player projections (${g.players.length})</summary>
    <div class="proj-grid">
      <div class="proj-col"><h4>✈ ${esc(g.away)}</h4>${awayPlayers.map(prow).join('')}</div>
      <div class="proj-col"><h4>🏠 ${esc(g.home)}</h4>${homePlayers.map(prow).join('')}</div>
    </div></details>` : '';

  const badges = [];
  if (g.home_b2b) badges.push(`<span class="badge b2b">${esc(g.home_abbr || g.home)} on back-to-back</span>`);
  if (g.away_b2b) badges.push(`<span class="badge b2b">${esc(g.away_abbr || g.away)} on back-to-back</span>`);
  if (g.is_ot) badges.push('<span class="badge">⏱ OT likely</span>');

  return `<div class="card game-card" id="g${g.game_id}" style="--team:${hp};--team2:${ap}">
    <div class="game-head">
      <div class="game-when">🕖 ${esc(puckDrop(g.start_utc))}${g.venue ? ` · ${esc(g.venue)}` : ''}</div>
      <div class="game-badges">${badges.join('')}</div>
    </div>
    <div class="score-row">
      ${team(g.away, g.away_abbr, g.away_score, ap, 'Away', g.away_streak, g.winner === g.away)}
      <div class="score-at">predicted<br>score</div>
      ${team(g.home, g.home_abbr, g.home_score, hp, 'Home', g.home_streak, g.winner === g.home)}
    </div>
    <div class="pick-line"><b>Pick: ${esc(g.winner)}</b> — wins about ${inTen(g.confidence)} times in 10 <span class="tier ${tcls}">${tier}</span></div>
    <div class="split-bar"><span style="width:${awayP}%;background:${ap}"></span><span style="width:${homeP}%;background:${hp}"></span></div>
    <div class="split-lbl"><span>${esc(g.away_abbr || g.away)} ${Math.round(awayP)}%</span><span>${esc(g.home_abbr || g.home)} ${Math.round(homeP)}%</span></div>
    <div class="edges"><div class="edges-title">What's behind the pick</div>${edges}</div>
    ${result}${projGrid}
  </div>`;
}

// ═══════════════════════════════════════════════════════════
// PAGE: PLAYER PROPS
// ═══════════════════════════════════════════════════════════
let propsData = null;
async function pageProps() {
  root.innerHTML = pageHead('PLAYER PROPS') + spinner();
  try {
    const d = await api('/api/player-props');
    propsData = d;
    if (!d.players.length) { root.innerHTML = pageHead('PLAYER PROPS') + notice('No player projections available.'); return; }
    const teams = ['All Teams', ...new Set(d.players.map(p => p.Team))].sort();
    const poss = ['All Positions', ...new Set(d.players.map(p => p.Pos).filter(Boolean))].sort();
    root.innerHTML = pageHead('PLAYER PROPS', `Projections for ${new Date(d.date + 'T00:00:00').toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })}`) + `
      <div class="filters">
        <div class="field"><label>Player</label><input type="text" id="fName" placeholder="Search a player" /></div>
        <div class="field"><label>Team</label><select id="fTeam">${teams.map(t => `<option>${esc(t)}</option>`).join('')}</select></div>
        <div class="field"><label>Position</label><select id="fPos">${poss.map(p => `<option>${esc(p)}</option>`).join('')}</select></div>
        <div class="field"><label>Min Point Probability: <span class="range-val" id="fMinV">20%</span></label>
          <input type="range" id="fMin" min="0" max="80" step="5" value="20" /></div>
      </div>
      <div id="propsCount" class="count-note"></div>
      <div id="propsTable"></div>
      <div class="section-title">TOP 20 BY POINT PROBABILITY</div>
      <div class="chart-box" style="height:420px"><canvas id="propsChart"></canvas></div>`;
    ['fName', 'fTeam', 'fPos', 'fMin'].forEach(id => document.getElementById(id).addEventListener('input', renderProps));
    renderProps();
  } catch (e) { root.innerHTML = pageHead('PLAYER PROPS') + `<div class="error">${esc(e.message)}</div>`; }
}
function renderProps() {
  const team = document.getElementById('fTeam').value, pos = document.getElementById('fPos').value;
  const name = document.getElementById('fName').value.trim().toLowerCase();
  const min = +document.getElementById('fMin').value; document.getElementById('fMinV').textContent = min + '%';
  let df = propsData.players.filter(p => (team === 'All Teams' || p.Team === team) && (pos === 'All Positions' || p.Pos === pos) && (p.point_prob * 100 >= min)
    && (!name || String(p.Player).toLowerCase().includes(name)));
  document.getElementById('propsCount').innerHTML = `<b>${df.length}</b> players matching filters`;
  const cols = [
    { key: 'Player', label: 'Player' }, { key: 'Pos', label: 'Pos' }, { key: 'Team', label: 'Team' },
    { key: 'is_home', label: 'Loc', render: v => v ? '🏠 Home' : '✈ Away' },
    { key: 'goal_prob', label: 'Goal %', num: true, render: v => pct0(v) },
    { key: 'assist_prob', label: 'Assist %', num: true, render: v => pct0(v) },
    { key: 'point_prob', label: 'Point %', num: true, render: v => pct0(v) },
  ];
  const t = document.getElementById('propsTable'); t.innerHTML = ''; t.appendChild(sortableTable(df, cols, { sortKey: 'point_prob', sortDir: 'desc', tall: true }));

  destroyCharts();
  const top20 = df.slice(0, 20);
  charts.push(new Chart(document.getElementById('propsChart'), {
    type: 'bar',
    data: {
      labels: top20.map(p => p.Player),
      datasets: [
        { label: 'Goal', data: top20.map(p => p.goal_prob), backgroundColor: RED },
        { label: 'Assist', data: top20.map(p => p.assist_prob), backgroundColor: BLUE },
      ],
    },
    options: { ...CHART_DEFAULTS, scales: { x: { stacked: true, ticks: { color: '#94A3B8', maxRotation: 60, minRotation: 45 }, grid: { color: '#1F2937' } }, y: { stacked: true, ticks: { color: '#94A3B8', callback: v => Math.round(v * 100) + '%' }, grid: { color: '#1F2937' } } } },
  }));
}

// ═══════════════════════════════════════════════════════════
// PAGE: MODEL ACCURACY
// ═══════════════════════════════════════════════════════════
async function pageAccuracy() {
  root.innerHTML = pageHead('MODEL ACCURACY') + spinner();
  try {
    const [d, health] = await Promise.all([api('/api/accuracy'), api('/api/data-health').catch(() => null)]);
    let html = pageHead('MODEL ACCURACY', 'How often the model picks the winner, and how much to trust each pick') + `<div class="kpi-row">
      ${kpi('Season Accuracy', d.completed ? d.accuracy + '%' : '—', d.completed ? `${d.correct} right, ${d.completed - d.correct} wrong` : null, d.accuracy >= 60 ? 'good' : d.accuracy >= 50 ? 'warn' : 'bad')}
      ${kpi('Holdout Accuracy', d.cv, 'Tested on games the model never trained on')}
      ${kpi('Total Predictions', d.total, `${d.total - d.completed} still to be played`)}
    </div>
    <div class="section-title">DOES CONFIDENCE MEAN ANYTHING?</div>
    <p class="page-sub section-note">If the model is calibrated, strong picks should win more often than toss-ups.</p>
    <div class="chart-box" style="height:320px"><canvas id="tierChart"></canvas></div>`;
    if (d.rolling.length) html += `<div class="section-title">ROLLING 10-GAME ACCURACY</div>
      <div class="chart-box" style="height:320px"><canvas id="rollChart"></canvas></div>`;
    html += `<div class="section-title">RECENT PREDICTIONS</div><div id="recentTable"></div>`;
    html += `<details class="ops-box"><summary>Data quality ${health && health.status ? `· ${esc({ clean: 'clean', issues: `${health.remaining} open issues`, stale: 'check is stale', never_run: 'not checked yet' }[health.status] || '—')}` : ''}</summary>
      <div class="kpi-row">${healthTile(health)}</div>${healthIssues(health)}</details>`;
    root.innerHTML = html;

    destroyCharts();
    charts.push(new Chart(document.getElementById('tierChart'), {
      type: 'bar',
      data: { labels: d.tiers.map(t => t.tier), datasets: [{ label: 'Accuracy %', data: d.tiers.map(t => t.acc), backgroundColor: d.tiers.map(t => t.acc >= 60 ? GREEN : t.acc >= 50 ? YELLOW : RED) }] },
      options: { ...CHART_DEFAULTS, plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (ctx) => `${d.tiers[ctx.dataIndex].n} games` } } }, scales: { ...CHART_DEFAULTS.scales, y: { min: 0, max: 85, ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } } } },
    }));
    if (d.rolling.length) {
      charts.push(new Chart(document.getElementById('rollChart'), {
        type: 'line',
        data: { labels: d.rolling.map(r => r.date), datasets: [{ label: 'Rolling accuracy %', data: d.rolling.map(r => r.rolling), borderColor: CY, backgroundColor: 'rgba(0,180,216,.1)', tension: 0.35, fill: true, pointRadius: 0 }] },
        options: { ...CHART_DEFAULTS, scales: { ...CHART_DEFAULTS.scales, y: { min: 30, max: 90, ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } } } },
      }));
    }
    const cols = [
      { key: 'Date', label: 'Date' }, { key: 'Away', label: 'Away' }, { key: 'Home', label: 'Home' },
      { key: 'Predicted', label: 'Predicted' }, { key: 'Conf', label: 'Conf %', num: true },
      { key: 'Actual', label: 'Actual', render: v => esc(v || '—') },
      { key: 'Result', label: 'Result', render: v => `<span class="chip ${v.toLowerCase()}">${esc(v)}</span>` },
    ];
    document.getElementById('recentTable').appendChild(sortableTable(d.recent, cols, { sortKey: 'Date', sortDir: 'desc', tall: true }));
  } catch (e) { root.innerHTML = pageHead('MODEL ACCURACY') + `<div class="error">${esc(e.message)}</div>`; }
}

// ═══════════════════════════════════════════════════════════
// PAGE: TEAM STATS
// ═══════════════════════════════════════════════════════════
let teamData = null, teamView = 'Standings';
const TEAM_VIEWS = {
  Standings: [['Team', 'Team'], ['GP', 'GP', 1], ['W', 'W', 1], ['L', 'L', 1], ['OTL', 'OTL', 1], ['Points', 'PTS', 1], ['Point%', 'PT%', 1], ['Goal Diff', 'DIFF', 1]],
  Possession: [['Team', 'Team'], ['CF%', 'CF%', 1], ['FF%', 'FF%', 1], ['xGF%', 'xGF%', 1], ['HDCF%', 'HDCF%', 1], ['PDO', 'PDO', 1]],
  Scoring: [['Team', 'Team'], ['GF/G', 'GF/G', 1], ['GA/G', 'GA/G', 1], ['SH%', 'SH%', 1], ['SV%', 'SV%', 1], ['FO%', 'FO%', 1]],
  'Home/Away': [['Team', 'Team'], ['Home W%', 'HOME W%', 1], ['Away W%', 'AWAY W%', 1], ['GF/G', 'GF/G', 1], ['GA/G', 'GA/G', 1]],
};
async function pageTeams() {
  root.innerHTML = pageHead('TEAM STATS') + spinner();
  await loadTeams('2026-27');
}
async function loadTeams(season) {
  try {
    const d = await api('/api/team-stats?season=' + season);
    teamData = d;
    if (!d.teams.length) { root.innerHTML = pageHead('TEAM STATS') + notice('No team stats available.'); return; }
    const hasXgf = d.teams.some(t => t['xGF%'] != null && t['HDCF%'] != null);
    root.innerHTML = pageHead('TEAM STATS', 'Season totals for every team — pick a view to change the columns') + `
      <div class="filters">
        <div class="field"><label>Season</label><select id="fSeason"><option ${season === '2026-27' ? 'selected' : ''}>2026-27</option><option ${season === '2025-26' ? 'selected' : ''}>2025-26</option><option ${season === '2024-25' ? 'selected' : ''}>2024-25</option></select></div>
        <div class="field"><label>View</label><div class="seg" id="viewSeg">${Object.keys(TEAM_VIEWS).map(v => `<button class="${v === teamView ? 'active' : ''}" data-v="${v}">${v}</button>`).join('')}</div></div>
      </div>
      <div id="teamNote"></div>
      <div id="teamTable"></div>
      ${hasXgf ? `<div class="section-title">xGF% vs HDCF% — POSSESSION QUALITY</div>
      <div class="chart-box" style="height:480px"><canvas id="teamScatter"></canvas></div>` : ''}`;
    document.getElementById('fSeason').addEventListener('change', e => loadTeams(e.target.value));
    document.getElementById('viewSeg').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; teamView = b.dataset.v; [...e.currentTarget.children].forEach(x => x.classList.toggle('active', x === b)); renderTeamTable(); });
    renderTeamTable();
    if (hasXgf) renderTeamScatter();
  } catch (e) { root.innerHTML = pageHead('TEAM STATS') + `<div class="error">${esc(e.message)}</div>`; }
}
function renderTeamTable() {
  // Hide stats with no data this season (e.g. xGF%/HDCF% aren't available for 2026-27)
  const all = TEAM_VIEWS[teamView];
  const shown = all.filter(([key]) => teamData.teams.some(t => t[key] != null));
  const missing = all.filter(x => !shown.includes(x)).map(([, label]) => label);
  document.getElementById('teamNote').innerHTML = missing.length
    ? `<div class="fallback-note">${esc(missing.join(', '))} ${missing.length === 1 ? "isn't" : "aren't"} available for ${esc(teamData.season)}.</div>` : '';
  const cols = shown.map(([key, label, num]) => ({ key, label, num: !!num, render: key === 'Team' ? teamDot : undefined }));
  const t = document.getElementById('teamTable'); t.innerHTML = '';
  const sortKey = teamView === 'Standings' ? 'Points' : cols[1].key;
  t.appendChild(sortableTable(teamData.teams, cols, { sortKey, sortDir: 'desc', tall: true }));
}
function renderTeamScatter() {
  destroyCharts();
  const pts = teamData.teams.map(t => ({ x: t['xGF%'], y: t['HDCF%'], team: t.Team, r: 4 + (t.Points || 0) / 12 }));
  charts.push(new Chart(document.getElementById('teamScatter'), {
    type: 'scatter',
    data: { datasets: [{ label: 'Teams', data: pts, backgroundColor: 'rgba(0,180,216,.65)', borderColor: CY, pointRadius: pts.map(p => p.r), pointHoverRadius: 9 }] },
    options: { ...CHART_DEFAULTS, plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${c.raw.team}: xGF% ${c.raw.x}, HDCF% ${c.raw.y}` } } },
      scales: { x: { title: { display: true, text: 'xGF%', color: '#94A3B8' }, ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } }, y: { title: { display: true, text: 'HDCF%', color: '#94A3B8' }, ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } } } },
  }));
}

// ═══════════════════════════════════════════════════════════
// PAGE: HOT & COLD STREAKS
// ═══════════════════════════════════════════════════════════
let streakTab = 'teams';
async function pageStreaks() {
  root.innerHTML = pageHead('HOT & COLD STREAKS', 'Team and player performance over the last 10 games') + `
    <div class="tabs" id="streakTabs">
      <button class="${streakTab === 'teams' ? 'active' : ''}" data-t="teams">Team Streaks</button>
      <button class="${streakTab === 'players' ? 'active' : ''}" data-t="players">Player Streaks</button>
    </div><div id="streakBody">${spinner()}</div>`;
  document.getElementById('streakTabs').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; streakTab = b.dataset.t; [...e.currentTarget.children].forEach(x => x.classList.toggle('active', x === b)); streakTab === 'teams' ? renderTeamStreaks() : renderPlayerStreaks(); });
  streakTab === 'teams' ? renderTeamStreaks() : renderPlayerStreaks();
}
async function renderTeamStreaks() {
  const body = document.getElementById('streakBody'); body.innerHTML = spinner();
  try {
    const d = await api('/api/streaks/teams');
    if (!d.teams.length) { body.innerHTML = notice('No team streak data available.'); return; }
    const hot = d.teams[0], cold = d.teams[d.teams.length - 1];
    const avg = (d.teams.reduce((s, t) => s + t.w10, 0) / d.teams.length).toFixed(1);
    body.innerHTML = `<div class="kpi-row">
      ${kpi('Hottest Team', hot.team, `${hot.streak} · ${hot.record} L10`, 'good')}
      ${kpi('Coldest Team', cold.team, `${cold.streak} · ${cold.record} L10`, 'bad')}
      ${kpi('League Avg Wins (L10)', avg)}
    </div>
    <div class="filters"><div class="field"><label>Filter by streak</label>
      <select id="tierSel"><option>All Teams</option><option>On Fire (8-10W)</option><option>Hot (6-7W)</option><option>Average (5W)</option><option>Cool (4W)</option><option>Cold (0-3W)</option></select></div></div>
    <div id="teamStreakTable"></div>
    <div class="section-title">WINS IN LAST 10 GAMES</div>
    <div class="chart-box chart-tall"><canvas id="streakChart"></canvas></div>`;
    const draw = () => {
      const f = document.getElementById('tierSel').value;
      let rows = d.teams;
      if (f.startsWith('On Fire')) rows = rows.filter(t => t.w10 >= 8);
      else if (f.startsWith('Hot')) rows = rows.filter(t => t.w10 >= 6 && t.w10 <= 7);
      else if (f.startsWith('Average')) rows = rows.filter(t => t.w10 === 5);
      else if (f.startsWith('Cool')) rows = rows.filter(t => t.w10 === 4);
      else if (f.startsWith('Cold')) rows = rows.filter(t => t.w10 <= 3);
      const cols = [
        { key: 'team', label: 'Team', render: teamDot }, { key: 'streak', label: 'Streak' },
        { key: 'form', label: 'Form (L10)', render: v => `<span class="${chipClass(v)}">${esc(v)}</span>` },
        { key: 'record', label: 'Record (L10)' }, { key: 'goal_diff', label: 'Goal Diff', num: true },
        { key: 'gf_l10', label: 'GF/G', num: true }, { key: 'ga_l10', label: 'GA/G', num: true },
        { key: 'last_game', label: 'Last Game' },
      ];
      const t = document.getElementById('teamStreakTable'); t.innerHTML = ''; t.appendChild(sortableTable(rows, cols, { sortKey: 'w10', sortDir: 'desc', tall: true }));
    };
    document.getElementById('tierSel').addEventListener('change', draw); draw();
    destroyCharts();
    const sorted = d.teams.slice().sort((a, b) => a.w10 - b.w10);
    charts.push(new Chart(document.getElementById('streakChart'), {
      type: 'bar',
      data: { labels: sorted.map(t => t.team), datasets: [{ label: 'Wins (L10)', data: sorted.map(t => t.w10), backgroundColor: sorted.map(t => t.w10 >= 8 ? RED : t.w10 >= 6 ? GREEN : t.w10 === 5 ? YELLOW : BLUE) }] },
      options: { ...CHART_DEFAULTS, indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { min: 0, max: 10, ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } }, y: { ticks: { color: '#94A3B8', font: { size: 10 } }, grid: { display: false } } } },
    }));
  } catch (e) { body.innerHTML = `<div class="error">${esc(e.message)}</div>`; }
}
async function renderPlayerStreaks() {
  const body = document.getElementById('streakBody'); body.innerHTML = spinner();
  try {
    const d = await api('/api/streaks/players');
    const teams = ['All Teams', ...d.teams];
    body.innerHTML = `<div class="filters">
      <div class="field"><label>Position</label><select id="pPos"><option>All Skaters</option><option>Forwards</option><option>Defense</option><option>Goalies</option></select></div>
      <div class="field"><label>Team</label><select id="pTeam">${teams.map(t => `<option>${esc(t)}</option>`).join('')}</select></div>
    </div><div id="playerStreakBody">${renderPlayerStreakData(d)}</div>`;
    const reload = async () => {
      const pos = document.getElementById('pPos').value, team = document.getElementById('pTeam').value;
      const pb = document.getElementById('playerStreakBody'); pb.innerHTML = spinner();
      const nd = await api(`/api/streaks/players?pos=${encodeURIComponent(pos)}&team=${encodeURIComponent(team)}`);
      pb.innerHTML = renderPlayerStreakData(nd); mountPlayerStreakTable(nd);
    };
    document.getElementById('pPos').addEventListener('change', reload);
    document.getElementById('pTeam').addEventListener('change', reload);
    mountPlayerStreakTable(d);
  } catch (e) { body.innerHTML = `<div class="error">${esc(e.message)}</div>`; }
}
function renderPlayerStreakData(d) {
  if (!d.players.length) return notice('No player gamelog data for the selected filters.');
  const top = d.players[0];
  const avg = (d.players.reduce((s, p) => s + (p.ptspg || 0), 0) / d.players.length).toFixed(2);
  return `<div class="kpi-row">
    ${kpi('Hottest Skater', top.player, `${top.g}G ${top.a}A ${top.pts}PTS L10`, 'good')}
    ${kpi('Avg Pts/G (L10)', avg)}
    ${kpi('Players Shown', d.players.length)}
  </div>
  <div id="playerStreakTable"></div>
  <div class="section-title">TOP 25 SKATERS — POINTS IN LAST 10</div>
  <div class="chart-box chart-tall"><canvas id="playerStreakChart"></canvas></div>`;
}
function mountPlayerStreakTable(d) {
  if (!d.players.length) return;
  const cols = [
    { key: 'player', label: 'Player' }, { key: 'pos', label: 'Pos' }, { key: 'team', label: 'Team', render: teamDot },
    { key: 'form', label: 'Streak', render: v => `<span class="${chipClass(v)}">${esc(v)}</span>` },
    { key: 'gp', label: 'GP', num: true }, { key: 'g', label: 'G', num: true }, { key: 'a', label: 'A', num: true },
    { key: 'pts', label: 'PTS', num: true }, { key: 'ptspg', label: 'Pts/G', num: true },
    { key: 'plusminus', label: '+/-', num: true }, { key: 'sog', label: 'SOG', num: true },
  ];
  const t = document.getElementById('playerStreakTable'); t.innerHTML = ''; t.appendChild(sortableTable(d.players, cols, { sortKey: 'pts', sortDir: 'desc', tall: true }));
  destroyCharts();
  const top25 = d.players.slice(0, 25).slice().sort((a, b) => a.pts - b.pts);
  charts.push(new Chart(document.getElementById('playerStreakChart'), {
    type: 'bar',
    data: { labels: top25.map(p => `${p.player} (${(p.team || '').slice(0, 3)})`), datasets: [{ label: 'Points (L10)', data: top25.map(p => p.pts), backgroundColor: top25.map(p => p.pts >= 12 ? RED : p.pts >= 8 ? GREEN : p.pts >= 5 ? YELLOW : BLUE) }] },
    options: { ...CHART_DEFAULTS, indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { ticks: { color: '#94A3B8' }, grid: { color: '#1F2937' } }, y: { ticks: { color: '#94A3B8', font: { size: 10 } }, grid: { display: false } } } },
  }));
}

// ═══════════════════════════════════════════════════════════
// PAGE: PLAYOFFS
// ═══════════════════════════════════════════════════════════
let playoffSeason = null;   // null = server default (most recent completed playoffs)
async function pagePlayoffs() {
  root.innerHTML = pageHead('PLAYOFFS') + spinner();
  try {
    const d = await api('/api/playoffs' + (playoffSeason ? `?season=${playoffSeason}` : ''));
    playoffSeason = d.season;
    const picker = `<div class="filters"><div class="field"><label>Season</label><select id="poSeason">${d.seasons.map(s =>
      `<option value="${esc(s.id)}" ${s.id === d.season ? 'selected' : ''}>${esc(s.label)}</option>`).join('')}</select></div></div>`;
    let html;
    if (d.mode === 'bracket') html = playoffBracketHtml(d);
    else if (d.mode === 'race') html = playoffRaceHtml(d);
    else html = pageHead(d.label.toUpperCase()) + '<!--picker-->' + notice(d.error || `No ${d.label} data yet.`);
    root.innerHTML = html.replace('<!--picker-->', picker);
    document.getElementById('poSeason').addEventListener('change', e => { playoffSeason = e.target.value; go('playoffs'); });
    root.querySelectorAll('[data-gamelog]').forEach(holder => {
      const s = JSON.parse(holder.dataset.gamelog);
      holder.appendChild(sortableTable(s, [
        { key: 'game', label: 'Game' }, { key: 'date', label: 'Date' }, { key: 'away', label: 'Away' },
        { key: 'home', label: 'Home' }, { key: 'score', label: 'Score' },
        { key: 'winner', label: 'Winner', render: v => v === 'Pending' ? '<span class="chip pending">Pending</span>' : esc(v) },
      ]));
    });
  } catch (e) { root.innerHTML = pageHead('PLAYOFFS') + `<div class="error">${esc(e.message)}</div>`; }
}

// ── Completed / in-progress bracket ──
function playoffBracketHtml(d) {
  const final = d.rounds.find(r => r.round === 4);
  const champ = final && final.series[0] && final.series[0].winner;
  const live = d.rounds.some(r => r.series.some(s => !s.series_over));
  let html = pageHead(d.label.toUpperCase(), champ ? `${champ} won the Stanley Cup` : live ? 'Live series tracker with series-win odds' : 'Results by round') + '<!--picker-->';
  if (champ) html += `<div class="champ-banner" style="--team:${teamCol(champ)}">🏆 <b>${esc(champ)}</b> — Stanley Cup champions</div>`;
  d.rounds.slice().reverse().forEach(r => {
    html += `<div class="section-title">${esc(r.name.toUpperCase())}</div><div class="series-grid two">`;
    r.series.forEach(s => { html += seriesCard(s); });
    html += '</div>';
  });
  html += `<p class="page-sub section-note">Series odds use regular-season points % and shot share, plus home ice (≈+4% per home game).</p>`;
  return html;
}
function seriesCard(s) {
  const hiW = s.hi_wins, oppW = s.opp_wins;
  let lead;
  if (s.series_over) lead = `${s.winner} wins ${Math.max(hiW, oppW)}–${Math.min(hiW, oppW)}`;
  else if (hiW > oppW) lead = `${s.home_ice_name} leads ${hiW}–${oppW}`;
  else if (oppW > hiW) lead = `${s.opp_name} leads ${oppW}–${hiW}`;
  else lead = `Series tied ${hiW}–${oppW}`;
  const [hiCol, oppCol] = matchColors(s.home_ice_name, s.opp_name);
  const side = (name, wins, col, p, won) => `<div class="sr-team ${s.series_over ? (won ? 'won' : 'lost') : ''}" style="--tcol:${col}">
      <span class="team-dot" style="color:${col}"></span><span class="sr-name">${esc(name)}</span>
      ${s.series_over ? '' : `<span class="sr-odds">${Math.round(p * 100)}%</span>`}<span class="sr-wins">${wins}</span></div>`;
  const confTag = s.conf === 'Final' ? '' : `<span class="badge">${esc(s.conf)}</span>`;
  return `<div class="card series-card" style="--team:${hiCol};--team2:${oppCol}">
    <div class="series-head"><div class="series-lead">${s.series_over ? '🏆 ' : ''}${esc(lead)}</div>${confTag}</div>
    ${side(s.home_ice_name, hiW, hiCol, s.win_prob_hi, s.winner === s.home_ice_name)}
    ${side(s.opp_name, oppW, oppCol, s.win_prob_opp, s.winner === s.opp_name)}
    ${s.series_over ? '' : `<div class="split-bar"><span style="width:${s.win_prob_hi * 100}%;background:${hiCol}"></span><span style="width:${s.win_prob_opp * 100}%;background:${oppCol}"></span></div>`}
    <details class="proj-toggle"><summary>Game log (${s.games.length})</summary><div data-gamelog="${esc(JSON.stringify(s.games))}"></div></details>
  </div>`;
}

// ── Playoff race: "if the playoffs started today" ──
function clinchTag(r, legend) {
  return r.clinch ? `<span class="clinch" title="${esc(legend[r.clinch] || '')}">${esc(r.clinch)}</span>` : '';
}
function playoffRaceHtml(d) {
  const asOf = d.as_of ? new Date(d.as_of + 'T00:00:00').toLocaleDateString('en-US', { month: 'long', day: 'numeric' }) : 'today';
  let html = pageHead(d.label.toUpperCase(), `Playoff race through ${asOf} — the bracket below is who'd play if the season ended today`) + '<!--picker-->';
  html += `<div class="race-explainer">
    <div><b>How teams get in:</b> the top 3 in each division, plus 2 wild cards per conference (the next-best point totals).</div>
    <div><b>Ties</b> are broken by points %, then regulation wins, regulation + OT wins, total wins, head-to-head, goal differential, and goals for.</div>
    <div><b>Clinch marks:</b> ${Object.entries(d.clinch_legend).map(([k, v]) => `<span class="clinch">${esc(k)}</span> ${esc(v)}`).join(' · ')}. They appear as teams lock up spots (or get eliminated) late in the season.</div>
  </div>`;
  d.conferences.forEach(c => {
    html += `<div class="section-title">${esc(c.name.toUpperCase())} CONFERENCE</div>`;
    html += `<div class="sub-title">If the playoffs started today</div><div class="series-grid two">`;
    c.bracket.forEach(b => b.series.forEach(m => { html += raceMatchup(m); }));
    html += `</div><div class="sub-title">Division leaders</div><div class="series-grid two">`;
    c.divisions.forEach(div => { html += `<div><div class="div-name">${esc(div.name)}</div>${raceTable(div.teams, d, false)}</div>`; });
    html += `</div><div class="sub-title">Wild card race</div>${raceTable(c.wildcard, d, true)}`;
  });
  return html;
}
function raceMatchup(m) {
  const [hc, oc] = matchColors(m.hi, m.opp);
  const fav = m.win_prob_hi >= 0.5 ? m.hi : m.opp;
  return `<div class="card series-card" style="--team:${hc};--team2:${oc}">
    <div class="series-head"><div class="series-lead">${esc(m.label)}</div></div>
    <div class="sr-team" style="--tcol:${hc}"><span class="seed">${esc(m.hi_seed)}</span><span class="team-dot" style="color:${hc}"></span><span class="sr-name">${esc(m.hi)}</span><span class="sr-odds">${Math.round(m.win_prob_hi * 100)}%</span></div>
    <div class="sr-team" style="--tcol:${oc}"><span class="seed">${esc(m.opp_seed)}</span><span class="team-dot" style="color:${oc}"></span><span class="sr-name">${esc(m.opp)}</span><span class="sr-odds">${Math.round(m.win_prob_opp * 100)}%</span></div>
    <div class="split-bar"><span style="width:${m.win_prob_hi * 100}%;background:${hc}"></span><span style="width:${m.win_prob_opp * 100}%;background:${oc}"></span></div>
    <div class="split-lbl"><span>Projected series winner: <b>${esc(fav)}</b></span><span>${esc(m.hi_seed)} has home ice</span></div>
  </div>`;
}
function raceTable(rows, d, wild) {
  const head = `<tr><th></th><th>Team</th><th class="num">GP</th><th class="num">PTS</th><th class="num">P%</th><th class="num">RW</th><th class="num">GD</th><th class="num">L10</th>${wild ? '<th class="num">vs line</th>' : ''}<th class="num">Left</th></tr>`;
  const body = rows.map((r, i) => {
    const cut = wild && i === 2 ? ' cut-line' : '';
    const line = r.vs_line == null ? '—' : (r.vs_line > 0 ? `+${r.vs_line}` : `${r.vs_line}`);
    return `<tr class="${r.in ? 'in' : 'out'}${cut}">
      <td class="rank-cell">${esc(r.seed || '')}</td>
      <td>${teamDot(r.team)}${clinchTag(r, d.clinch_legend)}</td>
      <td class="num">${r.gp}</td><td class="num"><b>${r.pts}</b></td><td class="num">${r.pt_pct}</td>
      <td class="num">${r.rw}</td><td class="num">${r.gd > 0 ? '+' : ''}${r.gd}</td><td class="num">${esc(r.l10)}</td>
      ${wild ? `<td class="num ${r.vs_line > 0 ? 'pos' : r.vs_line < 0 ? 'neg' : ''}">${line}</td>` : ''}<td class="num">${r.games_left}</td></tr>`;
  }).join('');
  return `<div class="table-wrap race-table"><table><thead>${head}</thead><tbody>${body}</tbody></table></div>
    ${wild ? '<div class="count-note">Line = playoff cut-off. "vs line" is points ahead of the first team out (for wild-card holders) or behind the last wild card (for everyone chasing).</div>' : ''}`;
}

// ═══════════════════════════════════════════════════════════
// PAGE: STATS GUIDE
// ═══════════════════════════════════════════════════════════
const GUIDE = {
  'Possession & Shot Quality': [
    ['CF% — Corsi For Percentage', 'The percentage of all shot attempts (goals, shots on goal, missed shots, and blocked shots) taken by a team at 5-on-5.', 'CF% = Attempts For / (Attempts For + Attempts Against)', 'Above 50% means the team generates more shot attempts than they allow — the broadest measure of possession. League average is 50%.'],
    ['FF% — Fenwick For Percentage', 'Same as CF% but excludes blocked shots. Unblocked attempts are a better proxy for shot quality.', 'FF% = Unblocked For / (Unblocked For + Unblocked Against)', 'Tracks closely with CF%, but shot-blocking defenses widen the gap.'],
    ['xGF% — Expected Goals For Percentage', 'Percentage of expected goals generated, weighting each shot by its probability of scoring (type, location, situation).', 'xGF% = xGoals For / (xGoals For + xGoals Against)', 'The most predictive possession stat and a primary model input. Above 50% signals genuine shot-quality dominance.'],
    ['HDCF% — High-Danger Corsi For %', 'Corsi restricted to high-danger attempts — shots from the slot, roughly within 20 feet of the net.', 'HDCF% = HD Attempts For / (HD For + HD Against)', 'High-danger chances convert far more often. Pairs with xGF% to tell the full possession story.'],
    ['PDO', "Sum of a team's 5-on-5 save percentage and shooting percentage.", 'PDO = SV% + SH% (e.g. .923 + .080 = 100.3)', 'Regresses toward 100. Above 102 = likely lucky; below 98 = due for better results. Used as a luck/sustainability signal.'],
  ],
  'Goalie & Shooting': [
    ['SV% — Save Percentage', 'Fraction of shots on goal a goalie stops.', 'SV% = Saves / Shots On Goal Against', 'League average ~.906–.912. Above .920 over a full season is elite. Shown here as a percentage.'],
    ['SH% — Shooting Percentage', 'Percentage of shots on goal that become goals.', 'SH% = Goals / Shots On Goal', 'League average ~8–10%. Regresses toward the mean; sustained highs indicate elite skaters or puck luck.'],
    ['GSAX — Goals Saved Above Expected', 'How many more goals a goalie prevented vs an average goalie facing the same shots.', 'GSAX = Expected Goals Against − Actual Goals Against', 'Positive = outperformed. The primary goalie-quality model input. +10 over a season is elite.'],
    ['GF/G — Goals For Per Game', 'Average goals scored per game (all situations).', 'GF/G = Total Goals For / Games Played', 'Top teams sit above 3.5. Pair with GA/G for goal differential.'],
    ['GA/G — Goals Against Per Game', 'Average goals allowed per game.', 'GA/G = Total Goals Against / Games Played', 'Elite defenses allow under 2.5. GF/G − GA/G is one of the strongest predictors of success.'],
    ['FO% — Faceoff Win Percentage', 'Percentage of faceoffs won.', 'FO% = Faceoffs Won / Total Faceoffs', 'League average 50%. Modest but real effect on outcomes, especially defensive-zone draws.'],
  ],
  'Model Inputs': [
    ['Goal Differential / Game', "Gap between the two teams' season-to-date goal differential per game, using only games before the matchup.", 'Goal Diff/GP = Home (GF−GA)/game − Away (GF−GA)/game', 'Positive = the home team has outscored opponents by more this season. One of the highest-weight features.'],
    ['Elo Edge', "Gap in the two teams' Elo ratings. Elo updates game by game (home ice, margin of victory) and carries across seasons.", 'Elo Edge = Home Elo − Away Elo', "Positive = the home team is stronger by Elo. Elo is the model's most important input."],
    ['HomeIce Differential', "The home team's win rate at home against the away team's win rate on the road.", 'HomeIce Diff = (Home home-W% − Away road-W%) × 6', 'Positive = the home side has the better venue record. Some arenas give a bigger edge than others.'],
    ['Back-to-Back Flag', 'Whether a team is playing its second game in two nights.', 'B2B = 1 if a game was played the previous day', 'B2B meaningfully lowers win probability, especially with travel. Applied separately for home/away.'],
    ['Model Confidence %', 'Ensemble probability that the predicted winner actually wins.', 'Confidence = max(P(home win), P(away win))', '65%+ Strong pick · 55–65% Lean · under 55% Toss-up. See Model Accuracy for how often each tier is right.'],
  ],
};
let guideTab = 'Possession & Shot Quality';
function pageGuide() {
  destroyCharts();
  const tabs = Object.keys(GUIDE);
  let html = pageHead('STATS GUIDE', 'Definitions for every stat used in this model and dashboard') + `<div class="tabs" id="guideTabs">${tabs.map(t => `<button class="${t === guideTab ? 'active' : ''}" data-t="${esc(t)}">${esc(t)}</button>`).join('')}</div><div id="guideBody"></div>`;
  root.innerHTML = html;
  const draw = () => {
    const items = GUIDE[guideTab];
    let b = '<div class="accordion">' + items.map(([name, what, formula, how]) => `<details><summary>${esc(name)}</summary><div class="body"><b>What it measures:</b> ${esc(what)}<code>${esc(formula)}</code><b>How to read it:</b> ${esc(how)}</div></details>`).join('') + '</div>';
    if (guideTab === 'Model Inputs') {
      b += `<div class="section-title">DATA SOURCES</div><div class="guide-sources">
        <div class="card"><h4>NHL Official API</h4><ul><li>Schedules, scores &amp; standings</li><li>Shot attempts (CF%, FF%), PDO</li><li>Player &amp; goalie game logs, lineups</li></ul></div>
        <div class="card"><h4>Natural Stat Trick</h4><ul><li>xGF%, HDCF%, GSAX</li><li>2024-25 and 2025-26 seasons</li><li>Not available for 2026-27</li></ul></div>
        <div class="card"><h4>Hockey Reference</h4><ul><li>Historical game stats</li><li>Team standings</li><li>Season aggregates</li></ul></div></div>`;
    }
    document.getElementById('guideBody').innerHTML = b;
  };
  document.getElementById('guideTabs').addEventListener('click', e => { const btn = e.target.closest('button'); if (!btn) return; guideTab = btn.dataset.t; [...e.currentTarget.children].forEach(x => x.classList.toggle('active', x === btn)); draw(); });
  draw();
}

// ═══════════════════════════════════════════════════════════
// Router + status
// ═══════════════════════════════════════════════════════════
const PAGES = { today: pageToday, playoffs: pagePlayoffs, props: pageProps, accuracy: pageAccuracy, teams: pageTeams, streaks: pageStreaks, guide: pageGuide };
let currentPage = 'today';
function go(page) {
  currentPage = page;
  destroyCharts();
  document.querySelectorAll('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.page === page));
  Promise.resolve((PAGES[page] || pageToday)()).then(postRender).catch(() => {});
  if (window.innerWidth <= 900) closeNav();
  if (location.hash !== '#' + page) history.pushState(null, '', '#' + page);
}
window.addEventListener('popstate', () => go((location.hash || '#today').slice(1)));
document.getElementById('nav').addEventListener('click', e => { const b = e.target.closest('.nav-item'); if (b) go(b.dataset.page); });

// mobile nav
const sidebar = document.getElementById('sidebar'), scrim = document.getElementById('scrim');
function openNav() { sidebar.classList.add('open'); scrim.classList.add('show'); }
function closeNav() { sidebar.classList.remove('open'); scrim.classList.remove('show'); }
document.getElementById('navToggle').addEventListener('click', openNav);
scrim.addEventListener('click', closeNav);

async function loadStatus() {
  try {
    const s = await api('/api/status');
    document.getElementById('stLastRun').textContent = s.last_run || '—';
    document.getElementById('stAcc').textContent = s.season_accuracy || '—';
    document.getElementById('stTotal').textContent = s.total ?? '—';
    document.getElementById('stHoldout').textContent = s.holdout || '—';
    if (s.refreshed_at) document.getElementById('stUpdated').textContent = 'Data as of ' + s.refreshed_at;
  } catch { /* ignore */ }
}

const refreshBtn = document.getElementById('refreshBtn');
refreshBtn.addEventListener('click', async () => {
  if (refreshBtn.disabled) return;
  refreshBtn.disabled = true;
  refreshBtn.classList.add('spinning');
  const label = refreshBtn.querySelector('.rb-txt');
  const prev = label.textContent;
  label.textContent = 'Refreshing…';
  try {
    await fetch('/api/refresh', { method: 'POST' });
    await loadStatus();
    go(currentPage);            // re-render the active page with fresh data
    label.textContent = 'Refreshed ✓';
    toast('✓ Data refreshed from MotherDuck');
  } catch {
    label.textContent = 'Failed — retry';
    toast('✕ Refresh failed — try again');
  } finally {
    refreshBtn.classList.remove('spinning');
    refreshBtn.disabled = false;
    setTimeout(() => { label.textContent = prev; }, 1600);
  }
});

loadStatus();
go((location.hash || '#today').slice(1));
