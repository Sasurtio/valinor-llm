/* Shared helpers, authentication, and SSE streaming for Valinor Monitor & Chat. */
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = v => typeof v === 'number' && isFinite(v);
const fmt = n => num(n) ? Math.round(n).toLocaleString('en-US') : '–';
const f1  = n => num(n) ? n.toFixed(1) : '–';
const pc  = r => num(r) ? (r * 100).toFixed(1) + '%' : '–';
const pc0 = r => num(r) ? Math.round(r * 100) + '%' : '–';
const gb  = b => num(b) ? (b / 1e9).toFixed(2) + ' GB' : '–';
const secs = s => !num(s) ? '–' : s < 60 ? s.toFixed(1) + ' s' : s < 3600 ? Math.floor(s / 60) + 'm ' + String(Math.round(s % 60)).padStart(2, '0') + 's' : Math.floor(s / 3600) + 'h ' + String(Math.floor(s % 3600 / 60)).padStart(2, '0') + 'm';
const hm = t => { const d = new Date(t * 1000), n = new Date(); return d.toDateString() === n.toDateString() ? d.toLocaleTimeString() : d.toLocaleDateString(undefined, {month:'short', day:'numeric'}) + ' ' + d.toLocaleTimeString(); };
const day = t => new Date(t * 1000).toLocaleDateString(undefined, {month:'short', day:'numeric', year:'numeric'});
const model = m => String(m || '')
  .replace(/^.*[\\/]/, '')
  .replace(/\.gguf$/i, '')
  .replace(/[-_.]\d{4,5}-of-\d{4,5}$/i, '');
const big = n => !num(n) ? '–' : Math.abs(n) >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 1 : 2) + 'B' : Math.abs(n) >= 1e6 ? (n / 1e6).toFixed(n >= 1e7 ? 1 : 2) + 'M' : Math.abs(n) >= 1e4 ? (n / 1e3).toFixed(n >= 1e5 ? 0 : 1) + 'K' : fmt(n);
const dur = s => !num(s) ? '–' : s < 3600 ? Math.round(s / 60) + ' min' : s < 86400 * 2 ? (s / 3600).toFixed(1) + ' h' : (s / 86400).toFixed(1) + ' days';
const viaText = o => o && o.via ? 'Via proxy ' + o.via + (o.site ? ' for ' + o.site : '') + (o.country ? ', ' + o.country : '') : '';
const viaTag = o => o && o.via ? '<span class="tag via" title="' + esc(viaText(o)) + '">' + esc(o.country || 'proxy') + '</span> ' : '';
const VISION_ICO_SVG = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="3" width="12" height="10" rx="2"/><circle cx="5.7" cy="6.6" r="1" fill="currentColor" stroke="none"/><path d="M2.5 11.5l3.2-3.1 2.4 2.3 2-1.9 3.4 2.7"/></svg>';
const visionTag = o => {
  const n = o && num(o.vision_images) ? o.vision_images : (o && o.has_vision ? 1 : 0);
  if (!n) return '';
  const tip = n > 1 ? 'Vision request (' + n + ' images)' : 'Vision request (1 image)';
  return '<span class="tag vision" title="' + esc(tip) + '">' + VISION_ICO_SVG + 'Vision' + (n > 1 ? ' ×' + n : '') + '</span>';
};
const client = (ip, name) => ip ? (name ? esc(name) + ' <span class="m">' + esc(ip) + '</span>' : esc(ip)) : '<span class="m">Unknown</span>';

/* ---- API key storage (browser localStorage only) ---- */
const API_KEY_STORAGE = 'valinor-api-key';
const getApiKey = () => localStorage.getItem(API_KEY_STORAGE) || '';
const setApiKey = k => { if (k && k.trim()) localStorage.setItem(API_KEY_STORAGE, k.trim()); else localStorage.removeItem(API_KEY_STORAGE); };

function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  const k = getApiKey();
  if (k) h['Authorization'] = 'Bearer ' + k;
  return h;
}

let _authWaiters = [];
function promptApiKey(errMsg) {
  let el = $('valinor-auth-modal');
  if (!el) {
    el = document.createElement('div');
    el.id = 'valinor-auth-modal';
    el.className = 'auth-backdrop';
    el.innerHTML =
      '<div class="auth-box" role="dialog" aria-modal="true" aria-labelledby="auth-title">' +
      '<h2 id="auth-title">Valinor API Key Required</h2>' +
      '<p>This server is protected by <code>--api-key</code>. Enter your key to access telemetry and chat. It is stored only in this browser\'s localStorage.</p>' +
      '<form id="auth-form"><input type="password" id="auth-input" placeholder="Paste API key…" autocomplete="off">' +
      '<div class="auth-err" id="auth-err"></div>' +
      '<div class="auth-act"><button type="button" id="auth-cancel">Cancel</button><button type="submit" class="primary">Save &amp; Connect</button></div></form>' +
      '</div>';
    document.body.appendChild(el);
    $('auth-cancel').addEventListener('click', () => {
      el.classList.remove('open');
      const ws = _authWaiters.splice(0);
      ws.forEach(fn => fn(false));
    });
    $('auth-form').addEventListener('submit', async e => {
      e.preventDefault();
      const val = $('auth-input').value.trim();
      if (!val) { $('auth-err').textContent = 'Enter an API key.'; return; }
      setApiKey(val);
      try {
        const r = await fetch('api/health', { headers: authHeaders() });
        if (r.status === 401) {
          $('auth-err').textContent = 'Invalid API key. Check the key and try again.';
          return;
        }
      } catch (_) {}
      el.classList.remove('open');
      const ws = _authWaiters.splice(0);
      ws.forEach(fn => fn(true));
      window.dispatchEvent(new CustomEvent('valinor-auth-updated'));
    });
  }
  $('auth-input').value = getApiKey();
  $('auth-err').textContent = errMsg || '';
  el.classList.add('open');
  setTimeout(() => $('auth-input').focus(), 20);
  return new Promise(res => _authWaiters.push(res));
}

async function apiFetch(url, opts) {
  const o = Object.assign({}, opts || {});
  o.headers = authHeaders(o.headers);
  const r = await fetch(url, o);
  if (r.status === 401) {
    promptApiKey(getApiKey() ? 'Saved API key was rejected (401).' : '');
    const err = new Error('Unauthorized (401)');
    err.status = 401;
    throw err;
  }
  return r;
}

/* ---- Authenticated SSE stream over fetch() ---- */
function apiStream(url, handlers) {
  let closed = false, ctrl = null, retryMs = 1000;

  async function pump() {
    while (!closed) {
      ctrl = new AbortController();
      try {
        const res = await fetch(url, {
          headers: authHeaders({ Accept: 'text/event-stream' }),
          cache: 'no-store',
          signal: ctrl.signal
        });
        if (res.status === 401) {
          if (handlers.onAuthError) handlers.onAuthError();
          const ok = await promptApiKey(getApiKey() ? 'Saved API key was rejected (401).' : '');
          if (!ok) { await new Promise(r => setTimeout(r, 3000)); continue; }
          continue;
        }
        if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
        retryMs = 1000;
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        while (!closed) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let sep;
          while ((sep = buf.indexOf('\n\n')) !== -1) {
            const raw = buf.slice(0, sep);
            buf = buf.slice(sep + 2);
            let ev = 'message', dataLines = [];
            for (const line of raw.split(/\r?\n/)) {
              if (line.startsWith('event:')) ev = line.slice(6).trim();
              else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
            }
            if (dataLines.length) {
              const payload = dataLines.join('\n');
              if (ev === 'init' && handlers.onInit) handlers.onInit(JSON.parse(payload));
              else if (ev === 'snapshot' && handlers.onSnapshot) handlers.onSnapshot(JSON.parse(payload));
            }
          }
        }
      } catch (e) {
        if (closed) break;
        if (handlers.onError) handlers.onError(e);
      }
      if (!closed) {
        await new Promise(r => setTimeout(r, retryMs));
        retryMs = Math.min(8000, Math.round(retryMs * 1.5));
      }
    }
  }
  pump();
  window.addEventListener('valinor-auth-updated', () => { if (ctrl) ctrl.abort(); });
  return { close() { closed = true; if (ctrl) ctrl.abort(); } };
}

/* ---- Theme registry, persistence & picker ---- */
const THEME_STORAGE = 'valinor-theme';
const VALINOR_THEMES = [
  {
    id: 'classic',
    name: 'Valinor Classic',
    desc: 'Obsidian forest · emerald · antique gold',
    swatches: [
      { name: 'Obsidian', hex: '#060d09' },
      { name: 'Forest',   hex: '#0b1a12' },
      { name: 'Emerald',  hex: '#34d399' },
      { name: 'Mithril',  hex: '#5eead4' },
      { name: 'Gold',     hex: '#f3d27a' }
    ]
  },
  {
    id: 'soft-dark',
    name: 'Valinor Soft Dark',
    desc: 'Velvet evergreen · moss · soft sage',
    swatches: [
      { name: 'Evergreen', hex: '#344c3d' },
      { name: 'Moss',      hex: '#738a6e' },
      { name: 'Sage',      hex: '#8ea58c' },
      { name: 'Mint',      hex: '#bfcfbb' },
      { name: 'Sage Hint', hex: '#d9e5d7' }
    ]
  },
  {
    id: 'soft-light',
    name: 'Valinor Soft Light',
    desc: 'Sage mist · mint · deep evergreen',
    swatches: [
      { name: 'Sage Hint', hex: '#d9e5d7' },
      { name: 'Mint',      hex: '#bfcfbb' },
      { name: 'Sage',      hex: '#8ea58c' },
      { name: 'Moss',      hex: '#738a6e' },
      { name: 'Evergreen', hex: '#344c3d' }
    ]
  },
  {
    id: 'soft-blue-dark',
    name: 'Valinor Soft Blue Dark',
    desc: 'Deep marine · harbor · soft sky',
    swatches: [
      { name: 'Marine', hex: '#1e3f66' },
      { name: 'Harbor', hex: '#2e5984' },
      { name: 'Slate',  hex: '#528aae' },
      { name: 'Steel',  hex: '#73a5c6' },
      { name: 'Sky',    hex: '#91bad6' },
      { name: 'Powder', hex: '#bcd2e8' }
    ]
  },
  {
    id: 'soft-blue-light',
    name: 'Valinor Soft Blue Light',
    desc: 'Powder mist · sky · deep marine',
    swatches: [
      { name: 'Powder', hex: '#bcd2e8' },
      { name: 'Sky',    hex: '#91bad6' },
      { name: 'Steel',  hex: '#73a5c6' },
      { name: 'Slate',  hex: '#528aae' },
      { name: 'Harbor', hex: '#2e5984' },
      { name: 'Marine', hex: '#1e3f66' }
    ]
  },
  {
    id: 'dark-purple',
    name: 'Valinor Dark Purple',
    desc: 'Midnight indigo · twilight · lavender',
    swatches: [
      { name: 'Midnight', hex: '#061429' },
      { name: 'Astral',   hex: '#182f55' },
      { name: 'Twilight', hex: '#4c5c8a' },
      { name: 'Lavender', hex: '#b8a6e3' },
      { name: 'Lilac',    hex: '#f6f3ff' }
    ]
  }
];

function normalizeThemeId(id) {
  if (id === 'soft') return 'soft-light';
  return VALINOR_THEMES.some(t => t.id === id) ? id : 'classic';
}

function getThemeId() {
  let saved = '';
  try { saved = localStorage.getItem(THEME_STORAGE) || ''; } catch (_) {}
  return normalizeThemeId(saved);
}

function getThemeDef(id) {
  const norm = normalizeThemeId(id);
  return VALINOR_THEMES.find(t => t.id === norm) || VALINOR_THEMES[0];
}

function applyTheme(id, persist = false) {
  const def = getThemeDef(id);
  document.documentElement.dataset.theme = def.id;
  if (persist) {
    try { localStorage.setItem(THEME_STORAGE, def.id); } catch (_) {}
  }
  syncThemeUi(def.id);
  window.dispatchEvent(new CustomEvent('valinor-theme-changed', { detail: { id: def.id, theme: def } }));
  return def;
}

function syncThemeUi(id) {
  const def = getThemeDef(id);
  document.querySelectorAll('.theme-picker').forEach(root => {
    const label = root.querySelector('.theme-btn-name');
    const dots = root.querySelector('.swatches');
    if (label) label.textContent = def.name;
    if (dots) {
      const n = def.swatches.length;
      const picks = [def.swatches[0], def.swatches[Math.floor(n / 2)], def.swatches[n - 1]];
      dots.innerHTML = picks.map(s => '<i style="background:' + s.hex + '"></i>').join('');
    }
    root.querySelectorAll('.theme-opt').forEach(opt => {
      opt.setAttribute('aria-checked', String(opt.dataset.theme === def.id));
    });
  });
  document.querySelectorAll('.theme-card').forEach(card => {
    const active = card.dataset.theme === def.id;
    card.setAttribute('aria-pressed', String(active));
    const badge = card.querySelector('.theme-card-badge');
    if (badge) {
      badge.textContent = active ? 'Active' : 'Select';
      badge.className = 'tag ' + (active ? 'decode ' : '') + 'theme-card-badge';
    }
  });
}

function initThemePicker(slotId) {
  const el = $(slotId || 'theme-picker');
  if (!el || el.dataset.ready) return;
  el.dataset.ready = '1';
  const cur = getThemeDef(getThemeId());
  const n = cur.swatches.length;
  const picks = [cur.swatches[0], cur.swatches[Math.floor(n / 2)], cur.swatches[n - 1]];
  el.innerHTML =
    '<button type="button" class="theme-btn" aria-haspopup="menu" aria-expanded="false" aria-label="Choose dashboard theme">' +
      '<span class="swatches">' + picks.map(s => '<i style="background:' + s.hex + '"></i>').join('') + '</span>' +
      '<span class="theme-btn-name">' + esc(cur.name) + '</span>' +
      '<svg class="chev" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>' +
    '</button>' +
    '<div class="theme-menu" role="menu" aria-label="Color theme">' +
      '<div class="theme-menu-hdr">Color Theme</div>' +
      VALINOR_THEMES.map(t =>
        '<button type="button" class="theme-opt" role="menuitemradio" data-theme="' + esc(t.id) + '" aria-checked="' + String(t.id === cur.id) + '">' +
          '<span class="theme-opt-name">' + esc(t.name) + '</span>' +
          '<span class="theme-opt-desc">' + esc(t.desc) + '</span>' +
          '<span class="theme-opt-check" aria-hidden="true">✓</span>' +
          '<span class="theme-bar" aria-hidden="true">' + t.swatches.map(s => '<span style="background:' + s.hex + '"></span>').join('') + '</span>' +
        '</button>'
      ).join('') +
    '</div>';

  const btn = el.querySelector('.theme-btn');
  const menu = el.querySelector('.theme-menu');
  const setOpen = open => {
    if (open) {
      const rect = btn.getBoundingClientRect();
      menu.classList.toggle('align-left', rect.right < 330);
    }
    menu.classList.toggle('open', open);
    btn.setAttribute('aria-expanded', String(open));
  };

  btn.addEventListener('click', e => {
    e.stopPropagation();
    setOpen(!menu.classList.contains('open'));
  });
  menu.addEventListener('click', e => {
    const opt = e.target.closest('.theme-opt');
    if (!opt) return;
    applyTheme(opt.dataset.theme, true);
    setOpen(false);
    btn.focus();
  });
  document.addEventListener('click', e => {
    if (!el.contains(e.target)) setOpen(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.classList.contains('open')) {
      setOpen(false);
      btn.focus();
    }
  });
}

function renderThemeCards(slotId) {
  const el = $(slotId || 'theme-cards');
  if (!el) return;
  const curId = getThemeId();
  el.innerHTML = VALINOR_THEMES.map(t => {
    const active = t.id === curId;
    return '<button type="button" class="theme-card" data-theme="' + esc(t.id) + '" aria-pressed="' + String(active) + '">' +
      '<div class="theme-card-top"><b>' + esc(t.name) + '</b><span class="tag ' + (active ? 'decode' : '') + ' theme-card-badge">' + (active ? 'Active' : 'Select') + '</span></div>' +
      '<div class="theme-card-desc">' + esc(t.desc) + '</div>' +
      '<div class="theme-card-pills" style="--n:' + t.swatches.length + '">' +
        t.swatches.map(s => '<div class="theme-card-pill" title="' + esc(s.name + ' · ' + s.hex.toUpperCase()) + '"><i style="background:' + s.hex + '"></i><span>' + esc(s.name) + '</span></div>').join('') +
      '</div>' +
    '</button>';
  }).join('');
  if (!el.dataset.bound) {
    el.dataset.bound = '1';
    el.addEventListener('click', e => {
      const card = e.target.closest('.theme-card');
      if (!card) return;
      applyTheme(card.dataset.theme, true);
    });
  }
}

applyTheme(getThemeId(), false);
window.addEventListener('storage', e => {
  if (e.key === THEME_STORAGE) applyTheme(getThemeId(), false);
});

/* ---- Brand SVG helper ---- */
const VALINOR_MARK_HTML =
  '<svg viewBox="0 0 64 64" aria-hidden="true">' +
  '<defs><linearGradient id="vmGold" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" style="stop-color:var(--mark-ring-1)"/><stop offset="50%" style="stop-color:var(--mark-ring-2)"/><stop offset="100%" style="stop-color:var(--mark-ring-3)"/></linearGradient>' +
  '<linearGradient id="vmEm" x1="0" y1="1" x2="1" y2="0"><stop offset="0%" style="stop-color:var(--mark-star-1)"/><stop offset="55%" style="stop-color:var(--mark-star-2)"/><stop offset="100%" style="stop-color:var(--mark-star-3)"/></linearGradient></defs>' +
  '<circle cx="32" cy="32" r="29.5" style="fill:var(--mark-bg)" stroke="url(#vmGold)" stroke-width="2.6"/>' +
  '<path d="M32 10 L35.8 25.5 L48 16 L38.5 28.2 L54 32 L38.5 35.8 L48 48 L35.8 38.5 L32 54 L28.2 38.5 L16 48 L25.5 35.8 L10 32 L25.5 28.2 L16 16 L28.2 25.5 Z" fill="url(#vmEm)"/>' +
  '<circle cx="32" cy="32" r="4.2" style="fill:var(--mark-bg);stroke:var(--mark-core-stroke)" stroke-width="1.8"/><circle cx="32" cy="32" r="1.7" style="fill:var(--mark-core-dot)"/></svg>';

function renderBrand(slotId) {
  const el = $(slotId || 'brand');
  if (el) el.innerHTML = VALINOR_MARK_HTML + '<span class="word">Valinor</span><span class="submark">Engine</span>';
  initThemePicker('theme-picker');
}

/* ---- Header line for pages that don't hold the live stream open ---- */
async function pageHeader() {
  try {
    const r = await apiFetch('api/snapshot');
    const d = await r.json();
    const sv = d.server || {}, bits = [];
    if (sv.model) bits.push('<b>' + esc(model(sv.model)) + '</b>');
    if (num(sv.n_ctx)) bits.push(Math.round(sv.n_ctx / 1024) + 'K ctx');
    if (sv.drafter) bits.push(esc(sv.drafter));
    if (num(sv.uptime_s) && sv.status === 'up') bits.push('up ' + secs(sv.uptime_s));
    bits.push(esc(location.host));
    $('meta').innerHTML = bits.join(' · ');
    const st = sv.status === 'down' ? 'offline' : sv.status === 'loading' ? 'loading' : d.phase;
    const names = { idle: 'Idle', prefill: 'Prefilling', decode: 'Decoding', offline: 'Disconnected', loading: 'Loading model', unknown: 'Waiting' };
    $('pill').className = 'pill ' + st;
    $('pillt').textContent = names[st] || st;
    return d;
  } catch (e) {
    if (e && e.status === 401) {
      $('meta').textContent = 'API key required';
      $('pill').className = 'pill auth';
      $('pillt').textContent = 'Locked';
    } else {
      $('meta').textContent = 'Server not answering';
      $('pill').className = 'pill stale';
      $('pillt').textContent = 'Disconnected';
    }
    return null;
  }
}
