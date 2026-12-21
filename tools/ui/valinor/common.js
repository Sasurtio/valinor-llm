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

/* ---- Brand SVG helper ---- */
const VALINOR_MARK_HTML =
  '<svg viewBox="0 0 64 64" aria-hidden="true">' +
  '<defs><linearGradient id="vmGold" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#fef08a"/><stop offset="50%" stop-color="#d9a441"/><stop offset="100%" stop-color="#855814"/></linearGradient>' +
  '<linearGradient id="vmEm" x1="0" y1="1" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="55%" stop-color="#34d399"/><stop offset="100%" stop-color="#f3d27a"/></linearGradient></defs>' +
  '<circle cx="32" cy="32" r="29.5" fill="#060d09" stroke="url(#vmGold)" stroke-width="2.6"/>' +
  '<path d="M32 10 L35.8 25.5 L48 16 L38.5 28.2 L54 32 L38.5 35.8 L48 48 L35.8 38.5 L32 54 L28.2 38.5 L16 48 L25.5 35.8 L10 32 L25.5 28.2 L16 16 L28.2 25.5 Z" fill="url(#vmEm)"/>' +
  '<circle cx="32" cy="32" r="4.2" fill="#060d09" stroke="#f3d27a" stroke-width="1.8"/><circle cx="32" cy="32" r="1.7" fill="#fef08a"/></svg>';

function renderBrand(slotId) {
  const el = $(slotId || 'brand');
  if (el) el.innerHTML = VALINOR_MARK_HTML + '<span class="word">Valinor</span><span class="submark">Engine</span>';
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
