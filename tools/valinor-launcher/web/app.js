/* Valinor Launcher Frontend Controller */
(() => {
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmtBytes = b => {
    if (!b || b <= 0) return '0 B';
    const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let i = 0, v = b;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + ' ' + u[i];
  };
  const fmtTps = v => (typeof v === 'number' && v > 0) ? v.toFixed(1) + ' t/s' : '—';
  const DISK_WRITE_WARN_BPS = 20e6;
  const DISK_WRITE_HIGH_BPS = 50e6;
  const fmtMbs = bps => {
    if (typeof bps !== 'number' || !isFinite(bps) || bps < 0) return '—';
    const mb = bps / 1e6;
    return (mb < 10 ? mb.toFixed(1) : mb.toFixed(0)) + ' MB/s';
  };
  const VISION_ICO_SVG =
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="2" y="3" width="12" height="10" rx="2"/>' +
    '<circle cx="5.7" cy="6.6" r="1" fill="currentColor" stroke="none"/>' +
    '<path d="M2.5 11.5l3.2-3.1 2.4 2.3 2-1.9 3.4 2.7"/></svg>';
  const visionTag = (hasVision, imgCount) => {
    const n = (typeof imgCount === 'number' && imgCount > 0) ? imgCount : (hasVision ? 1 : 0);
    if (!n) return '';
    const tip = n > 1 ? 'Vision request (' + n + ' images)' : 'Vision request (1 image)';
    return '<span class="tag vision" title="' + esc(tip) + '">' + VISION_ICO_SVG + 'Vision' + (n > 1 ? ' ×' + n : '') + '</span>';
  };

  const THEMES = [
    { id:'classic',         name:'Valinor Classic',         desc:'Obsidian forest · emerald · antique gold', swatches:['#060d09','#0b1a12','#34d399','#5eead4','#f3d27a'] },
    { id:'soft-dark',       name:'Valinor Soft Dark',       desc:'Velvet evergreen · moss · soft sage',      swatches:['#344c3d','#738a6e','#8ea58c','#bfcfbb','#d9e5d7'] },
    { id:'soft-light',      name:'Valinor Soft Light',      desc:'Sage mist · mint · deep evergreen',        swatches:['#d9e5d7','#bfcfbb','#8ea58c','#738a6e','#344c3d'] },
    { id:'soft-blue-dark',  name:'Valinor Soft Blue Dark',  desc:'Deep marine · harbor · soft sky',          swatches:['#1e3f66','#2e5984','#528aae','#91bad6','#bcd2e8'] },
    { id:'soft-blue-light', name:'Valinor Soft Blue Light', desc:'Powder mist · sky · deep marine',          swatches:['#bcd2e8','#91bad6','#528aae','#2e5984','#1e3f66'] },
    { id:'dark-purple',     name:'Valinor Dark Purple',     desc:'Midnight indigo · twilight · lavender',    swatches:['#061429','#182f55','#4c5c8a','#b8a6e3','#f6f3ff'] }
  ];

  const BRAND_SVG =
    '<svg viewBox="0 0 64 64" aria-hidden="true">' +
    '<defs><linearGradient id="vmGold" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" style="stop-color:var(--mark-ring-1)"/><stop offset="50%" style="stop-color:var(--mark-ring-2)"/><stop offset="100%" style="stop-color:var(--mark-ring-3)"/></linearGradient>' +
    '<linearGradient id="vmEm" x1="0" y1="1" x2="1" y2="0"><stop offset="0%" style="stop-color:var(--mark-star-1)"/><stop offset="55%" style="stop-color:var(--mark-star-2)"/><stop offset="100%" style="stop-color:var(--mark-star-3)"/></linearGradient></defs>' +
    '<circle cx="32" cy="32" r="29.5" style="fill:var(--mark-bg)" stroke="url(#vmGold)" stroke-width="2.6"/>' +
    '<path d="M32 10 L35.8 25.5 L48 16 L38.5 28.2 L54 32 L38.5 35.8 L48 48 L35.8 38.5 L32 54 L28.2 38.5 L16 48 L25.5 35.8 L10 32 L25.5 28.2 L16 16 L28.2 25.5 Z" fill="url(#vmEm)"/>' +
    '<circle cx="32" cy="32" r="4.2" style="fill:var(--mark-bg);stroke:var(--mark-core-stroke)" stroke-width="1.8"/><circle cx="32" cy="32" r="1.7" style="fill:var(--mark-core-dot)"/></svg>';

  let STATE = null;
  let MODELS = { models:[], drafters:[], mmprojs:[], vocabs:[] };
  let SETTINGS = null;
  let UPDATE = null;
  let API_KEYS = { require_auth:false, auth_active:false, active_count:0, total_count:0, active_file_path:'', keys:[] };
  let editingKeyId = null;
  let pendingDeleteKey = null;
  let lastLogSeq = 0;
  let totalLogLines = 0;
  let lastModelsRev = -1;
  let bannerDismissed = false;
  let toastTimer = null;
  let serverTransition = '';
  let peakDiskReadMbs = 200;
  let peakDiskWriteMbs = 100;

  const HAS_BASE_SELECT = !!(window.CSS && CSS.supports && CSS.supports('appearance', 'base-select'));
  const SELECT_BTN_HTML = HAS_BASE_SELECT ? '<button type="button"><selectedcontent></selectedcontent></button>' : '';

  function initCustomSelectButtons() {
    if (!HAS_BASE_SELECT) return;
    document.querySelectorAll('select').forEach(sel => {
      if (!sel.querySelector(':scope > button')) {
        sel.insertAdjacentHTML('afterbegin', SELECT_BTN_HTML);
      }
    });
  }

  async function api(url, method = 'GET', body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const r = await fetch(url, opts);
    return await r.json();
  }

  function showPopoverSafe(el) {
    if (el && typeof el.showPopover === 'function') {
      try { if (!el.matches(':popover-open')) el.showPopover(); } catch (_) {}
    }
  }
  function hidePopoverSafe(el) {
    if (el && typeof el.hidePopover === 'function') {
      try { if (el.matches(':popover-open')) el.hidePopover(); } catch (_) {}
    }
  }

  function showToast(msg, isErr = false) {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'toast show' + (isErr ? ' err' : '');
    showPopoverSafe(el);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.classList.remove('show');
      hidePopoverSafe(el);
    }, 3600);
  }

  /* ---- Brand & 6-Theme Picker ---- */
  function applyTheme(id, save = false) {
    const t = THEMES.find(x => x.id === id) || THEMES[0];
    document.documentElement.dataset.theme = t.id;
    try { localStorage.setItem('valinor-theme', t.id); } catch (_) {}
    renderThemeWidgets(t.id);
    if (save) {
      api('/api/settings', 'POST', { theme: t.id }).catch(() => {});
    }
  }

  function renderThemeWidgets(activeId) {
    const cur = THEMES.find(x => x.id === activeId) || THEMES[0];
    const tp = $('theme-picker');
    if (tp && !tp.dataset.init) {
      tp.dataset.init = '1';
      tp.innerHTML =
        '<button type="button" class="theme-btn" id="theme-btn" aria-expanded="false">' +
          '<span class="swatches" id="theme-dots"></span><span id="theme-name"></span>' +
        '</button>' +
        '<div class="theme-menu" id="theme-menu">' +
          THEMES.map(t =>
            '<button type="button" class="theme-opt" data-theme="' + t.id + '">' +
              '<div><div style="font-weight:700;font-size:12.5px">' + esc(t.name) + '</div><div style="font-size:11px;color:var(--mute)">' + esc(t.desc) + '</div></div>' +
              '<span class="tag theme-chk">✓</span>' +
              '<div class="theme-bar">' + t.swatches.map(h => '<span style="background:' + h + '"></span>').join('') + '</div>' +
            '</button>'
          ).join('') +
        '</div>';
      $('theme-btn').addEventListener('click', e => {
        e.stopPropagation();
        const open = !$('theme-menu').classList.contains('open');
        $('theme-menu').classList.toggle('open', open);
        $('theme-btn').setAttribute('aria-expanded', String(open));
      });
      $('theme-menu').addEventListener('click', e => {
        const opt = e.target.closest('.theme-opt');
        if (!opt) return;
        applyTheme(opt.dataset.theme, true);
        $('theme-menu').classList.remove('open');
      });
      document.addEventListener('click', e => {
        if (!tp.contains(e.target)) $('theme-menu').classList.remove('open');
      });
    }
    if ($('theme-name')) $('theme-name').textContent = cur.name.replace('Valinor ', '');
    if ($('theme-dots')) $('theme-dots').innerHTML = [cur.swatches[0], cur.swatches[2], cur.swatches[4]].map(h => '<i style="background:' + h + '"></i>').join('');
    document.querySelectorAll('.theme-opt').forEach(o => {
      const on = o.dataset.theme === cur.id;
      o.setAttribute('aria-checked', String(on));
      o.querySelector('.theme-chk').style.visibility = on ? 'visible' : 'hidden';
    });

    const cards = $('settings-theme-cards');
    if (cards) {
      cards.innerHTML = THEMES.map(t => {
        const on = t.id === cur.id;
        return '<button type="button" class="theme-card" data-theme="' + t.id + '" aria-pressed="' + String(on) + '">' +
          '<div style="display:flex;justify-content:space-between;width:100%"><strong>' + esc(t.name) + '</strong>' +
          '<span class="tag ' + (on ? 'dec' : '') + '">' + (on ? 'Active' : 'Select') + '</span></div>' +
          '<div style="font-size:11.5px;color:var(--mute)">' + esc(t.desc) + '</div>' +
          '<div class="theme-card-pills" style="--n:' + t.swatches.length + '">' + t.swatches.map(h => '<i style="background:' + h + '"></i>').join('') + '</div>' +
        '</button>';
      }).join('');
      if (!cards.dataset.bound) {
        cards.dataset.bound = '1';
        cards.addEventListener('click', e => {
          const c = e.target.closest('.theme-card');
          if (c) applyTheme(c.dataset.theme, true);
        });
      }
    }
  }

  /* ---- ELI5 Smart Tooltip Engine ---- */
  function initTooltips() {
    const tip = $('valinor-tooltip');
    let activeTarget = null;
    function showTip(el) {
      const key = el.dataset.tip;
      const d = window.VALINOR_TOOLTIPS && window.VALINOR_TOOLTIPS[key];
      if (!d) return;
      activeTarget = el;
      tip.innerHTML =
        '<div class="tt-title">' + esc(d.title) + (d.hot ? ' <span class="tag hot-tag">⚡ Hot Reload</span>' : '') + '</div>' +
        '<div class="tt-eli5">' + esc(d.eli5) + '</div>' +
        '<div class="tt-good"><b>Good for:</b> ' + esc(d.good) + '</div>';
      showPopoverSafe(tip);
      tip.classList.add('show');
      const r = el.getBoundingClientRect();
      const tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = r.left + r.width / 2 - tw / 2;
      let top = r.bottom + 8;
      if (left + tw > window.innerWidth - 12) left = window.innerWidth - tw - 12;
      if (left < 12) left = 12;
      if (top + th > window.innerHeight - 12) top = r.top - th - 8;
      if (top < 12) top = 12;
      tip.style.left = left + 'px';
      tip.style.top = top + 'px';
    }
    function hideTip() { activeTarget = null; tip.classList.remove('show'); hidePopoverSafe(tip); }
    document.addEventListener('mouseover', e => {
      const q = e.target.closest('.tip-q');
      if (q) showTip(q);
      else if (activeTarget && !activeTarget.contains(e.target)) hideTip();
    });
    document.addEventListener('focusin', e => {
      const q = e.target.closest('.tip-q');
      if (q) showTip(q);
    });
    document.addEventListener('focusout', e => {
      if (e.target.closest('.tip-q')) hideTip();
    });
  }

  /* ---- Populate Local GGUF Dropdowns (with Model Default option when built-in) ---- */
  function populateFileDropdown(selId, hintId, items, currentPath, placeholder, modelDefaultLabel, modelDefaultHint) {
    const sel = $(selId);
    let html = '';
    let foundCurrent = !currentPath;

    if (modelDefaultLabel) {
      const isDef = currentPath === '__model_default__';
      if (isDef) foundCurrent = true;
      html += '<option value="__model_default__"' + (isDef ? ' selected' : '') + '>★ Model Default (' + esc(modelDefaultLabel) + ')</option>';
    }
    html += '<option value=""' + (!currentPath ? ' selected' : '') + '>' + esc(placeholder) + '</option>';

    for (const it of items) {
      const selAttr = it.path === currentPath ? ' selected' : '';
      if (selAttr) foundCurrent = true;
      const fam = it.caps && it.caps.family_label ? '[' + it.caps.family_label + '] ' : '';
      const shards = it.shard_count > 1 ? ' · ' + it.shard_count + ' parts' : '';
      const label = fam + it.display_name + ' (' + fmtBytes(it.total_bytes) + shards + ')';
      html += '<option value="' + esc(it.path) + '"' + selAttr + '>' + esc(label) + '</option>';
    }
    if (!foundCurrent && currentPath && currentPath !== '__model_default__') {
      const base = currentPath.split(/[\\/]/).pop();
      html += '<option value="' + esc(currentPath) + '" selected>Custom: ' + esc(base) + '</option>';
    }
    sel.innerHTML = SELECT_BTN_HTML + html;

    const hintText = (currentPath === '__model_default__')
      ? (modelDefaultHint || ('Using ' + (modelDefaultLabel || 'Model Default')))
      : (currentPath || '');
    $(hintId).textContent = hintText;
    $(hintId).title = hintText;
  }

  function setFileRowDisabled(rowId, selId, disabled) {
    const row = $(rowId);
    const sel = $(selId);
    if (sel) sel.disabled = disabled;
    if (row) {
      row.classList.toggle('row-disabled', disabled);
      row.querySelectorAll('button').forEach(b => { b.disabled = disabled; });
    }
  }

  function renderLocalModels() {
    const cfg  = STATE ? STATE.config : {};
    const caps = (STATE && STATE.model_caps) || {};
    const hasModel = !!(cfg.model_path && cfg.model_path.trim());
    const defVocabPath = (STATE && STATE.default_vocab_path) || '';
    const defVocabName = defVocabPath ? defVocabPath.split(/[\\/]/).pop() : '';

    populateFileDropdown('sel-model', 'hint-model', MODELS.models || [], cfg.model_path || '',
      '— Select a local GGUF model —', '', '');

    setFileRowDisabled('row-draft',  'sel-draft',  !hasModel);
    setFileRowDisabled('row-vocab',  'sel-vocab',  !hasModel);
    setFileRowDisabled('row-mmproj', 'sel-mmproj', !hasModel);

    if (!hasModel) {
      populateFileDropdown('sel-draft',  'hint-draft',  [], '', '— Select a model first —', '', '');
      populateFileDropdown('sel-vocab',  'hint-vocab',  [], '', '— Select a model first —', '', '');
      populateFileDropdown('sel-mmproj', 'hint-mmproj', [], '', '— Select a model first —', '', '');
    } else {
      const compatDrafters = (MODELS.drafters || []).filter(x => x.compatible !== false);
      const compatVocabs   = (MODELS.vocabs   || []).filter(x => x.compatible !== false);
      const compatMmprojs  = (MODELS.mmprojs  || []).filter(x => x.compatible !== false);

      const draftPlaceholder = caps.has_builtin_drafter
        ? '— None (Disable Drafter) —'
        : (compatDrafters.length === 0 ? '— None (no compatible drafters found) —' : '— None (no speculative drafter) —');
      populateFileDropdown('sel-draft', 'hint-draft', compatDrafters, cfg.draft_path || '',
        draftPlaceholder,
        caps.has_builtin_drafter ? (caps.builtin_drafter_label || 'Built-in Drafter') : '',
        caps.has_builtin_drafter ? 'Using model\'s built-in speculative drafter (--spec-type draft-mtp)' : '');

      const vocabPlaceholder = (!defVocabName && compatVocabs.length === 0)
        ? '— None (no compatible vocabs found) —' : '— None —';
      populateFileDropdown('sel-vocab', 'hint-vocab', compatVocabs, cfg.vocab_path || '',
        vocabPlaceholder,
        defVocabName ? defVocabName : '',
        defVocabPath ? ('Auto-discovered: ' + defVocabPath) : '');

      const mmprojPlaceholder = (!caps.has_builtin_vision && compatMmprojs.length === 0)
        ? '— None (no compatible vision projector found) —' : '— None (text-only) —';
      populateFileDropdown('sel-mmproj', 'hint-mmproj', compatMmprojs, cfg.mmproj_path || '',
        mmprojPlaceholder,
        caps.has_builtin_vision ? (caps.builtin_vision_label || 'Built-in Vision') : '',
        caps.has_builtin_vision ? 'Using model\'s built-in vision encoder' : '');
    }

    const total = (MODELS.models||[]).length + (MODELS.drafters||[]).length + (MODELS.mmprojs||[]).length;
    $('scan-count').textContent = total + ' local GGUFs found';
  }

  function setSelectValue(id, val) {
    const el = $(id);
    if (!el) return;
    const s = String(val);
    let exists = false;
    for (const o of el.options) { if (o.value === s) { exists = true; break; } }
    if (!exists && s !== '') {
      const opt = document.createElement('option');
      opt.value = s; opt.textContent = s;
      el.appendChild(opt);
    }
    el.value = s;
  }

  function updateStartStopButton(running, rocmOk) {
    const btnSS = $('btn-start-stop');
    if (!btnSS) return;
    if (serverTransition === 'stopping') {
      btnSS.textContent = '■ Stopping…';
      btnSS.className = 'danger';
      btnSS.disabled = true;
    } else if (serverTransition === 'starting') {
      btnSS.textContent = '▶ Starting…';
      btnSS.className = 'primary';
      btnSS.disabled = true;
    } else if (running) {
      btnSS.textContent = '■ Stop Server';
      btnSS.className = 'danger';
      btnSS.disabled = false;
    } else {
      btnSS.textContent = '▶ Start Server';
      btnSS.className = 'primary';
      btnSS.disabled = !rocmOk;
    }
  }

  /* ---- Render Full Launcher State ---- */
  function renderState() {
    if (!STATE) return;
    const c = STATE.config;
    const running = STATE.server_running;
    const rocmOk = STATE.rocm && STATE.rocm.available;

    const phase = !rocmOk ? 'Missing' : (serverTransition === 'stopping' ? 'Stopping…' : (STATE.phase || 'Stopped'));
    $('status-pill').className = 'pill ' + (serverTransition === 'stopping' ? 'Loading' : phase);
    $('status-text').textContent = !rocmOk ? 'ROCm Missing' : phase;
    $('hw-banner').textContent = STATE.hw_banner || '';

    updateStartStopButton(running, rocmOk);

    const webUiReady = running && serverTransition !== 'stopping' && (phase === 'Ready' || phase === 'Prefilling' || phase === 'Decoding' || !!STATE.listening_url);
    $('btn-open-webui').disabled = !webUiReady;

    // API Keys tab badge inside Settings
    const akSum = STATE.api_keys || {};
    const akBadge = $('ak-tab-badge');
    if (akBadge) {
      if (akSum.auth_active && akSum.active_count > 0) {
        akBadge.hidden = false;
        akBadge.className = 'tag dec';
        akBadge.textContent = String(akSum.active_count);
      } else if (akSum.total_count > 0) {
        akBadge.hidden = false;
        akBadge.className = 'tag';
        akBadge.textContent = 'Off';
      } else {
        akBadge.hidden = true;
      }
    }

    // Hot Reload vs Apply & Restart buttons
    const diff = STATE.diff || {};
    const btnHot = $('btn-hot-reload');
    const btnRst = $('btn-apply-restart');
    if (running && diff.can_hot_reload) {
      btnHot.hidden = false;
      btnHot.title = 'Live-apply without reboot (~20 ms): ' + (diff.hot_fields || []).join(', ');
      btnRst.hidden = true;
    } else if (running && diff.requires_restart) {
      btnHot.hidden = true;
      btnRst.hidden = false;
      btnRst.title = 'Restart required for: ' + (diff.cold_fields || []).join(', ');
    } else {
      btnHot.hidden = true;
      btnRst.hidden = true;
    }

    // ROCm banner
    const rBanner = $('banner-rocm');
    if (!rocmOk) {
      rBanner.hidden = false;
      const fam = (STATE.rocm && STATE.rocm.gpu_family) || 'gfx110X';
      $('banner-rocm-text').textContent = (STATE.rocm && STATE.rocm.error) || 'AMD ROCm runtime not detected.';
      $('btn-rocm-auto').textContent = 'Auto-Download ROCm 10.2 (' + fam + ')';
    } else {
      rBanner.hidden = true;
    }

    // Profiles dropdown
    const ps = $('prof-select');
    const profs = STATE.profiles || [];
    ps.innerHTML = SELECT_BTN_HTML + '<option value="">— Saved profiles (' + profs.length + ') —</option>' +
      profs.map(p => '<option value="' + esc(p) + '"' + (p === STATE.active_profile ? ' selected' : '') + '>' + esc(p) + '</option>').join('');
    if (STATE.active_profile && document.activeElement !== $('prof-name')) {
      $('prof-name').value = STATE.active_profile;
    }
    $('btn-prof-del').disabled = !STATE.active_profile;

    renderLocalModels();

    // Core Config fields
    $('cfg-autopilot').checked = !!c.autopilot;
    $('wrap-ple-ram').hidden = !STATE.plan_has_ple;
    setSelectValue('cfg-ple-ram', c.ple_ram);
    setSelectValue('cfg-ctx', c.n_ctx);
    setSelectValue('cfg-cache-ram', c.cache_ram);
    setSelectValue('cfg-kv-preset', c.kv_preset);
    setSelectValue('cfg-topology', c.topology);
    setSelectValue('cfg-draft-nmax', c.draft_nmax);
    if (document.activeElement !== $('cfg-host')) $('cfg-host').value = c.host || '127.0.0.1';
    if (document.activeElement !== $('cfg-port')) $('cfg-port').value = c.port || 18480;

    // Model Family badge & Dynamic Thinking / Reasoning controls
    const caps = STATE.model_caps || {};
    const badge = $('model-family-badge');
    if (caps.probed && caps.family_label) {
      badge.hidden = false;
      let txt = caps.family_label;
      if (caps.expert_count > 0) txt += ' · ' + caps.expert_count + 'E';
      badge.textContent = txt;
    } else {
      badge.hidden = true;
    }

    const rBox = $('box-reasoning');
    if (caps.probed && (caps.supports_thinking || caps.supports_reasoning_effort)) {
      rBox.hidden = false;
      $('wrap-reasoning').hidden = !caps.supports_thinking;
      $('wrap-reasoning-budget').hidden = !caps.supports_thinking;
      $('wrap-reasoning-preserve').hidden = !caps.supports_reasoning_preserve;
      setSelectValue('cfg-reasoning', c.reasoning || 'auto');
      setSelectValue('cfg-reasoning-budget', c.reasoning_budget ?? -1);
      setSelectValue('cfg-reasoning-preserve', c.reasoning_preserve || 'auto');

      const effWrap = $('wrap-reasoning-effort');
      if (caps.supports_reasoning_effort) {
        effWrap.hidden = false;
        const lvls = (caps.reasoning_effort_levels && caps.reasoning_effort_levels.length)
          ? caps.reasoning_effort_levels : ['low', 'medium', 'high'];
        const selEff = $('cfg-reasoning-effort');
        selEff.innerHTML = SELECT_BTN_HTML + '<option value="default">Default (Model Template)</option>' +
          lvls.map(l => '<option value="' + esc(l) + '">' + esc(l.charAt(0).toUpperCase() + l.slice(1)) + '</option>').join('');
        setSelectValue('cfg-reasoning-effort', c.reasoning_effort || 'default');
      } else {
        effWrap.hidden = true;
      }
    } else {
      rBox.hidden = true;
    }

    // Advanced modal fields
    setSelectValue('cfg-batch', c.n_batch);
    setSelectValue('cfg-ubatch', c.n_ubatch);
    if (document.activeElement !== $('cfg-ngl')) $('cfg-ngl').value = c.n_gpu_layers;
    setSelectValue('cfg-fa', c.flash_attn);
    setSelectValue('cfg-parallel', c.parallel);
    if (document.activeElement !== $('cfg-threads')) $('cfg-threads').value = c.threads;
    setSelectValue('cfg-kv-host-sparse', c.kv_host_sparse);
    setSelectValue('cfg-ubatch-fit-nkv', c.ubatch_fit_nkv);
    setSelectValue('cfg-spec-evict', c.spec_prefill_evict);
    setSelectValue('cfg-spec-skip-taps', c.spec_skip_taps);
    setSelectValue('cfg-mmproj-lazy', c.mmproj_lazy_gpu);
    setSelectValue('cfg-moe-cache', c.moe_cache);
    setSelectValue('cfg-moe-tail-skip', c.moe_tail_skip);
    setSelectValue('cfg-cpu-moe', c.cpu_moe);
    setSelectValue('cfg-deadline', c.decode_deadline_ms);
    $('cfg-mlock').checked = !!c.mlock;
    $('cfg-no-mmap').checked = !!c.no_mmap;

    const setInp = (id, val) => { const el = $(id); if (el && document.activeElement !== el) el.value = val ?? ''; };
    setInp('cfg-samp-temp',              c.samp_temp);
    setInp('cfg-samp-top-p',             c.samp_top_p);
    setInp('cfg-samp-top-k',             c.samp_top_k);
    setInp('cfg-samp-min-p',             c.samp_min_p);
    setInp('cfg-samp-repeat-penalty',    c.samp_repeat_penalty);
    setInp('cfg-samp-repeat-last-n',     c.samp_repeat_last_n);
    setInp('cfg-samp-presence-penalty',  c.samp_presence_penalty);
    setInp('cfg-samp-frequency-penalty', c.samp_frequency_penalty);
    setInp('cfg-samp-dry-multiplier',    c.samp_dry_multiplier);
    setInp('cfg-samp-xtc-probability',   c.samp_xtc_probability);
    setInp('cfg-samp-typical-p',         c.samp_typical_p);
    setInp('cfg-samp-seed',              c.samp_seed);

    setSelectValue('cfg-env-graphs', c.env_disable_graphs);
    setSelectValue('cfg-env-fusion', c.env_disable_fusion);
    setSelectValue('cfg-env-dense-f16', c.env_dense_f16);
    setSelectValue('cfg-env-wres', c.env_wres_fuse);
    setSelectValue('cfg-env-moe-shadow', c.env_moe_shadow_patch);
    if (document.activeElement !== $('cfg-extra-args')) $('cfg-extra-args').value = c.extra_args || '';

    $('plan-summary').textContent = STATE.plan_summary || '';
    refreshCliPreview();
  }

  async function refreshCliPreview() {
    try {
      const r = await api('/api/cli');
      $('cli-preview').textContent = r.cli || '';
    } catch (_) {}
  }

  async function patchConfig(patch, opts = {}) {
    try {
      const r = await api('/api/config', 'POST', {
        patch,
        recompute: opts.recompute !== false,
        overwrite_safe: !!opts.overwrite_safe
      });
      if (r.models) MODELS = r.models;
      if (r.state) { STATE = r.state; renderState(); }
    } catch (e) {
      showToast('Failed to update config', true);
    }
  }

  /* ---- Live Telemetry + Sparklines ---- */
  function renderSpark(svgId, arr, colorVar) {
    const svg = $(svgId);
    if (!svg || !arr || arr.length < 2) return;
    const w = 84, h = 20;
    const pts = arr.map((v, i) => {
      const x = (i / Math.max(1, arr.length - 1)) * w;
      const y = h - 2 - (Math.max(0, Math.min(100, v)) / 100) * (h - 4);
      return x.toFixed(1) + ',' + y.toFixed(1);
    }).join(' ');
    svg.innerHTML = '<polyline fill="none" stroke="var(' + colorVar + ')" stroke-width="1.6" points="' + pts + '"/>';
  }
  function renderSparkScaled(svgId, arr, minMax, colorVar) {
    const svg = $(svgId);
    if (!svg || !arr || arr.length < 2) return;
    const w = 84, h = 20;
    const maxV = Math.max(minMax, ...arr.map(v => (typeof v === 'number' && isFinite(v) && v > 0) ? v : 0));
    const pts = arr.map((v, i) => {
      const x = (i / Math.max(1, arr.length - 1)) * w;
      const clamped = Math.max(0, Math.min(maxV, (typeof v === 'number' && isFinite(v)) ? v : 0));
      const y = h - 2 - (clamped / maxV) * (h - 4);
      return x.toFixed(1) + ',' + y.toFixed(1);
    }).join(' ');
    svg.innerHTML = '<polyline fill="none" stroke="var(' + colorVar + ')" stroke-width="1.6" points="' + pts + '"/>';
  }

  async function pollTelemetry() {
    try {
      const d = await api('/api/telemetry');
      if (STATE) {
        STATE.server_running = d.server_running;
        STATE.phase = d.phase;
        STATE.listening_url = d.listening_url;
      }
      if (typeof d.models_revision === 'number' && d.models_revision !== lastModelsRev) {
        lastModelsRev = d.models_revision;
        api('/api/models').then(m => { MODELS = m; renderLocalModels(); }).catch(() => {});
      }
      if (d.models_scanning) {
        $('scan-count').textContent = 'Scanning local GGUFs…';
      }

      const rocmOk = STATE && STATE.rocm && STATE.rocm.available;
      if (serverTransition === 'stopping' && !d.server_running) {
        serverTransition = '';
      }
      const phase = !rocmOk ? 'Missing' : (serverTransition === 'stopping' ? 'Stopping…' : (d.phase || 'Stopped'));
      $('status-pill').className = 'pill ' + (serverTransition === 'stopping' ? 'Loading' : phase);
      $('status-text').textContent = !rocmOk ? 'ROCm Missing' : phase;

      updateStartStopButton(d.server_running, rocmOk);
      $('btn-open-webui').disabled = !(d.server_running && serverTransition !== 'stopping' && (phase === 'Ready' || phase === 'Prefilling' || phase === 'Decoding' || !!d.listening_url));

      const inf = d.inference || {};
      const liveVis = $('live-vision-badge');
      if (liveVis) {
        const liveVisN = (inf.is_live_pp || inf.is_live_tg)
          ? ((typeof inf.live_vision_images === 'number' && inf.live_vision_images > 0) ? inf.live_vision_images : (inf.is_live_vision ? 1 : 0))
          : 0;
        if (liveVisN > 0) {
          liveVis.hidden = false;
          liveVis.title = liveVisN > 1 ? 'Vision request (' + liveVisN + ' images)' : 'Vision request (1 image)';
          liveVis.innerHTML = VISION_ICO_SVG + 'Vision' + (liveVisN > 1 ? ' ×' + liveVisN : '');
        } else {
          liveVis.hidden = true;
        }
      }
      $('kpi-tg').textContent = fmtTps(inf.current_tg_tps);
      $('kpi-tg-sub').textContent = inf.is_live_tg ? (inf.live_gen_tokens + ' tok live') : (inf.current_tg_tps > 0 ? 'Last request' : 'Idle');
      $('kpi-pp').textContent = fmtTps(inf.current_pp_tps);
      $('kpi-pp-sub').textContent = inf.is_live_pp ? (Math.round((inf.live_prompt_progress || 0) * 100) + '% prompt') : (inf.current_pp_tps > 0 ? 'Last prompt' : 'Idle');
      $('kpi-draft').textContent = inf.has_draft_stats ? inf.last_draft_acc_pct.toFixed(1) + '%' : '—';
      $('kpi-draft-sub').textContent = inf.has_draft_stats ? ('mean ' + inf.last_draft_mean_len.toFixed(2) + ' tok/step') : 'No drafter';
      $('kpi-moe').textContent = inf.has_moe_stats ? inf.moe_hit_pct.toFixed(1) + '%' : '—';
      $('kpi-moe-sub').textContent = inf.has_moe_stats ? (inf.moe_pool_used + '/' + inf.moe_pool_cap + ' slots') : 'Pool idle';

      const hw = d.hw || {};
      $('m-cpu-val').textContent = (hw.cpu_pct || 0).toFixed(0) + '%';
      $('m-cpu-bar').style.width = Math.min(100, hw.cpu_pct || 0) + '%';
      const ramUsedG = (hw.ram_used_mib || 0) / 1024;
      const ramTotG  = (hw.ram_total_mib || 0) / 1024;
      $('m-ram-val').textContent = ramUsedG.toFixed(1) + ' / ' + ramTotG.toFixed(1) + ' GiB (' + (hw.ram_pct || 0).toFixed(0) + '%)';
      $('m-ram-bar').style.width = Math.min(100, hw.ram_pct || 0) + '%';

      // Allocated Host Arena (or Engine RAM with "No Arena Cap" when no arena is used)
      const arenaMib = (d.server_running && inf.arena_alloc_mib > 0) ? inf.arena_alloc_mib : 0;
      const arenaUsedMib = (d.server_running && inf.arena_used_mib > 0) ? inf.arena_used_mib : 0;
      const arenaPinMib = (d.server_running && inf.arena_pinned_mib > 0) ? inf.arena_pinned_mib : 0;
      const engineRamMib = (d.server_running && hw.engine_ram_mib > 0) ? hw.engine_ram_mib : 0;
      const arenaLblEl = $('m-arena-lbl');
      let arenaPct = 0;
      if (arenaMib > 0) {
        if (arenaLblEl) arenaLblEl.textContent = 'Allocated Arena';
        arenaPct = hw.ram_total_mib > 0 ? Math.min(100, (arenaMib / hw.ram_total_mib) * 100) : 0;
        let txt = (arenaMib / 1024).toFixed(1) + ' GiB';
        const parts = [];
        if (hw.ram_total_mib > 0) parts.push(arenaPct.toFixed(0) + '% RAM');
        if (arenaUsedMib > 0) parts.push((arenaUsedMib / 1024).toFixed(1) + ' GiB used');
        if (arenaPinMib > 0 && arenaPinMib < arenaMib) parts.push((arenaPinMib / 1024).toFixed(1) + ' GiB pinned');
        if (inf.arena_slots > 0) parts.push(inf.arena_slots + ' slots');
        if (parts.length) txt += ' (' + parts.join(' · ') + ')';
        $('m-arena-val').textContent = txt;
      } else if (!d.server_running) {
        if (arenaLblEl) arenaLblEl.textContent = 'Allocated Arena';
        $('m-arena-val').textContent = '0 GiB (Stopped)';
      } else {
        if (arenaLblEl) arenaLblEl.textContent = 'Engine RAM (No Arena Cap)';
        arenaPct = (engineRamMib > 0 && hw.ram_total_mib > 0) ? Math.min(100, (engineRamMib / hw.ram_total_mib) * 100) : 0;
        $('m-arena-val').textContent = engineRamMib > 0
          ? (engineRamMib / 1024).toFixed(1) + ' GiB' + (hw.ram_total_mib > 0 ? ' (' + arenaPct.toFixed(0) + '% RAM)' : '')
          : 'No Arena Cap';
      }
      $('m-arena-bar').style.width = arenaPct + '%';

      // Disk Read / Write + High-Write SSD Wear Alert
      const hasDisk = !!hw.has_disk;
      const diskRdBps = hasDisk ? (hw.disk_read_bps || 0) : null;
      const diskWrBps = hasDisk ? (hw.disk_write_bps || 0) : null;
      const hotWrBps  = hasDisk ? (hw.disk_hot_write_bps || 0) : 0;
      const hotWrDev  = (hw.disk_hot_write_dev || '');
      const effWrBps  = hasDisk ? Math.max(diskWrBps || 0, hotWrBps) : null;
      const wrHigh    = hasDisk && effWrBps >= DISK_WRITE_HIGH_BPS;
      const wrWarm    = hasDisk && !wrHigh && effWrBps >= DISK_WRITE_WARN_BPS;

      if (hasDisk) {
        peakDiskReadMbs  = Math.max(peakDiskReadMbs,  (diskRdBps || 0) / 1e6);
        peakDiskWriteMbs = Math.max(peakDiskWriteMbs, (effWrBps  || 0) / 1e6);
      }
      $('m-disk-r-val').textContent = hasDisk ? fmtMbs(diskRdBps) : '—';
      $('m-disk-r-bar').style.width = hasDisk ? Math.min(100, ((diskRdBps || 0) / 1e6) / peakDiskReadMbs * 100) + '%' : '0%';

      const wrValEl = $('m-disk-w-val');
      wrValEl.textContent = hasDisk ? fmtMbs(effWrBps) : '—';
      wrValEl.className = wrHigh ? 'hot' : (wrWarm ? 'warm' : '');
      const wrBarWrap = $('bar-disk-w');
      wrBarWrap.className = 'bar disk-w' + (wrHigh ? ' hot' : (wrWarm ? ' warm' : ''));
      $('m-disk-w-bar').style.width = hasDisk ? Math.min(100, ((effWrBps || 0) / 1e6) / peakDiskWriteMbs * 100) + '%' : '0%';

      const wearBadge = $('disk-wear-badge');
      if (wearBadge) {
        if (wrHigh) {
          wearBadge.hidden = false;
          wearBadge.textContent = '⚠ High write · Drive wear' + (hotWrDev ? ' (' + hotWrDev + ')' : '');
          wearBadge.title = 'High disk writes (≥ 50 MB/s) may indicate swap/pagefile thrashing and SSD wear';
        } else {
          wearBadge.hidden = true;
        }
      }

      const hist = hw.history || {};
      renderSpark('sp-cpu', hist.cpu, '--aqua');
      renderSpark('sp-ram', hist.ram, '--pre');
      renderSpark('sp-arena', hist.arena, '--dec');
      renderSparkScaled('sp-disk-r', hist.disk_r, 100, '--aqua');
      renderSparkScaled('sp-disk-w', hist.disk_w, 100, wrHigh ? '--hot' : (wrWarm ? '--warm' : '--dec'));

      const allGpus = hw.gpus || [];
      const discrete = allGpus.filter(g => g.is_discrete);
      const gpus = discrete.length > 0 ? discrete : allGpus.filter(g => g.is_amd);
      const gm = $('gpu-meters');
      gm.innerHTML = gpus.map((g, idx) => {
        const vu = (g.vram_used_mib / 1024).toFixed(1), vt = (g.vram_total_mib / 1024).toFixed(1);
        const vp = Math.min(100, g.vram_pct || 0), gp = Math.min(100, g.gpu_util_pct || 0);
        return '<div class="meter-row">' +
          '<div class="meter-head"><span>GPU ' + idx + ' · ' + esc(g.name) + ' VRAM</span><b>' + vu + ' / ' + vt + ' GiB (' + vp.toFixed(0) + '%)</b></div>' +
          '<div class="bar-wrap"><div class="bar vram"><span style="width:' + vp + '%"></span></div>' +
          (idx === 0 ? '<svg class="spark" id="sp-vram" viewBox="0 0 84 20"></svg>' : '') + '</div></div>' +
          '<div class="meter-row">' +
          '<div class="meter-head"><span>GPU ' + idx + ' Compute</span><b>' + gp.toFixed(0) + '%</b></div>' +
          '<div class="bar-wrap"><div class="bar gpu"><span style="width:' + gp + '%"></span></div>' +
          (idx === 0 ? '<svg class="spark" id="sp-gpu" viewBox="0 0 84 20"></svg>' : '') + '</div></div>';
      }).join('');
      renderSpark('sp-vram', hist.vram, '--dec');
      renderSpark('sp-gpu', hist.gpu, '--pre');

      const activeReqs = d.server_running ? (d.active_requests || []) : [];
      const reqs = d.recent_requests || [];
      if (activeReqs.length > 0 && reqs.length > 0) {
        $('req-count').textContent = activeReqs.length + ' active · ' + reqs.length + ' recent';
      } else if (activeReqs.length > 0) {
        $('req-count').textContent = activeReqs.length + ' active';
      } else {
        $('req-count').textContent = reqs.length + ' request' + (reqs.length === 1 ? '' : 's');
      }
      if (activeReqs.length === 0 && reqs.length === 0) {
        $('req-tbody').innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--mute);padding:20px">No requests yet.</td></tr>';
      } else {
        const liveRows = activeReqs.map(r => {
          const isPre = (r.phase !== 'decode');
          const phaseTag = '<span class="tag ' + (isPre ? 'pre' : 'dec') + '" title="In-progress request">' +
            '<span class="live-dot" aria-hidden="true"></span>' + (isPre ? 'Prefill' : 'Decode') + '</span>';
          const vt = visionTag(r.has_vision, r.vision_images);
          const timeCell = '<span class="req-time-cell">' + esc(r.timestamp || '—') + phaseTag + vt + '</span>';
          let promptCell = '<span class="req-mute">…</span>';
          if (isPre) {
            if (r.prompt_total > 0) {
              promptCell = (r.prompt_tokens > 0 ? r.prompt_tokens : 0) + ' / ' + r.prompt_total;
            } else if (r.prompt_tokens > 0) {
              const pct = r.prompt_progress > 0 ? ' (' + Math.round(r.prompt_progress * 100) + '%)' : '';
              promptCell = r.prompt_tokens + pct;
            }
          } else {
            const ptok = r.prompt_tokens > 0 ? r.prompt_tokens : r.prompt_total;
            promptCell = ptok > 0 ? String(ptok) : '<span class="req-mute">—</span>';
          }
          const ppCell = r.pp_tps > 0
            ? r.pp_tps.toFixed(1) + (r.pp_tps_est ? ' <span class="req-mute">est.</span>' : '')
            : '<span class="req-mute">' + (isPre ? '…' : '—') + '</span>';
          const genCell = isPre
            ? '<span class="req-mute">0</span>'
            : (r.gen_tokens > 0 ? String(r.gen_tokens) : '<span class="req-mute">…</span>');
          const tgCell = isPre
            ? '<span class="req-mute">—</span>'
            : (r.tg_tps > 0 ? '<span style="color:var(--dec-hi);font-weight:700">' + r.tg_tps.toFixed(1) + '</span>' : '<span class="req-mute">…</span>');
          const elapsedS = (typeof r.elapsed_ms === 'number' && r.elapsed_ms >= 0) ? (r.elapsed_ms / 1000).toFixed(1) + 's' : '…';
          return '<tr class="req-live ' + (isPre ? 'prefill' : 'decode') + '"><td>' + timeCell + '</td><td>' + promptCell + '</td><td>' + ppCell + '</td>' +
            '<td>' + genCell + '</td><td>' + tgCell + '</td><td><span class="req-mute">—</span></td><td>' + elapsedS + '</td></tr>';
        });
        const doneRows = reqs.map(r => {
          const vt = visionTag(r.has_vision, r.vision_images);
          const timeCell = vt ? '<span class="req-time-cell">' + esc(r.timestamp) + vt + '</span>' : esc(r.timestamp);
          return '<tr><td>' + timeCell + '</td><td>' + r.prompt_tokens + '</td><td>' + r.pp_tps.toFixed(1) + '</td>' +
            '<td>' + r.gen_tokens + '</td><td style="color:var(--dec-hi);font-weight:700">' + r.tg_tps.toFixed(1) + '</td>' +
            '<td>' + (r.has_draft ? r.draft_acc_pct.toFixed(0) + '% (' + r.draft_mean_len.toFixed(1) + ')' : '—') + '</td>' +
            '<td>' + (r.total_ms / 1000).toFixed(1) + 's</td></tr>';
        });
        $('req-tbody').innerHTML = liveRows.concat(doneRows).join('');
      }
    } catch (_) {}
  }

  /* ---- Incremental Server Log Polling ---- */
  async function pollLogs() {
    try {
      const r = await api('/api/logs?since=' + lastLogSeq);
      if (r.lines && r.lines.length > 0) {
        const pre = $('log-pre');
        const chunk = r.lines.map(l => l.text).join('\n') + '\n';
        pre.textContent += chunk;
        if (pre.textContent.length > 260000) pre.textContent = pre.textContent.slice(-200000);
        lastLogSeq = r.last_seq;
        totalLogLines = r.total_kept;
        $('log-count').textContent = totalLogLines + ' lines';
        $('log-preview').textContent = r.lines[r.lines.length - 1].text;
        if ($('chk-autoscroll').checked) pre.scrollTop = pre.scrollHeight;
      }
    } catch (_) {}
  }

  /* ---- Updates & ROCm Download Status Polling ---- */
  async function pollUpdateStatus() {
    try {
      UPDATE = await api('/api/update');
      const info = UPDATE.info || {};
      const st = UPDATE.state || {};
      const rst = UPDATE.rocm_state || {};

      const avail = !!(info.checked && info.update_available);
      $('update-dot').hidden = !avail;
      const uBanner = $('banner-update');
      if (avail && !bannerDismissed) {
        uBanner.hidden = false;
        $('banner-update-text').textContent = 'New ' + info.channel + ' build available: ' +
          (info.current_short_commit || '?') + ' → ' + (info.remote_short_commit || '?') +
          (info.asset_size ? ' (' + fmtBytes(info.asset_size) + ')' : '');
      } else if (st.phase === 'downloading' || st.phase === 'verifying' || st.phase === 'applying' || st.phase === 'restarting') {
        uBanner.hidden = false;
        $('banner-update-text').textContent = st.message || st.phase;
      } else {
        uBanner.hidden = true;
      }

      const activeUpd = (st.phase === 'downloading' || st.phase === 'verifying' || st.phase === 'applying');
      $('banner-update-prog-wrap').hidden = !activeUpd;
      $('upd-prog-wrap').hidden = !activeUpd;
      if (activeUpd && st.total_bytes > 0) {
        const pct = Math.min(100, (st.downloaded_bytes / st.total_bytes) * 100);
        $('banner-update-prog').style.width = pct + '%';
        $('upd-prog').style.width = pct + '%';
      }

      $('upd-cur-info').textContent = (info.current_short_commit || 'unknown') + ' · built ' + (info.current_date || 'unknown');
      $('btn-upd-apply').disabled = !avail || activeUpd;
      $('btn-upd-rollback').disabled = !info.can_rollback;
      if (info.error) {
        $('upd-status-box').textContent = info.error;
      } else if (activeUpd || st.phase === 'restarting') {
        $('upd-status-box').textContent = st.message + (st.speed_bps > 0 ? ' (' + fmtBytes(st.speed_bps) + '/s)' : '');
      } else if (avail) {
        $('upd-status-box').textContent = 'Update ready: ' + info.remote_short_commit + ' (' + info.remote_built_at + '). ' + (info.notes || '');
      } else if (info.checked) {
        $('upd-status-box').textContent = 'Up to date with ' + info.channel + ' (' + info.current_short_commit + ').';
      } else {
        $('upd-status-box').textContent = 'Click "Check Now" to check GitHub Releases.';
      }

      const rocmActive = (rst.phase === 'downloading' || rst.phase === 'applying');
      $('banner-rocm-prog-wrap').hidden = !rocmActive;
      $('rocm-dl-prog-wrap').hidden = !rocmActive && rst.phase !== 'done' && rst.phase !== 'error';
      if (rst.message) {
        $('rocm-dl-msg').textContent = rst.message + (rst.speed_bps > 0 ? ' (' + fmtBytes(rst.speed_bps) + '/s)' : '');
      }
      if (rocmActive && rst.total_bytes > 0) {
        const pct = Math.min(100, (rst.downloaded_bytes / rst.total_bytes) * 100);
        $('banner-rocm-prog').style.width = pct + '%';
        $('rocm-dl-prog').style.width = pct + '%';
      }
      if (rst.phase === 'done' && STATE && !STATE.rocm.available) {
        STATE = await api('/api/state');
        renderState();
      }
    } catch (_) {}
  }

  /* ---- Settings Modal ---- */
  function renderSettingsModal() {
    if (!SETTINGS) return;
    renderThemeWidgets(SETTINGS.theme || 'classic');
    const list = $('scan-dirs-list');
    const dirs = SETTINGS.scan_dirs || [];
    list.innerHTML = dirs.length === 0
      ? '<div style="color:var(--mute);font-size:12px">No scan folders configured.</div>'
      : dirs.map((d, i) =>
          '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 9px;background:var(--panel);border-radius:8px;border:1px solid var(--line-soft)">' +
            '<span class="mono" style="font-size:12px;overflow:hidden;text-overflow:ellipsis">' + esc(d) + '</span>' +
            '<button type="button" class="sm danger" data-rm-scan="' + i + '">Remove</button>' +
          '</div>'
        ).join('');
    $('set-upd-channel').value = SETTINGS.update_channel || 'main';
    $('set-upd-repo').value = SETTINGS.update_repo || 'chaples55/valinor-llm';
    $('set-upd-auto').checked = !!SETTINGS.auto_check_updates;
    $('set-rocm-dir').value = SETTINGS.rocm_dir || '';
    $('rocm-status-detail').innerHTML = SETTINGS.rocm_available
      ? '<span class="tag dec">Detected</span> <span class="mono">' + esc(SETTINGS.rocm_detected_dir) + '</span>'
      : '<span class="tag" style="color:var(--danger-ink)">Missing</span> Select a ROCm folder or auto-download TheRock 10.2.';
    $('set-hot-reload').checked = !!SETTINGS.enable_hot_reload;
    $('wrap-memd').hidden = (STATE && STATE.platform !== 'linux');
    $('set-use-memd').checked = !!SETTINGS.use_memd;
    $('set-memd-sock').value = SETTINGS.memd_socket || '/run/valinor-memd.sock';
    $('settings-foot-info').textContent = 'Config: ' + (SETTINGS.config_dir || '');
  }

  /* ---- API Keys Manager Modal ---- */
  function renderApiKeysModal() {
    const ak = API_KEYS || { require_auth:false, auth_active:false, active_count:0, total_count:0, keys:[] };
    $('ak-require-auth').checked = !!ak.require_auth;

    const stTag = $('ak-status-tag');
    if (ak.auth_active) {
      stTag.className = 'tag dec';
      stTag.textContent = 'Auth Active · ' + ak.active_count + (ak.active_count === 1 ? ' key' : ' keys');
    } else if (ak.require_auth && ak.active_count === 0) {
      stTag.className = 'tag changed';
      stTag.textContent = 'No active keys (open access)';
    } else {
      stTag.className = 'tag';
      stTag.textContent = 'Open Access (Auth Off)';
    }

    const liveSync = !!(STATE && STATE.server_running);
    const liveTag = $('ak-restart-tag');
    if (liveTag) {
      liveTag.hidden = !liveSync;
      liveTag.textContent = '⚡ Live Sync';
      liveTag.title = 'Changes to API keys take effect immediately without restarting the server';
    }

    const keys = ak.keys || [];
    $('ak-count-tag').textContent = keys.length + (keys.length === 1 ? ' key' : ' keys');
    const showFull = $('ak-show-keys').checked;
    const tbody = $('ak-tbody');

    if (keys.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="ak-empty">No API keys yet. Add a named key above to protect your server.</td></tr>';
      return;
    }

    tbody.innerHTML = keys.map(k => {
      const isEditing = editingKeyId === k.id;
      const nameCell = isEditing
        ? '<div class="ak-rename-wrap">' +
            '<input type="text" class="ak-rename-input" data-ak-rename-input="' + esc(k.id) + '" maxlength="120" value="' + esc(k.name) + '" aria-label="Friendly name">' +
            '<button type="button" class="sm primary" data-ak-rename-save="' + esc(k.id) + '">Save</button>' +
            '<button type="button" class="sm" data-ak-rename-cancel="1">Cancel</button>' +
          '</div>'
        : '<span class="ak-name-cell" title="' + esc(k.name) + '">' + esc(k.name) + '</span>';

      const keyDisp = showFull ? k.key : k.masked_key;
      const statusHtml = k.enabled
        ? '<span class="tag dec">Active</span>'
        : '<span class="tag">Disabled</span>';

      return '<tr class="' + (k.enabled ? '' : 'ak-disabled') + '">' +
        '<td>' + nameCell + '</td>' +
        '<td><button type="button" class="ak-key-btn" data-ak-copy="' + esc(k.id) + '" title="Click to copy full API key">' + esc(keyDisp) + '</button></td>' +
        '<td>' + statusHtml + '</td>' +
        '<td style="color:var(--mute);font-size:11.5px">' + esc(k.created_at || '—') + '</td>' +
        '<td><div class="ak-actions">' +
          '<button type="button" class="sm" data-ak-copy="' + esc(k.id) + '">Copy</button>' +
          '<button type="button" class="sm" data-ak-rename="' + esc(k.id) + '"' + (isEditing ? ' disabled' : '') + '>Rename</button>' +
          '<button type="button" class="sm" data-ak-toggle="' + esc(k.id) + '">' + (k.enabled ? 'Disable' : 'Enable') + '</button>' +
          '<button type="button" class="sm danger" data-ak-delete="' + esc(k.id) + '">Delete</button>' +
        '</div></td>' +
      '</tr>';
    }).join('');

    if (editingKeyId) {
      const inp = tbody.querySelector('.ak-rename-input');
      if (inp) { inp.focus(); inp.select(); }
    }
  }

  async function refreshGeneratedApiKey() {
    try {
      const r = await api('/api/api-keys/generate', 'POST');
      if (r.ok && r.key) $('ak-new-key').value = r.key;
    } catch (_) {}
  }

  async function copyApiKeyById(id) {
    const r = await api('/api/api-keys/copy', 'POST', { id });
    if (!r.ok) {
      showToast(r.error || 'Failed to copy API key', true);
      return;
    }
    if (navigator.clipboard && r.key) {
      navigator.clipboard.writeText(r.key).catch(() => {});
    }
    showToast('Copied API key for "' + r.name + '"');
  }

  function initDialogLightDismissFallback() {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', e => { pressedOutside = outside(e, dialog); });
      dialog.addEventListener('pointerup', e => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
    }
  }

  /* ---- Wire All Event Listeners ---- */
  function bindEvents() {
    $('btn-start-stop').addEventListener('click', async () => {
      if (serverTransition) return;
      const rocmOk = !!(STATE && STATE.rocm && STATE.rocm.available);
      if (STATE && STATE.server_running) {
        serverTransition = 'stopping';
        updateStartStopButton(true, rocmOk);
        $('status-pill').className = 'pill Loading';
        $('status-text').textContent = 'Stopping…';
        $('btn-open-webui').disabled = true;
        try {
          const r = await api('/api/server/stop', 'POST');
          if (!r.ok) showToast(r.error || 'Stop failed', true);
        } catch (_) {
          showToast('Stop request failed', true);
        } finally {
          serverTransition = '';
        }
      } else {
        serverTransition = 'starting';
        updateStartStopButton(false, rocmOk);
        try {
          const r = await api('/api/server/start', 'POST');
          if (!r.ok) showToast(r.error || 'Start failed', true);
        } catch (_) {
          showToast('Start request failed', true);
        } finally {
          serverTransition = '';
        }
      }
      try {
        STATE = await api('/api/state');
        renderState();
      } catch (_) {}
    });

    $('btn-hot-reload').addEventListener('click', async () => {
      $('btn-hot-reload').disabled = true;
      const r = await api('/api/server/hot-reload', 'POST', { clear_kv: false, clear_prompt_cache: false });
      $('btn-hot-reload').disabled = false;
      if (r.ok) showToast('⚡ Hot reloaded live in ' + (r.elapsed_ms || 0).toFixed(1) + ' ms!');
      else showToast(r.error || 'Hot reload failed', true);
      STATE = await api('/api/state');
      renderState();
    });

    $('btn-apply-restart').addEventListener('click', async () => {
      showToast('Restarting llama-server with updated settings…');
      const r = await api('/api/server/restart', 'POST');
      if (!r.ok) showToast(r.error || 'Restart failed', true);
      STATE = await api('/api/state');
      renderState();
    });

    $('btn-open-webui').addEventListener('click', async () => {
      const c = STATE.config;
      const h = (c.host === '0.0.0.0' || c.host === '::') ? '127.0.0.1' : (c.host || '127.0.0.1');
      const url = STATE.listening_url || ('http://' + h + ':' + c.port + '/');
      await api('/api/open-url', 'POST', { url });
    });

    // API Keys Tab inside Settings Modal + Delete Confirmation <dialog>
    const delDialog = $('modal-confirm-delete-key');

    $('ak-require-auth').addEventListener('change', async e => {
      const r = await api('/api/api-keys/settings', 'POST', { require_auth: e.target.checked });
      if (r.api_keys) API_KEYS = r.api_keys;
      if (r.state) { STATE = r.state; renderState(); }
      renderApiKeysModal();
      const suffix = (STATE && STATE.server_running) ? ' — applied live' : '';
      showToast((e.target.checked ? 'API key auth enabled' : 'API key auth disabled') + suffix, !r.ok);
    });

    $('ak-show-keys').addEventListener('change', () => renderApiKeysModal());
    $('ak-btn-generate').addEventListener('click', async () => {
      await refreshGeneratedApiKey();
      showToast('Generated a new random API key');
    });

    $('ak-add-form').addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('ak-new-name').value.trim();
      const key  = $('ak-new-key').value.trim();
      const r = await api('/api/api-keys/add', 'POST', { name, key });
      if (!r.ok) {
        showToast(r.error || 'Could not add API key', true);
        if (!name) $('ak-new-name').focus();
        else $('ak-new-key').focus();
        return;
      }
      API_KEYS = r.api_keys;
      if (r.state) { STATE = r.state; renderState(); }
      renderApiKeysModal();
      if (r.entry && r.entry.id) {
        await copyApiKeyById(r.entry.id);
      }
      $('ak-new-name').value = '';
      await refreshGeneratedApiKey();
      $('ak-new-name').focus();
      const suffix = (STATE && STATE.server_running) ? ' (active immediately)' : '';
      showToast('Added "' + name + '" & copied key to clipboard' + suffix);
    });

    const saveInlineRename = async (id, inputEl) => {
      const nextName = inputEl.value.trim();
      const r = await api('/api/api-keys/update', 'POST', { id, name: nextName });
      if (!r.ok) {
        showToast(r.error || 'Rename failed', true);
        inputEl.focus();
        return;
      }
      editingKeyId = null;
      API_KEYS = r.api_keys;
      if (r.state) { STATE = r.state; renderState(); }
      renderApiKeysModal();
      showToast('Renamed API key to "' + nextName + '"');
    };

    $('ak-tbody').addEventListener('click', async e => {
      const copyBtn = e.target.closest('[data-ak-copy]');
      if (copyBtn) { await copyApiKeyById(copyBtn.dataset.akCopy); return; }

      const renBtn = e.target.closest('[data-ak-rename]');
      if (renBtn) {
        editingKeyId = renBtn.dataset.akRename;
        renderApiKeysModal();
        return;
      }

      const saveBtn = e.target.closest('[data-ak-rename-save]');
      if (saveBtn) {
        const id = saveBtn.dataset.akRenameSave;
        const inp = $('ak-tbody').querySelector('[data-ak-rename-input="' + CSS.escape(id) + '"]');
        if (inp) await saveInlineRename(id, inp);
        return;
      }

      if (e.target.closest('[data-ak-rename-cancel]')) {
        editingKeyId = null;
        renderApiKeysModal();
        return;
      }

      const togBtn = e.target.closest('[data-ak-toggle]');
      if (togBtn) {
        const id = togBtn.dataset.akToggle;
        const cur = (API_KEYS.keys || []).find(x => x.id === id);
        if (!cur) return;
        const r = await api('/api/api-keys/update', 'POST', { id, enabled: !cur.enabled });
        if (!r.ok) { showToast(r.error || 'Update failed', true); return; }
        API_KEYS = r.api_keys;
        if (r.state) { STATE = r.state; renderState(); }
        renderApiKeysModal();
        const suffix = (STATE && STATE.server_running) ? ' — applied live' : '';
        showToast((cur.enabled ? 'Disabled' : 'Enabled') + ' key for "' + cur.name + '"' + suffix);
        return;
      }

      const delBtn = e.target.closest('[data-ak-delete]');
      if (delBtn) {
        const id = delBtn.dataset.akDelete;
        const cur = (API_KEYS.keys || []).find(x => x.id === id);
        if (!cur) return;
        pendingDeleteKey = cur;
        $('confirm-del-key-msg').textContent =
          'Delete API key for "' + cur.name + '"? Clients using this key will immediately lose access.';
        delDialog.showModal();
      }
    });

    $('ak-tbody').addEventListener('keydown', async e => {
      const inp = e.target.closest('.ak-rename-input');
      if (!inp) return;
      if (e.key === 'Enter') {
        e.preventDefault();
        await saveInlineRename(inp.dataset.akRenameInput, inp);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        editingKeyId = null;
        renderApiKeysModal();
      }
    });

    delDialog.addEventListener('close', async () => {
      const choice = delDialog.returnValue;
      delDialog.returnValue = '';
      const target = pendingDeleteKey;
      pendingDeleteKey = null;
      if (choice !== 'delete' || !target) return;
      const r = await api('/api/api-keys/delete', 'POST', { id: target.id });
      if (!r.ok) { showToast(r.error || 'Delete failed', true); return; }
      if (editingKeyId === target.id) editingKeyId = null;
      API_KEYS = r.api_keys;
      if (r.state) { STATE = r.state; renderState(); }
      renderApiKeysModal();
      const suffix = (STATE && STATE.server_running) ? ' — revoked immediately' : '';
      showToast('Deleted key for "' + target.name + '"' + suffix);
    });

    // Profiles
    $('prof-select').addEventListener('change', async () => {
      const name = $('prof-select').value;
      if (!name) return;
      const r = await api('/api/profiles/load', 'POST', { name });
      if (r.models) MODELS = r.models;
      if (r.ok && r.state) { STATE = r.state; renderState(); showToast('Loaded profile: ' + name); }
    });
    $('btn-prof-save').addEventListener('click', async () => {
      const name = $('prof-name').value.trim() || $('prof-select').value;
      if (!name) { showToast('Enter a profile name first.', true); return; }
      const r = await api('/api/profiles/save', 'POST', { name });
      if (r.ok) { STATE = await api('/api/state'); renderState(); showToast('Saved profile: ' + name); }
      else showToast(r.error || 'Save failed', true);
    });
    $('btn-prof-del').addEventListener('click', async () => {
      const name = STATE.active_profile || $('prof-select').value;
      if (!name) return;
      const r = await api('/api/profiles/delete', 'POST', { name });
      if (r.ok) { STATE = await api('/api/state'); renderState(); showToast('Deleted profile: ' + name); }
    });
    $('btn-reset-safe').addEventListener('click', async () => {
      const r = await api('/api/reset-defaults', 'POST');
      if (r.state) { STATE = r.state; renderState(); showToast('Reset to hardware-safe Autopilot defaults'); }
    });

    // Local File Dropdowns, Browse, Clear, Rescan
    $('sel-model').addEventListener('change',  e => patchConfig({ model_path: e.target.value }));
    $('sel-draft').addEventListener('change',  e => patchConfig({ draft_path: e.target.value }));
    $('sel-vocab').addEventListener('change',  e => patchConfig({ vocab_path: e.target.value }));
    $('sel-mmproj').addEventListener('change', e => patchConfig({ mmproj_path: e.target.value }));
    $('btn-rescan').addEventListener('click', async () => {
      const r = await api('/api/models/rescan', 'POST');
      if (r.models) { MODELS = r.models; renderLocalModels(); showToast('Rescanned local model folders'); }
    });

    document.querySelectorAll('[data-browse]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const field = btn.dataset.browse;
        const filter = btn.dataset.filter || 'gguf';
        const r = await api('/api/dialog/file', 'POST', { title: 'Select ' + field, filter });
        if (r.ok && r.path) {
          patchConfig({ [field]: r.path });
          MODELS = await api('/api/models');
          renderLocalModels();
        } else if (!r.has_gui) {
          showToast('No local GUI display for file dialog — add scan folders in Settings.', true);
        }
      });
    });
    document.querySelectorAll('[data-clear]').forEach(btn => {
      btn.addEventListener('click', () => patchConfig({ [btn.dataset.clear]: '' }));
    });

    // Core Config inputs
    $('cfg-autopilot').addEventListener('change', e => patchConfig({ autopilot: e.target.checked }, { overwrite_safe: e.target.checked }));
    $('cfg-ple-ram').addEventListener('change',   e => patchConfig({ ple_ram: Number(e.target.value) }));
    $('cfg-ctx').addEventListener('change',       e => patchConfig({ n_ctx: Number(e.target.value) }));
    $('cfg-cache-ram').addEventListener('change', e => patchConfig({ cache_ram: Number(e.target.value) }));
    $('cfg-kv-preset').addEventListener('change', e => patchConfig({ kv_preset: e.target.value }));
    $('cfg-topology').addEventListener('change',  e => patchConfig({ topology: Number(e.target.value) }));
    $('cfg-draft-nmax').addEventListener('change',e => patchConfig({ draft_nmax: e.target.value }));
    $('cfg-host').addEventListener('change',      e => patchConfig({ host: e.target.value.trim() }, { recompute: false }));
    $('cfg-port').addEventListener('change',      e => patchConfig({ port: Number(e.target.value) || 18480 }, { recompute: false }));

    // Thinking & Reasoning inputs
    $('cfg-reasoning').addEventListener('change',          e => patchConfig({ reasoning: e.target.value }, { recompute: false }));
    $('cfg-reasoning-effort').addEventListener('change',   e => patchConfig({ reasoning_effort: e.target.value }, { recompute: false }));
    $('cfg-reasoning-budget').addEventListener('change',   e => patchConfig({ reasoning_budget: Number(e.target.value) }, { recompute: false }));
    $('cfg-reasoning-preserve').addEventListener('change', e => patchConfig({ reasoning_preserve: e.target.value }, { recompute: false }));

    // Advanced Model Configuration Modal & Tabs
    $('btn-open-advanced').addEventListener('click', () => {
      refreshCliPreview();
      $('modal-advanced').classList.add('open');
    });
    $('adv-tabs').addEventListener('click', e => {
      const btn = e.target.closest('[data-atab]');
      if (!btn) return;
      $('adv-tabs').querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.atab-pane').forEach(p => p.hidden = p.id !== 'atab-' + btn.dataset.atab);
      if (btn.dataset.atab === 'cli') refreshCliPreview();
    });

    $('cfg-batch').addEventListener('change',          e => patchConfig({ n_batch: Number(e.target.value) }));
    $('cfg-ubatch').addEventListener('change',         e => patchConfig({ n_ubatch: Number(e.target.value) }));
    $('cfg-ngl').addEventListener('change',            e => patchConfig({ n_gpu_layers: Number(e.target.value) }));
    $('cfg-fa').addEventListener('change',             e => patchConfig({ flash_attn: e.target.value }));
    $('cfg-parallel').addEventListener('change',       e => patchConfig({ parallel: Number(e.target.value) }));
    $('cfg-threads').addEventListener('change',        e => patchConfig({ threads: Number(e.target.value) || 0 }, { recompute: false }));
    $('cfg-kv-host-sparse').addEventListener('change', e => patchConfig({ kv_host_sparse: e.target.value }));
    $('cfg-ubatch-fit-nkv').addEventListener('change', e => patchConfig({ ubatch_fit_nkv: e.target.value }));
    $('cfg-spec-evict').addEventListener('change',     e => patchConfig({ spec_prefill_evict: Number(e.target.value) }));
    $('cfg-spec-skip-taps').addEventListener('change', e => patchConfig({ spec_skip_taps: e.target.value }));
    $('cfg-mmproj-lazy').addEventListener('change',    e => patchConfig({ mmproj_lazy_gpu: e.target.value }));
    $('cfg-moe-cache').addEventListener('change',      e => patchConfig({ moe_cache: e.target.value }));
    $('cfg-moe-tail-skip').addEventListener('change',  e => patchConfig({ moe_tail_skip: Number(e.target.value) }));
    $('cfg-cpu-moe').addEventListener('change',        e => patchConfig({ cpu_moe: e.target.value }));
    $('cfg-deadline').addEventListener('change',       e => patchConfig({ decode_deadline_ms: Number(e.target.value) }, { recompute: false }));
    $('cfg-mlock').addEventListener('change',          e => patchConfig({ mlock: e.target.checked }, { recompute: false }));
    $('cfg-no-mmap').addEventListener('change',        e => patchConfig({ no_mmap: e.target.checked }, { recompute: false }));

    const bindSamp = (id, key) => {
      $(id).addEventListener('change', e => patchConfig({ [key]: e.target.value.trim() }, { recompute: false }));
    };
    bindSamp('cfg-samp-temp',              'samp_temp');
    bindSamp('cfg-samp-top-p',             'samp_top_p');
    bindSamp('cfg-samp-top-k',             'samp_top_k');
    bindSamp('cfg-samp-min-p',             'samp_min_p');
    bindSamp('cfg-samp-repeat-penalty',    'samp_repeat_penalty');
    bindSamp('cfg-samp-repeat-last-n',     'samp_repeat_last_n');
    bindSamp('cfg-samp-presence-penalty',  'samp_presence_penalty');
    bindSamp('cfg-samp-frequency-penalty', 'samp_frequency_penalty');
    bindSamp('cfg-samp-dry-multiplier',    'samp_dry_multiplier');
    bindSamp('cfg-samp-xtc-probability',   'samp_xtc_probability');
    bindSamp('cfg-samp-typical-p',         'samp_typical_p');
    bindSamp('cfg-samp-seed',              'samp_seed');
    $('btn-reset-sampling').addEventListener('click', () => {
      patchConfig({
        samp_temp: '', samp_top_p: '', samp_top_k: '', samp_min_p: '',
        samp_repeat_penalty: '', samp_repeat_last_n: '', samp_presence_penalty: '',
        samp_frequency_penalty: '', samp_dry_multiplier: '', samp_xtc_probability: '',
        samp_typical_p: '', samp_seed: ''
      }, { recompute: false });
      showToast('Sampling defaults cleared (using engine defaults)');
    });

    $('cfg-env-graphs').addEventListener('change',     e => patchConfig({ env_disable_graphs: e.target.value }, { recompute: false }));
    $('cfg-env-fusion').addEventListener('change',     e => patchConfig({ env_disable_fusion: e.target.value }, { recompute: false }));
    $('cfg-env-dense-f16').addEventListener('change',  e => patchConfig({ env_dense_f16: e.target.value }, { recompute: false }));
    $('cfg-env-wres').addEventListener('change',       e => patchConfig({ env_wres_fuse: e.target.value }, { recompute: false }));
    $('cfg-env-moe-shadow').addEventListener('change', e => patchConfig({ env_moe_shadow_patch: e.target.value }, { recompute: false }));
    $('cfg-extra-args').addEventListener('change',     e => patchConfig({ extra_args: e.target.value }, { recompute: false }));

    const doCopyCli = async () => {
      const r = await api('/api/copy-cli', 'POST');
      if (navigator.clipboard && r.cli) navigator.clipboard.writeText(r.cli).catch(() => {});
      showToast('Copied CLI command to clipboard');
    };
    $('btn-copy-cli').addEventListener('click', doCopyCli);

    // Independent Collapsible Server Log Card
    $('log-dock-toggle').addEventListener('click', () => {
      const collapsed = $('log-dock').classList.toggle('collapsed');
      api('/api/settings', 'POST', { log_collapsed: collapsed }).catch(() => {});
    });
    $('btn-log-clear').addEventListener('click', async () => {
      await api('/api/logs/clear', 'POST');
      $('log-pre').textContent = '';
      totalLogLines = 0;
      $('log-count').textContent = '0 lines';
      $('log-preview').textContent = 'Log cleared.';
    });
    $('btn-log-copy').addEventListener('click', () => {
      if (navigator.clipboard) navigator.clipboard.writeText($('log-pre').textContent).catch(() => {});
      showToast('Copied server output log');
    });

    // Banners (Updates & ROCm)
    $('btn-banner-dismiss').addEventListener('click', () => { bannerDismissed = true; $('banner-update').hidden = true; });
    $('btn-banner-update').addEventListener('click', async () => {
      const r = await api('/api/update/apply', 'POST');
      if (!r.ok) showToast(r.error || 'Update failed', true);
      else showToast('Downloading and applying update…');
    });
    $('btn-rocm-auto').addEventListener('click', async () => {
      const r = await api('/api/rocm/download', 'POST', {});
      showToast(r.ok ? ('Downloading AMD ROCm 10.2 (' + r.gpu_family + ')…') : (r.error || 'Download failed'), !r.ok);
    });
    $('btn-rocm-browse').addEventListener('click', async () => {
      const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Folder' });
      if (d.ok && d.path) {
        const r = await api('/api/rocm/set', 'POST', { dir: d.path });
        STATE = await api('/api/state'); renderState();
        showToast(r.ok ? 'ROCm runtime loaded!' : (r.rocm_error || 'ROCm not found in selected folder'), !r.ok);
      }
    });
    $('btn-rocm-guide').addEventListener('click', () => {
      const url = (STATE && STATE.platform === 'linux')
        ? 'https://rocm.docs.amd.com/projects/install-on-linux/en/latest/'
        : 'https://rocm.docs.amd.com/projects/install-on-windows/en/latest/';
      api('/api/open-url', 'POST', { url });
    });
    $('btn-rocm-recheck').addEventListener('click', async () => {
      const r = await api('/api/rocm/recheck', 'POST');
      STATE = await api('/api/state'); renderState();
      showToast(r.ok ? 'ROCm runtime detected!' : 'Still not detected', !r.ok);
    });

    // Modal Open / Close + Escape key
    document.querySelectorAll('[data-close-modal]').forEach(btn => {
      btn.addEventListener('click', () => {
        if (btn.dataset.closeModal === 'modal-settings') editingKeyId = null;
        $(btn.dataset.closeModal).classList.remove('open');
      });
    });
    document.querySelectorAll('.modal-backdrop').forEach(bd => {
      bd.addEventListener('click', e => {
        if (e.target === bd) {
          if (bd.id === 'modal-settings') editingKeyId = null;
          bd.classList.remove('open');
        }
      });
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') {
        if ($('modal-confirm-delete-key') && $('modal-confirm-delete-key').open) return;
        if (editingKeyId) {
          editingKeyId = null;
          renderApiKeysModal();
          return;
        }
        document.querySelectorAll('.modal-backdrop.open').forEach(m => m.classList.remove('open'));
      }
    });

    // Settings Modal & Tabs
    $('btn-open-settings').addEventListener('click', async () => {
      editingKeyId = null;
      const [sets, keys] = await Promise.all([api('/api/settings'), api('/api/api-keys')]);
      SETTINGS = sets;
      API_KEYS = keys;
      if (!$('ak-new-key').value.trim()) {
        await refreshGeneratedApiKey();
      }
      renderSettingsModal();
      renderApiKeysModal();
      pollUpdateStatus();
      $('modal-settings').classList.add('open');
    });
    $('settings-tabs').addEventListener('click', async e => {
      const btn = e.target.closest('[data-stab]');
      if (!btn) return;
      editingKeyId = null;
      $('settings-tabs').querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.stab-pane').forEach(p => p.hidden = p.id !== 'stab-' + btn.dataset.stab);
      if (btn.dataset.stab === 'apikeys') {
        API_KEYS = await api('/api/api-keys');
        if (!$('ak-new-key').value.trim()) {
          await refreshGeneratedApiKey();
        }
        renderApiKeysModal();
      }
    });

    // Settings actions
    $('scan-dirs-list').addEventListener('click', async e => {
      const btn = e.target.closest('[data-rm-scan]');
      if (!btn || !SETTINGS) return;
      const dirs = (SETTINGS.scan_dirs || []).filter((_, i) => i !== Number(btn.dataset.rmScan));
      const r = await api('/api/settings', 'POST', { scan_dirs: dirs });
      SETTINGS = r.settings; renderSettingsModal();
      MODELS = await api('/api/models'); renderLocalModels();
    });
    $('btn-browse-scan-dir').addEventListener('click', async () => {
      const d = await api('/api/dialog/folder', 'POST', { title: 'Add Local Model Folder' });
      if (d.ok && d.path) $('new-scan-dir').value = d.path;
    });
    $('btn-add-scan-dir').addEventListener('click', async () => {
      const val = $('new-scan-dir').value.trim();
      if (!val || !SETTINGS) return;
      const dirs = [...(SETTINGS.scan_dirs || []), val];
      const r = await api('/api/settings', 'POST', { scan_dirs: dirs });
      SETTINGS = r.settings; $('new-scan-dir').value = '';
      renderSettingsModal();
      MODELS = await api('/api/models'); renderLocalModels();
      showToast('Added scan folder & rescanned');
    });
    $('btn-settings-rescan').addEventListener('click', async () => {
      const r = await api('/api/models/rescan', 'POST');
      if (r.models) { MODELS = r.models; renderLocalModels(); showToast('Rescanned local GGUFs'); }
    });

    const saveUpdSettings = async () => {
      const r = await api('/api/settings', 'POST', {
        update_channel: $('set-upd-channel').value,
        update_repo: $('set-upd-repo').value.trim(),
        auto_check_updates: $('set-upd-auto').checked
      });
      SETTINGS = r.settings;
    };
    $('set-upd-channel').addEventListener('change', saveUpdSettings);
    $('set-upd-auto').addEventListener('change', saveUpdSettings);
    $('btn-upd-check').addEventListener('click', async () => {
      await saveUpdSettings();
      $('upd-status-box').textContent = 'Checking GitHub Releases…';
      await api('/api/update/check', 'POST');
      await pollUpdateStatus();
    });
    $('btn-upd-apply').addEventListener('click', async () => {
      const r = await api('/api/update/apply', 'POST');
      showToast(r.ok ? 'Downloading update…' : (r.error || 'Update failed'), !r.ok);
    });
    $('btn-upd-rollback').addEventListener('click', async () => {
      const r = await api('/api/update/rollback', 'POST');
      showToast(r.ok ? 'Rolling back & restarting…' : (r.error || 'Rollback failed'), !r.ok);
    });

    $('btn-set-rocm-browse').addEventListener('click', async () => {
      const d = await api('/api/dialog/folder', 'POST', { title: 'Select AMD ROCm Directory' });
      if (d.ok && d.path) $('set-rocm-dir').value = d.path;
    });
    $('btn-set-rocm-save').addEventListener('click', async () => {
      const r = await api('/api/rocm/set', 'POST', { dir: $('set-rocm-dir').value.trim() });
      SETTINGS = await api('/api/settings'); STATE = await api('/api/state');
      renderSettingsModal(); renderState();
      showToast(r.ok ? 'ROCm runtime loaded!' : (r.rocm_error || 'ROCm not found'), !r.ok);
    });
    $('btn-set-rocm-auto').addEventListener('click', async () => {
      const r = await api('/api/rocm/download', 'POST', {});
      showToast(r.ok ? 'Downloading AMD ROCm 10.2…' : (r.error || 'Download failed'), !r.ok);
    });
    $('btn-set-rocm-recheck').addEventListener('click', async () => {
      const r = await api('/api/rocm/recheck', 'POST');
      SETTINGS = await api('/api/settings'); STATE = await api('/api/state');
      renderSettingsModal(); renderState();
      showToast(r.ok ? 'ROCm detected!' : 'Still missing', !r.ok);
    });

    const saveDev = async () => {
      const payload = {
        enable_hot_reload: $('set-hot-reload').checked,
        use_memd: $('set-use-memd').checked,
        memd_socket: $('set-memd-sock').value.trim()
      };
      const r = await api('/api/settings', 'POST', payload);
      SETTINGS = r.settings; STATE = r.state;
      renderState();
      showToast('Saved engine settings');
    };
    $('set-hot-reload').addEventListener('change', saveDev);
    $('set-use-memd').addEventListener('change', saveDev);
    $('btn-save-dev').addEventListener('click', saveDev);
  }

  /* ---- Bootstrap ---- */
  async function boot() {
    $('brand').innerHTML = BRAND_SVG + '<span class="word">Valinor</span><span class="submark">Launcher</span>';
    initCustomSelectButtons();
    initDialogLightDismissFallback();
    initTooltips();
    bindEvents();

    const [st, mods, sets] = await Promise.all([
      api('/api/state'),
      api('/api/models'),
      api('/api/settings')
    ]);
    STATE = st; MODELS = mods; SETTINGS = sets;

    const savedTheme = SETTINGS.theme || (localStorage.getItem('valinor-theme') || 'classic');
    applyTheme(savedTheme, false);
    if (SETTINGS.log_collapsed) $('log-dock').classList.add('collapsed');

    renderState();
    pollTelemetry();
    pollLogs();
    pollUpdateStatus();

    setInterval(pollTelemetry, 1000);
    setInterval(pollLogs, 700);
    setInterval(pollUpdateStatus, 3000);
  }

  boot().catch(err => console.error('Boot failed:', err));
})();
