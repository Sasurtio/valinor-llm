/* Valinor Direct Testing Chat — 100% client-side conversation storage (localStorage). */
{
  renderBrand('brand');

  const CONV_KEY = 'valinor-chat-conversations-v1';
  const PARAMS_KEY = 'valinor-chat-params-v1';

  let convs = [];
  let activeId = null;
  let pendingImages = [];
  let hasVision = false;
  let modelId = 'local-model';
  let modelDisplay = 'local-model';
  let abortCtrl = null;
  let isStreaming = false;
  let stickChat = true;
  let stickThink = true;
  let userToggledThink = false;
  let autoCollapsedThink = false;
  let lastRenderedReasoning = '';
  let lastRenderedContent = '';

  const isNearBottom = (el, px = 40) => !el || (el.scrollHeight - el.scrollTop - el.clientHeight) <= px;

  const defaultParams = () => ({
    system: '',
    temperature: 0.7,
    top_p: 0.95,
    max_tokens: 0,
    thinking: 'default'
  });

  function loadParams() {
    try {
      return Object.assign(defaultParams(), JSON.parse(localStorage.getItem(PARAMS_KEY) || '{}'));
    } catch (_) {
      return defaultParams();
    }
  }
  let params = loadParams();

  function saveParams() {
    try { localStorage.setItem(PARAMS_KEY, JSON.stringify(params)); } catch (_) {}
  }

  function loadConvs() {
    try {
      const raw = JSON.parse(localStorage.getItem(CONV_KEY) || '[]');
      if (Array.isArray(raw)) convs = raw;
    } catch (_) {
      convs = [];
    }
    if (!convs.length) createConv(false);
    activeId = convs[0].id;
  }

  function saveConvs() {
    try {
      localStorage.setItem(CONV_KEY, JSON.stringify(convs));
    } catch (e) {
      // Handle localStorage quota exceeded (e.g. large base64 images) by stripping images from older turns
      $('chat-status').textContent = 'Browser storage nearly full — pruning older image attachments from local history.';
      for (let i = convs.length - 1; i >= 0; i--) {
        for (const m of convs[i].messages) {
          if (m.images && m.images.length) {
            m.images = [];
            try { localStorage.setItem(CONV_KEY, JSON.stringify(convs)); return; } catch (_) {}
          }
        }
      }
    }
  }

  function getActive() {
    return convs.find(c => c.id === activeId) || convs[0];
  }

  function createConv(renderNow = true) {
    const c = {
      id: 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
      title: 'New chat',
      updated: Date.now(),
      system: params.system,
      messages: []
    };
    convs.unshift(c);
    activeId = c.id;
    saveConvs();
    if (renderNow) {
      renderSidebar();
      renderMessages();
      $('sys-prompt').value = c.system || '';
      $('prompt').focus();
    }
    return c;
  }

  /* ---- Safe lightweight Markdown renderer ---- */
  function renderMarkdown(src) {
    const text = String(src || '');
    const blocks = [];
    // Extract fenced code blocks first so inline formatting doesn't touch code
    const replaced = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      const cleanCode = code.replace(/\n$/, '');
      blocks.push(
        '<pre><div class="code-hdr"><span>' + esc(lang || 'code') + '</span>' +
        '<button type="button" class="copy-code" data-code="' + esc(cleanCode) + '">Copy</button></div>' +
        '<code>' + esc(cleanCode) + '</code></pre>'
      );
      return '\x00CODEBLOCK' + idx + '\x00';
    });

    const lines = replaced.split('\n');
    let html = '', inUl = false, inOl = false, para = [];
    const flushPara = () => {
      if (!para.length) return;
      html += '<p>' + formatInline(para.join('<br>')) + '</p>';
      para = [];
    };
    const closeLists = () => {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (inOl) { html += '</ol>'; inOl = false; }
    };

    for (const rawLine of lines) {
      const cb = rawLine.match(/^\x00CODEBLOCK(\d+)\x00$/);
      if (cb) {
        flushPara(); closeLists();
        html += blocks[+cb[1]];
        continue;
      }
      if (!rawLine.trim()) {
        flushPara(); closeLists();
        continue;
      }
      const hmMatch = rawLine.match(/^(#{1,3})\s+(.+)$/);
      if (hmMatch) {
        flushPara(); closeLists();
        const lvl = hmMatch[1].length;
        html += '<h' + lvl + '>' + formatInline(hmMatch[2]) + '</h' + lvl + '>';
        continue;
      }
      const bq = rawLine.match(/^>\s?(.*)$/);
      if (bq) {
        flushPara(); closeLists();
        html += '<blockquote>' + formatInline(bq[1]) + '</blockquote>';
        continue;
      }
      const ul = rawLine.match(/^\s*[-*]\s+(.+)$/);
      if (ul) {
        flushPara();
        if (inOl) { html += '</ol>'; inOl = false; }
        if (!inUl) { html += '<ul>'; inUl = true; }
        html += '<li>' + formatInline(ul[1]) + '</li>';
        continue;
      }
      const ol = rawLine.match(/^\s*\d+\.\s+(.+)$/);
      if (ol) {
        flushPara();
        if (inUl) { html += '</ul>'; inUl = false; }
        if (!inOl) { html += '<ol>'; inOl = true; }
        html += '<li>' + formatInline(ol[1]) + '</li>';
        continue;
      }
      closeLists();
      para.push(rawLine);
    }
    flushPara();
    closeLists();
    // Replace any inline codeblock markers that appeared mid-paragraph
    html = html.replace(/\x00CODEBLOCK(\d+)\x00/g, (_, i) => blocks[+i]);
    return html || '<p></p>';
  }

  function formatInline(raw) {
    let s = esc(raw);
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return s;
  }

  /* Split inline <think>...</think> tags if model puts reasoning inside content */
  function splitThinkTags(content, reasoning) {
    let r = reasoning || '';
    let c = content || '';
    if (!r && c.includes('<think>')) {
      const m = c.match(/^\s*<think>([\s\S]*?)(?:<\/think>|$)([\s\S]*)$/);
      if (m) {
        r = m[1].trimStart();
        c = m[2].replace(/^\s+/, '');
      }
    }
    return { reasoning: r, content: c };
  }

  /* ---- Rendering ---- */
  function renderSidebar() {
    $('conv-list').innerHTML = convs.map(c => {
      const active = c.id === activeId ? ' active' : '';
      const when = new Date(c.updated).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
      return '<div class="conv-item' + active + '" data-id="' + esc(c.id) + '" role="button" tabindex="0">' +
        '<div class="ct"><b>' + esc(c.title || 'New chat') + '</b><small>' + c.messages.length + ' msg · ' + esc(when) + '</small></div>' +
        '<button type="button" class="conv-del" data-del="' + esc(c.id) + '" title="Delete conversation" aria-label="Delete conversation">×</button></div>';
    }).join('');
  }

  function statsHtml(st) {
    if (!st) return '';
    const bits = [];
    if (num(st.ttft_s)) bits.push('TTFT <b>' + secs(st.ttft_s) + '</b>');
    if (num(st.decode_tps)) bits.push('Decode <b>' + f1(st.decode_tps) + ' tok/s</b>');
    if (num(st.prefill_tps)) bits.push('Prefill <b>' + fmt(st.prefill_tps) + ' tok/s</b>');
    if (num(st.gen_n)) bits.push('<b>' + fmt(st.gen_n) + '</b> out');
    if (num(st.cached_n) && st.cached_n > 0) bits.push('<b>' + fmt(st.cached_n) + '</b> cached');
    return bits.join(' · ');
  }

  function renderMessages(forceScroll = true) {
    const c = getActive();
    const el = $('messages');
    const prevTop = el.scrollTop;
    if (!c || !c.messages.length) {
      el.innerHTML =
        '<div class="welcome">' +
        '<h2>Valinor Direct Chat</h2>' +
        '<p>Talk directly to the loaded model via <code>/v1/chat/completions</code> with no agent harness. Conversations stay in your browser\'s <code>localStorage</code> and are never written to the server.</p>' +
        '<div class="chips"><span>Model <b>' + esc(modelDisplay) + '</b></span><span>·</span><span>Live streaming + TTFT &amp; tok/s</span>' +
        (hasVision ? '<span>·</span><span>Vision enabled</span>' : '') + '</div></div>';
      return;
    }

    el.innerHTML = c.messages.map((m, idx) => {
      const isUser = m.role === 'user';
      const imgs = (m.images || []).length
        ? '<div class="msg-imgs">' + m.images.map(u => '<img src="' + esc(u) + '" alt="Attached image">').join('') + '</div>'
        : '';
      let body = '';
      if (isUser) {
        body = imgs + '<p>' + esc(m.content).replace(/\n/g, '<br>') + '</p>';
      } else if (m.streaming) {
        // Stable DOM shell updated in-place during streaming so scroll position & <details> state are never lost
        body =
          '<details class="think" id="stream-think" hidden>' +
            '<summary><span id="stream-think-lbl">Thinking…</span><span class="m">toggle</span></summary>' +
            '<div class="think-body" id="stream-think-body"></div>' +
          '</details>' +
          '<div class="stream-content" id="stream-content"><span class="m">…</span></div>';
      } else {
        const parts = splitThinkTags(m.content, m.reasoning);
        const thinkOpen = m._keepThinkOpen ? ' open' : '';
        if (parts.reasoning) {
          const thinkLabel = 'Reasoning' + (num(m.think_s) ? ' (' + m.think_s.toFixed(1) + ' s)' : '');
          body += '<details class="think"' + thinkOpen + '><summary><span>' + esc(thinkLabel) + '</span><span class="m">toggle</span></summary>' +
                  '<div class="think-body">' + esc(parts.reasoning) + '</div></details>';
        }
        body += parts.content ? renderMarkdown(parts.content) : '<span class="m">(empty response)</span>';
      }
      const isLastAssistant = !isUser && idx === c.messages.length - 1;
      const foot = !isUser
        ? '<div class="msg-foot"><div class="msg-stats"' + (m.streaming ? ' id="stream-stats"' : '') + '>' + statsHtml(m.stats) + '</div>' +
          '<div class="msg-acts">' +
          '<button type="button" data-copy-msg="' + idx + '">Copy</button>' +
          (isLastAssistant && !isStreaming ? '<button type="button" data-regen="1">Regenerate</button>' : '') +
          '</div></div>'
        : '';
      return '<div class="msg ' + (isUser ? 'user' : 'assistant') + '">' +
        '<div class="msg-role">' + (isUser ? 'You' : esc(modelDisplay)) + '</div>' +
        '<div class="bubble">' + body + '</div>' + foot + '</div>';
    }).join('');

    const tb = $('stream-think-body');
    const td = $('stream-think');
    if (tb && td) {
      tb.addEventListener('scroll', () => {
        stickThink = isNearBottom(tb, 36);
      }, { passive: true });
      const sum = td.querySelector('summary');
      if (sum) {
        sum.addEventListener('click', () => { userToggledThink = true; });
      }
    }

    if (forceScroll && stickChat) {
      el.scrollTop = el.scrollHeight;
    } else if (!forceScroll) {
      el.scrollTop = prevTop;
    }
  }

  function updateStreamingBubble(assistantMsg) {
    const td = $('stream-think');
    const lbl = $('stream-think-lbl');
    const tb = $('stream-think-body');
    const ce = $('stream-content');
    const se = $('stream-stats');
    if (!ce) return;

    const parts = splitThinkTags(assistantMsg.content, assistantMsg.reasoning);

    if (parts.reasoning && td && tb && lbl) {
      if (td.hidden) {
        td.hidden = false;
        if (!userToggledThink) {
          td.open = true;
          stickThink = true;
        }
      }
      lbl.textContent = parts.content
        ? 'Reasoning' + (num(assistantMsg.think_s) ? ' (' + assistantMsg.think_s.toFixed(1) + ' s)' : '')
        : 'Thinking…';
      if (parts.reasoning !== lastRenderedReasoning) {
        lastRenderedReasoning = parts.reasoning;
        tb.textContent = parts.reasoning;
        if (stickThink && td.open) {
          tb.scrollTop = tb.scrollHeight;
        }
      }
      if (parts.content && !userToggledThink && !autoCollapsedThink) {
        autoCollapsedThink = true;
        td.open = false;
      }
    }

    if (parts.content !== lastRenderedContent) {
      lastRenderedContent = parts.content;
      ce.innerHTML = parts.content ? renderMarkdown(parts.content) : '<span class="m">…</span>';
    }
    if (se) se.innerHTML = statsHtml(assistantMsg.stats);

    const el = $('messages');
    if (stickChat) {
      el.scrollTop = el.scrollHeight;
    }
  }

  function renderAttachments() {
    $('attach-strip').innerHTML = pendingImages.map((u, i) =>
      '<div class="att-thumb"><img src="' + esc(u) + '" alt="Attachment"><button type="button" data-rm-img="' + i + '" aria-label="Remove">×</button></div>'
    ).join('');
  }

  /* ---- Sending & Streaming ---- */
  function buildApiMessages(conv) {
    const out = [];
    const sys = (conv.system || '').trim();
    if (sys) out.push({ role: 'system', content: sys });
    for (const m of conv.messages) {
      if (m.role === 'user') {
        if (m.images && m.images.length) {
          const parts = [];
          if (m.content) parts.push({ type: 'text', text: m.content });
          for (const url of m.images) parts.push({ type: 'image_url', image_url: { url } });
          out.push({ role: 'user', content: parts });
        } else {
          out.push({ role: 'user', content: m.content });
        }
      } else if (m.role === 'assistant' && !m.streaming) {
        out.push({ role: 'assistant', content: m.content || '' });
      }
    }
    return out;
  }

  async function runCompletion() {
    const conv = getActive();
    if (!conv || isStreaming) return;

    const apiMsgs = buildApiMessages(conv);
    const assistantMsg = { role: 'assistant', content: '', reasoning: '', streaming: true, stats: {} };
    conv.messages.push(assistantMsg);
    conv.updated = Date.now();
    isStreaming = true;
    stickChat = true;
    stickThink = true;
    userToggledThink = false;
    autoCollapsedThink = false;
    lastRenderedReasoning = '';
    lastRenderedContent = '';
    $('btn-send').hidden = true;
    $('btn-stop').hidden = false;
    $('live-readout').textContent = 'Prefilling…';
    renderSidebar();
    renderMessages(true);

    const body = {
      model: modelId,
      messages: apiMsgs,
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number(params.temperature),
      top_p: Number(params.top_p)
    };
    if (Number(params.max_tokens) > 0) body.max_tokens = Math.round(Number(params.max_tokens));
    if (params.thinking === 'on') body.chat_template_kwargs = { enable_thinking: true };
    else if (params.thinking === 'off') body.chat_template_kwargs = { enable_thinking: false };

    abortCtrl = new AbortController();
    const t0 = performance.now();
    let tFirst = null, tThinkStart = null, tThinkEnd = null, chunks = 0;

    try {
      const res = await apiFetch('v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: abortCtrl.signal
      });
      if (!res.ok) {
        let msg = 'HTTP ' + res.status;
        try { const j = await res.json(); msg = j.error?.message || msg; } catch (_) {}
        throw new Error(msg);
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '', lastRender = 0;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') continue;
          let obj;
          try { obj = JSON.parse(payload); } catch (_) { continue; }

          const delta = obj.choices?.[0]?.delta;
          if (delta) {
            const rc = delta.reasoning_content || delta.reasoning || '';
            const ct = delta.content || '';
            if (rc || ct) {
              if (tFirst === null) {
                tFirst = performance.now();
                assistantMsg.stats.ttft_s = (tFirst - t0) / 1000;
              }
              chunks++;
            }
            if (rc) {
              if (tThinkStart === null) tThinkStart = performance.now();
              assistantMsg.reasoning += rc;
            }
            if (ct) {
              if (tThinkStart !== null && tThinkEnd === null) {
                tThinkEnd = performance.now();
                assistantMsg.think_s = (tThinkEnd - tThinkStart) / 1000;
              }
              assistantMsg.content += ct;
            }
          }
          if (obj.timings) {
            const tm = obj.timings;
            if (num(tm.predicted_per_second)) assistantMsg.stats.decode_tps = tm.predicted_per_second;
            if (num(tm.prompt_per_second)) assistantMsg.stats.prefill_tps = tm.prompt_per_second;
            if (num(tm.predicted_n)) assistantMsg.stats.gen_n = tm.predicted_n;
            if (num(tm.cache_n)) assistantMsg.stats.cached_n = tm.cache_n;
            if (num(tm.prompt_ms)) assistantMsg.stats.ttft_s = tm.prompt_ms / 1000;
          }
          if (obj.usage && !num(assistantMsg.stats.gen_n) && num(obj.usage.completion_tokens)) {
            assistantMsg.stats.gen_n = obj.usage.completion_tokens;
          }

          const now = performance.now();
          if (now - lastRender > 50) {
            lastRender = now;
            if (tFirst !== null && !num(assistantMsg.stats.decode_tps)) {
              const dt = (now - tFirst) / 1000;
              if (dt > 0.25) $('live-readout').textContent = 'Streaming · TTFT ' + secs((tFirst - t0) / 1000) + ' · ~' + f1(chunks / dt) + ' tok/s';
            }
            updateStreamingBubble(assistantMsg);
          }
        }
      }
      if (tThinkStart !== null && tThinkEnd === null) {
        assistantMsg.think_s = (performance.now() - tThinkStart) / 1000;
      }
      if (tFirst !== null && !num(assistantMsg.stats.decode_tps) && num(assistantMsg.stats.gen_n)) {
        const dt = (performance.now() - tFirst) / 1000;
        if (dt > 0) assistantMsg.stats.decode_tps = assistantMsg.stats.gen_n / dt;
      }
    } catch (e) {
      if (e.name === 'AbortError') {
        if (!assistantMsg.content && !assistantMsg.reasoning) assistantMsg.content = '*(stopped)*';
      } else {
        assistantMsg.content += (assistantMsg.content ? '\n\n' : '') + '**Error:** ' + e.message;
      }
    } finally {
      const td = $('stream-think');
      const tb = $('stream-think-body');
      const keepOpen = !!(td && !td.hidden && td.open);
      const savedThinkScroll = tb ? tb.scrollTop : 0;
      assistantMsg.streaming = false;
      assistantMsg._keepThinkOpen = keepOpen;
      isStreaming = false;
      abortCtrl = null;
      $('btn-send').hidden = false;
      $('btn-stop').hidden = true;
      $('live-readout').textContent = assistantMsg.stats.decode_tps
        ? 'Last turn: ' + f1(assistantMsg.stats.decode_tps) + ' tok/s · TTFT ' + secs(assistantMsg.stats.ttft_s)
        : '';
      conv.updated = Date.now();
      saveConvs();
      renderSidebar();
      renderMessages(stickChat);
      if (keepOpen) {
        const bodies = $('messages').querySelectorAll('details.think .think-body');
        if (bodies.length) bodies[bodies.length - 1].scrollTop = savedThinkScroll;
      }
      delete assistantMsg._keepThinkOpen;
    }
  }

  function sendPrompt() {
    if (isStreaming) return;
    const text = $('prompt').value.trim();
    if (!text && !pendingImages.length) return;
    const conv = getActive();
    conv.system = $('sys-prompt').value;
    if (!conv.messages.length && text) {
      conv.title = text.length > 42 ? text.slice(0, 42) + '…' : text;
    }
    conv.messages.push({ role: 'user', content: text, images: pendingImages.slice() });
    pendingImages = [];
    $('prompt').value = '';
    $('prompt').style.height = 'auto';
    renderAttachments();
    saveConvs();
    runCompletion();
  }

  /* ---- Image handling ---- */
  function addImageFiles(fileList) {
    if (!hasVision) return;
    for (const f of fileList) {
      if (!f.type.startsWith('image/')) continue;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string' && pendingImages.length < 6) {
          pendingImages.push(reader.result);
          renderAttachments();
        }
      };
      reader.readAsDataURL(f);
    }
  }

  /* ---- Events ---- */
  $('new-chat').addEventListener('click', () => {
    if (isStreaming) return;
    createConv(true);
    $('sidebar').classList.remove('open');
  });
  $('open-sb').addEventListener('click', () => $('sidebar').classList.add('open'));
  $('close-sb').addEventListener('click', () => $('sidebar').classList.remove('open'));
  $('clear-all').addEventListener('click', () => {
    if (isStreaming) return;
    if (!confirm('Delete all local conversations from this browser?')) return;
    convs = [];
    createConv(true);
  });
  $('clear-conv').addEventListener('click', () => {
    if (isStreaming) return;
    const c = getActive();
    c.messages = [];
    c.title = 'New chat';
    c.updated = Date.now();
    saveConvs();
    renderSidebar();
    renderMessages();
  });
  $('export-conv').addEventListener('click', () => {
    const c = getActive();
    const blob = new Blob([JSON.stringify(c, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'valinor-chat-' + c.id + '.json';
    a.click();
    URL.revokeObjectURL(a.href);
  });

  $('conv-list').addEventListener('click', e => {
    const del = e.target.closest('[data-del]');
    if (del) {
      e.stopPropagation();
      if (isStreaming) return;
      const id = del.dataset.del;
      convs = convs.filter(c => c.id !== id);
      if (!convs.length) createConv(false);
      if (activeId === id) activeId = convs[0].id;
      saveConvs();
      $('sys-prompt').value = getActive().system || '';
      renderSidebar();
      renderMessages();
      return;
    }
    const item = e.target.closest('.conv-item');
    if (item && !isStreaming) {
      activeId = item.dataset.id;
      $('sys-prompt').value = getActive().system || '';
      renderSidebar();
      renderMessages();
      $('sidebar').classList.remove('open');
    }
  });

  $('toggle-params').addEventListener('click', () => {
    const open = $('params-drawer').classList.toggle('open');
    $('toggle-params').setAttribute('aria-expanded', String(open));
  });

  ['sys-prompt', 'p-temp', 'p-topp', 'p-max', 'p-think'].forEach(id => {
    $(id).addEventListener('input', () => {
      params.system = $('sys-prompt').value;
      params.temperature = parseFloat($('p-temp').value) || 0;
      params.top_p = parseFloat($('p-topp').value) || 0.95;
      params.max_tokens = parseInt($('p-max').value, 10) || 0;
      params.thinking = $('p-think').value;
      const c = getActive();
      if (c) { c.system = params.system; saveConvs(); }
      saveParams();
    });
  });

  $('btn-send').addEventListener('click', sendPrompt);
  $('btn-stop').addEventListener('click', () => { if (abortCtrl) abortCtrl.abort(); });
  $('prompt').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  $('prompt').addEventListener('input', () => {
    const p = $('prompt');
    p.style.height = 'auto';
    p.style.height = Math.min(180, p.scrollHeight) + 'px';
  });
  $('prompt').addEventListener('paste', e => {
    if (!hasVision || !e.clipboardData) return;
    const files = [...e.clipboardData.files].filter(f => f.type.startsWith('image/'));
    if (files.length) { e.preventDefault(); addImageFiles(files); }
  });

  $('btn-img').addEventListener('click', () => $('img-file').click());
  $('img-file').addEventListener('change', e => { addImageFiles(e.target.files); e.target.value = ''; });
  $('attach-strip').addEventListener('click', e => {
    const rm = e.target.closest('[data-rm-img]');
    if (rm) { pendingImages.splice(+rm.dataset.rmImg, 1); renderAttachments(); }
  });

  $('composer').addEventListener('dragover', e => { if (hasVision) e.preventDefault(); });
  $('composer').addEventListener('drop', e => {
    if (!hasVision) return;
    e.preventDefault();
    if (e.dataTransfer && e.dataTransfer.files.length) addImageFiles(e.dataTransfer.files);
  });

  $('messages').addEventListener('scroll', () => {
    stickChat = isNearBottom($('messages'), 44);
  }, { passive: true });

  $('messages').addEventListener('click', e => {
    const cc = e.target.closest('.copy-code');
    if (cc) {
      navigator.clipboard.writeText(cc.dataset.code || '');
      cc.textContent = 'Copied';
      setTimeout(() => { cc.textContent = 'Copy'; }, 1200);
      return;
    }
    const cm = e.target.closest('[data-copy-msg]');
    if (cm) {
      const m = getActive().messages[+cm.dataset.copyMsg];
      if (m) {
        navigator.clipboard.writeText(m.content || '');
        cm.textContent = 'Copied';
        setTimeout(() => { cm.textContent = 'Copy'; }, 1200);
      }
      return;
    }
    const rg = e.target.closest('[data-regen]');
    if (rg && !isStreaming) {
      const c = getActive();
      if (c.messages.length && c.messages[c.messages.length - 1].role === 'assistant') {
        c.messages.pop();
        saveConvs();
        runCompletion();
      }
    }
  });

  /* ---- Init ---- */
  async function syncServerInfo() {
    const snap = await pageHeader();
    if (snap && snap.server) {
      if (snap.server.model_id || snap.server.model) modelId = snap.server.model_id || snap.server.model;
      if (snap.server.model) modelDisplay = model(snap.server.model);
      hasVision = !!snap.server.has_vision;
      $('chat-model').textContent = modelDisplay;
      $('vision-badge').hidden = !hasVision;
      $('btn-img').hidden = !hasVision;
      if (!isStreaming) renderMessages(false);
    }
  }

  loadConvs();
  $('sys-prompt').value = getActive().system || params.system || '';
  $('p-temp').value = params.temperature;
  $('p-topp').value = params.top_p;
  $('p-max').value = params.max_tokens;
  $('p-think').value = params.thinking;
  renderSidebar();
  renderMessages();
  syncServerInfo();
  window.addEventListener('valinor-auth-updated', syncServerInfo);
  setInterval(pageHeader, 15000);
}
