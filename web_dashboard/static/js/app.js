/**
 * GPU Scheduler Web Dashboard — Chat Frontend
 *
 * Requirements: 1.3, 1.5, 2.2, 2.3, 2.4, 2.5, 3.1, 3.4, 4.2
 */

(function () {
  'use strict';

  // --- State ---
  let sessionId = crypto.randomUUID
    ? crypto.randomUUID()
    : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function (c) {
        var r = Math.random() * 16 | 0;
        return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
      });
  let pendingApproval = false;

  // --- Local message cache (persisted to localStorage across page reloads) ---
  var _CACHE_KEY = 'gpu_msg_cache';

  function _loadCache() {
    try {
      var raw = localStorage.getItem(_CACHE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch (e) { return {}; }
  }

  function _saveCache(cache) {
    try { localStorage.setItem(_CACHE_KEY, JSON.stringify(cache)); } catch (e) { /* quota */ }
  }

  function cacheMessage(role, content, isError) {
    var cache = _loadCache();
    if (!cache[sessionId]) cache[sessionId] = [];
    cache[sessionId].push({ role: role, content: content, isError: !!isError });
    _saveCache(cache);
  }

  function restoreFromCache(sid) {
    var cache = _loadCache();
    var cached = cache[sid];
    if (!cached || cached.length === 0) return false;
    cached.forEach(function (m) { appendMessage(m.role, m.content, m.isError); });
    return true;
  }

  // --- DOM refs ---
  const messagesEl = document.getElementById('messages');
  const loadingEl = document.getElementById('loading');
  const inputEl = document.getElementById('msg-input');
  const sendBtn = document.getElementById('btn-send');
  const logoutBtn = document.getElementById('btn-logout');
  const displayUser = document.getElementById('display-user');
  const sessionListEl = document.getElementById('session-list');
  const newChatBtn = document.getElementById('btn-new-chat');

  // --- Auth helpers ---
  function getToken() { return localStorage.getItem('token'); }

  function requireAuth() {
    if (!getToken()) { window.location.href = '/login'; }
  }

  function authHeaders() {
    return { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + getToken() };
  }

  function handleUnauthorized(res) {
    if (res.status === 401 || res.status === 403) {
      localStorage.removeItem('token');
      localStorage.removeItem('username');
      window.location.href = '/login';
      return true;
    }
    return false;
  }

  // --- UI helpers ---
  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function showLoading(show) {
    loadingEl.classList.toggle('visible', show);
    if (show) scrollToBottom();
  }

  function setInputEnabled(enabled) {
    inputEl.disabled = !enabled;
    sendBtn.disabled = !enabled;
  }

  function appendMessage(role, content, isError) {
    const div = document.createElement('div');
    if (isError) {
      div.className = 'msg msg-error';
    } else {
      div.className = 'msg msg-' + role;
    }
    div.textContent = content;
    messagesEl.appendChild(div);
    scrollToBottom();
  }

  /** Append + cache (use for new messages from user actions, not replay) */
  function addMessage(role, content, isError) {
    cacheMessage(role, content, isError);
    appendMessage(role, content, isError);
  }

  // --- Pending interrupt decisions (batch all before sending) ---
  let pendingInterrupts = [];  // [{interrupt_id, card}, ...]
  let collectedDecisions = {}; // interrupt_id -> {decision, card}

  function appendApprovalCard(interrupts) {
    pendingInterrupts = [];
    collectedDecisions = {};

    interrupts.forEach(function (intr) {
      var card = document.createElement('div');
      card.className = 'approval-card';

      var reason = document.createElement('div');
      reason.className = 'reason';
      reason.textContent = '审批请求: ' + (intr.reason || '需要您的审批');
      card.appendChild(reason);

      var actions = document.createElement('div');
      actions.className = 'actions';

      var approveBtn = document.createElement('button');
      approveBtn.className = 'btn-approve';
      approveBtn.textContent = '批准';
      approveBtn.addEventListener('click', function () { collectDecision(intr.interrupt_id, 'approved', card); });

      var rejectBtn = document.createElement('button');
      rejectBtn.className = 'btn-reject';
      rejectBtn.textContent = '拒绝';
      rejectBtn.addEventListener('click', function () { collectDecision(intr.interrupt_id, 'rejected', card); });

      actions.appendChild(approveBtn);
      actions.appendChild(rejectBtn);
      card.appendChild(actions);
      messagesEl.appendChild(card);

      pendingInterrupts.push({ interrupt_id: intr.interrupt_id, card: card });
    });
    scrollToBottom();
  }

  function collectDecision(interruptId, decision, cardEl) {
    // Disable buttons on this card
    var btns = cardEl.querySelectorAll('button');
    btns.forEach(function (b) { b.disabled = true; });
    cardEl.style.opacity = '0.6';

    collectedDecisions[interruptId] = { decision: decision, card: cardEl };

    // Check if all interrupts have been decided
    var allDecided = pendingInterrupts.every(function (p) {
      return collectedDecisions[p.interrupt_id] != null;
    });

    if (allDecided) {
      // Build the full list and send as batch
      var responses = pendingInterrupts.map(function (p) {
        return {
          interrupt_id: p.interrupt_id,
          decision: collectedDecisions[p.interrupt_id].decision,
        };
      });
      submitApprovalBatch(responses);
    }
  }

  async function submitApprovalBatch(responses) {
    showLoading(true);

    try {
      var res = await fetch('/api/chat/approve', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({
          session_id: sessionId,
          approvals: responses,
        }),
      });
      if (handleUnauthorized(res)) return;
      var body = await res.json();
      showLoading(false);
      pendingInterrupts = [];
      collectedDecisions = {};

      if (body.status === 'error') {
        pendingApproval = false;
        addMessage('assistant', body.message || '审批失败', true);
        setInputEnabled(true);
        return;
      }

      var data = body.data || {};
      if (data.agent_status === 'completed') {
        pendingApproval = false;
        addMessage('assistant', data.result || '');
        setInputEnabled(true);
      } else if (data.agent_status === 'approval_required') {
        // Chained approval: the resume triggered more interrupts
        pendingApproval = true;
        setInputEnabled(false);
        appendApprovalCard(data.interrupts || []);
      } else if (data.agent_status === 'error') {
        pendingApproval = false;
        addMessage('assistant', data.error_message || 'Agent 错误', true);
        setInputEnabled(true);
      } else {
        pendingApproval = false;
        if (data.result) addMessage('assistant', data.result);
        setInputEnabled(true);
      }
    } catch (err) {
      showLoading(false);
      addMessage('assistant', '网络错误，请稍后重试', true);
      pendingApproval = false;
      pendingInterrupts = [];
      collectedDecisions = {};
      setInputEnabled(true);
    }
  }

  // --- Tool-call progress UI helpers ---
  var _toolCardEl = null;  // current in-flight tool status card

  function showToolCard(toolName) {
    // Create or update the tool-progress card in the messages area
    if (!_toolCardEl) {
      _toolCardEl = document.createElement('div');
      _toolCardEl.className = 'tool-card';
      messagesEl.appendChild(_toolCardEl);
    }
    _toolCardEl.innerHTML = '';
    var icon = document.createElement('span');
    icon.className = 'tool-icon';
    icon.textContent = '🔧';
    var label = document.createElement('span');
    label.className = 'tool-label';
    label.textContent = '调用 ' + toolName + ' ...';
    _toolCardEl.appendChild(icon);
    _toolCardEl.appendChild(label);
    _toolCardEl.classList.remove('done');
    scrollToBottom();
  }

  function finishToolCard(toolName) {
    if (_toolCardEl) {
      var label = _toolCardEl.querySelector('.tool-label');
      if (label) label.textContent = toolName + ' ✓';
      _toolCardEl.classList.add('done');
      _toolCardEl = null;  // next tool gets a new card
    }
  }

  function clearToolCards() {
    _toolCardEl = null;
  }

  // --- API calls ---
  async function sendMessage() {
    var text = inputEl.value.trim();
    if (!text || pendingApproval) return;

    addMessage('user', text);
    inputEl.value = '';
    setInputEnabled(false);
    showLoading(true);
    clearToolCards();

    var url = '/api/chat/stream?session_id=' + encodeURIComponent(sessionId)
            + '&message=' + encodeURIComponent(text);

    try {
      var res = await fetch(url, { headers: authHeaders() });
      if (handleUnauthorized(res)) return;

      showLoading(false);

      var reader = res.body.getReader();
      var decoder = new TextDecoder();
      var buffer = '';

      while (true) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });

        // Process complete SSE lines
        var lines = buffer.split('\n');
        buffer = lines.pop();  // keep incomplete line in buffer

        for (var i = 0; i < lines.length; i++) {
          var line = lines[i].trim();
          if (!line.startsWith('data: ')) continue;
          var payload;
          try { payload = JSON.parse(line.substring(6)); } catch (e) { continue; }

          if (payload.type === 'tool_start') {
            showToolCard(payload.tool);
          } else if (payload.type === 'tool_end') {
            finishToolCard(payload.tool);
          } else if (payload.type === 'result') {
            _handleResult(payload.data || {});
          } else if (payload.type === 'error') {
            addMessage('assistant', payload.message || 'Agent 错误', true);
            setInputEnabled(true);
          }
        }
      }

      // Process any remaining buffer
      if (buffer.trim().startsWith('data: ')) {
        try {
          var last = JSON.parse(buffer.trim().substring(6));
          if (last.type === 'result') _handleResult(last.data || {});
          else if (last.type === 'error') addMessage('assistant', last.message || 'Agent 错误', true);
        } catch (e) { /* ignore */ }
      }

      loadRecentSessions();
    } catch (err) {
      showLoading(false);
      addMessage('assistant', '网络错误，请稍后重试', true);
      setInputEnabled(true);
    }
  }

  function _handleResult(data) {
    var status = data.status || (data.agent_status || '');
    // AgentResponse from entrypoint uses "status", _build_chat_response uses "agent_status"
    if (status === 'completed') {
      addMessage('assistant', data.result || '');
      setInputEnabled(true);
    } else if (status === 'approval_required') {
      pendingApproval = true;
      setInputEnabled(false);
      appendApprovalCard(data.interrupts || []);
    } else if (status === 'error') {
      addMessage('assistant', data.error_message || data.message || 'Agent 错误', true);
      setInputEnabled(true);
    } else if (status === 'unauthorized') {
      addMessage('assistant', data.message || '认证失败', true);
      setInputEnabled(true);
    } else {
      // Unknown status — show result if present
      if (data.result) addMessage('assistant', data.result);
      setInputEnabled(true);
    }
  }

  // handleApproval is replaced by collectDecision + submitApprovalBatch above

  async function loadHistory() {
    try {
      var res = await fetch('/api/chat/history?session_id=' + encodeURIComponent(sessionId), {
        headers: authHeaders(),
      });
      if (handleUnauthorized(res)) return;
      var body = await res.json();
      if (body.status === 'success' && body.data && body.data.messages && body.data.messages.length > 0) {
        body.data.messages.forEach(function (m) {
          addMessage(m.role, m.content);
        });
      }
    } catch (err) {
      // Silent — history load failure is non-critical
    }
  }

  // --- Sidebar: recent sessions ---
  function generateUUID() {
    return crypto.randomUUID
      ? crypto.randomUUID()
      : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function (c) {
          var r = Math.random() * 16 | 0;
          return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
        });
  }

  function formatTime(isoStr) {
    if (!isoStr) return '';
    try {
      var d = new Date(isoStr);
      var now = new Date();
      if (d.toDateString() === now.toDateString()) {
        return d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
      }
      return d.toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' });
    } catch (e) { return ''; }
  }

  async function loadRecentSessions() {
    try {
      var res = await fetch('/api/chat/sessions', { headers: authHeaders() });
      if (handleUnauthorized(res)) return;
      var body = await res.json();
      if (body.status === 'success' && body.data && body.data.sessions) {
        renderSessionList(body.data.sessions);
      }
    } catch (err) {
      // Silent — sidebar load failure is non-critical
    }
  }

  function renderSessionList(sessions) {
    sessionListEl.innerHTML = '';
    sessions.forEach(function (s) {
      var li = document.createElement('li');
      li.dataset.sessionId = s.session_id;
      if (s.session_id === sessionId) li.className = 'active';

      var preview = document.createElement('span');
      preview.textContent = s.preview || '(空对话)';
      li.appendChild(preview);

      var time = document.createElement('span');
      time.className = 'session-time';
      time.textContent = formatTime(s.updated_at);
      li.appendChild(time);

      li.addEventListener('click', function () { switchSession(s.session_id); });
      sessionListEl.appendChild(li);
    });
  }

  function switchSession(newSessionId) {
    if (newSessionId === sessionId) return;
    sessionId = newSessionId;
    messagesEl.innerHTML = '';
    pendingApproval = false;
    setInputEnabled(true);
    // Restore from local cache first; fall back to server history
    if (!restoreFromCache(sessionId)) {
      loadHistory();
    }
    // Update active state in sidebar
    var items = sessionListEl.querySelectorAll('li');
    items.forEach(function (li) {
      li.className = li.dataset.sessionId === sessionId ? 'active' : '';
    });
  }

  function startNewChat() {
    sessionId = generateUUID();
    messagesEl.innerHTML = '';
    pendingApproval = false;
    setInputEnabled(true);
    // Deselect all sidebar items
    var items = sessionListEl.querySelectorAll('li');
    items.forEach(function (li) { li.className = ''; });
    inputEl.focus();
  }

  // --- Event listeners ---
  sendBtn.addEventListener('click', sendMessage);

  // Track IME composition state to avoid submitting during input method use
  let isComposing = false;
  inputEl.addEventListener('compositionstart', function () { isComposing = true; });
  inputEl.addEventListener('compositionend', function () { isComposing = false; });

  inputEl.addEventListener('keydown', function (e) {
    if (isComposing) return;
    // Ctrl+Enter (Windows/Linux) or Cmd+Enter (macOS) to submit
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      sendMessage();
    }
  });

  logoutBtn.addEventListener('click', function () {
    localStorage.removeItem('token');
    localStorage.removeItem('username');
    window.location.href = '/login';
  });

  newChatBtn.addEventListener('click', startNewChat);

  // --- Init ---
  requireAuth();
  displayUser.textContent = localStorage.getItem('username') || '';
  loadRecentSessions();
  loadHistory();
})();
